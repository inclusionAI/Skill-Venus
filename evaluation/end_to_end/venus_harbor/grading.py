"""Seal host-captured submissions and run the original offline graders."""

import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_tree(root):
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"Missing regular directory: {root}")
    entries = {}
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in sorted(dirs + files):
            path = Path(directory) / name
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                entry = ["link", os.readlink(path)]
            elif stat.S_ISDIR(mode):
                entry = ["directory", stat.S_IMODE(mode)]
            elif stat.S_ISREG(mode):
                entry = ["file", stat.S_IMODE(mode), sha(path)]
            else:
                raise ValueError(f"Unsupported saved file: {path.relative_to(root)}")
            entries[path.relative_to(root).as_posix()] = entry
    return hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()


def validate_task_id(task_id, benchmark):
    pattern = r"[A-Za-z0-9_-]+"
    if benchmark == "skilleval":
        # Upstream task names can contain extensions such as next.js.
        pattern = r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*"
    if not re.fullmatch(pattern, task_id):
        raise ValueError(f"Invalid task ID: {task_id}")


def source_binding(descriptor):
    task_id = descriptor["query_id"]
    benchmark = descriptor["benchmark"]
    validate_task_id(task_id, benchmark)
    if benchmark == "skilleval":
        source = Path(descriptor["source_task"])
        if source.name != task_id:
            raise ValueError("The SkillEval task does not match its descriptor")
        return {"task": file_tree(source)}
    if benchmark != "venus":
        raise ValueError("Unknown benchmark")
    root = Path(descriptor["dataset_root"])
    if sha(root / "manifest.jsonl") != descriptor["manifest_sha256"]:
        raise ValueError("The Venus task manifest changed after preparation")
    return {"task": file_tree(root / "tasks" / task_id), "tooling": file_tree(root / "tooling")}


def submission_binding(snapshot):
    expected = {"workspace": file_tree(snapshot / "workspace")}
    for name in ("answer.txt", "trajectory.json"):
        path = snapshot / name
        if name == "trajectory.json" and not path.exists() and not path.is_symlink():
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing regular submission file: {name}")
        expected[name] = sha(path)
    return expected


def resolve_image(reference):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./:@-]*", reference):
        raise ValueError("Invalid grader image name")
    image = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", reference],
        text=True,
        timeout=30,
    ).strip()
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", image):
        raise ValueError("Expected a local grader image ID")
    return image


def seal(snapshot, descriptor, image):
    record = {
        "descriptor": descriptor,
        "grader_image": image,
        "source": source_binding(descriptor),
        "submission": submission_binding(snapshot),
    }
    (snapshot / "snapshot.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def valid_score(value):
    return type(value) in (int, float) and 0 <= value <= 1


VERIFIER_TIMEOUT = 900
VENUS_CLEANUP_TIMEOUT = 90
VERIFIER_EXIT_MARGIN = 5


async def run_grader(command, output, timeout, env=None, *, cleanup_timeout=15):
    with (output / "grade.stdout").open("wb") as stdout, (output / "grade.stderr").open("wb") as stderr:
        proc = await asyncio.create_subprocess_exec(
            *command, stdout=stdout, stderr=stderr, env=env, start_new_session=True,
        )
        try:
            await asyncio.wait_for(proc.wait(), timeout=timeout)
        except BaseException:
            if proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=cleanup_timeout)
                except TimeoutError:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    await proc.wait()
            raise
    return proc.returncode


async def grade_venus(descriptor, snapshot, image, output, *, verify_binding=None, verifier_deadline=None):
    root = Path(descriptor["dataset_root"])
    task_id = descriptor["query_id"]
    command = [
        sys.executable, "-B", str(root / "tooling/dataset.py"), "--root", str(root),
        "grade", "--id", task_id, "--workspace", str(snapshot / "workspace"),
        "--answer", str(snapshot / "answer.txt"),
    ]
    if (snapshot / "trajectory.json").is_file():
        command.extend(["--native-trace", str(snapshot / "trajectory.json")])
    env = dict(os.environ, VENUS_GRADER_IMAGE=image)
    clock = asyncio.get_running_loop().time
    deadline = clock() + 820
    if verifier_deadline is not None:
        # A cancelled engine still needs time to inspect and remove its container.
        deadline = min(deadline, verifier_deadline - VENUS_CLEANUP_TIMEOUT - VERIFIER_EXIT_MARGIN)
    log = output / "grade.stdout"
    for number in range(1, 4):
        if number > 1 and verify_binding is not None:
            verify_binding()
        remaining = deadline - clock()
        if remaining <= 0:
            break
        attempt = output if number == 1 else output / f"attempt-{number:02d}"
        if number > 1:
            attempt.mkdir(mode=0o700)
        log = attempt / "grade.stdout"
        code = await run_grader([*command, "--output-dir", str(attempt / "receipts")],
                                attempt, timeout=remaining, env=env,
                                cleanup_timeout=VENUS_CLEANUP_TIMEOUT)
        lines = log.read_text(encoding="utf-8").splitlines()
        if not lines:
            break
        try:
            result = json.loads(lines[-1])
        except json.JSONDecodeError:
            break
        if not isinstance(result, dict) or result.get("query_id") != task_id:
            break
        if code == 0 and result.get("status") == "scored" and valid_score(result.get("score")):
            return result["score"]
        if (code != 2 or result.get("status") != "evaluation_error" or result.get("score") is not None
                or result.get("retryable") is not True):
            break
        if number < 3:
            await asyncio.sleep(min(number, max(0, deadline - clock())))
    raise RuntimeError(f"Venus grader returned no score for this task. See {log}.")


async def grade_saved(snapshot, output, original_result=None, *, verifier_deadline=None):
    from .skilleval import grade_skilleval

    snapshot, output = snapshot.resolve(strict=True), output.resolve()
    if output == snapshot or output.is_relative_to(snapshot):
        raise ValueError("Use a fresh output directory outside the saved submission")
    manifest = snapshot / "snapshot.json"
    manifest_sha = sha(manifest)
    saved = json.loads(manifest.read_bytes())
    descriptor = saved["descriptor"]
    original_sha = None
    if original_result is not None:
        original_result = original_result.resolve(strict=True)
        if original_result.name != "result.json" or snapshot != original_result.parent / "venus-grader/submission":
            raise ValueError("Recovery requires the original trial's saved submission")
        original_sha = sha(original_result)
        trial = json.loads(original_result.read_bytes())
        task = trial["config"]["task"]
        reward = ((trial.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        if reward is not None or Path(task["path"]).name != descriptor["query_id"]:
            raise ValueError("Recovery requires an unscored result for the saved task")

    def verify_binding():
        if (sha(manifest) != manifest_sha or source_binding(descriptor) != saved["source"]
                or submission_binding(snapshot) != saved["submission"]):
            raise ValueError("The saved submission or grading source changed")

    verify_binding()
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    image = saved["grader_image"]
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", image):
        raise ValueError("Saved submission has no immutable grader image ID")
    if descriptor["benchmark"] == "skilleval":
        score = await grade_skilleval(descriptor, snapshot, image, output)
    else:
        score = await grade_venus(descriptor, snapshot, image, output, verify_binding=verify_binding,
                                  verifier_deadline=verifier_deadline)
    verify_binding()
    if original_result is not None and sha(original_result) != original_sha:
        raise ValueError("The original trial result changed during recovery")
    if not valid_score(score):
        raise ValueError("Grader returned an invalid score")
    receipt = {
        "query_id": descriptor["query_id"],
        "snapshot_sha256": manifest_sha,
        "score": score,
        "original_result": ({"path": str(original_result), "sha256": original_sha}
                            if original_result is not None else None),
    }
    (output / "grading.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt
