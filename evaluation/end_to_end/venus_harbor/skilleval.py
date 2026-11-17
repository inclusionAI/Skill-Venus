"""Prepare and grade public SkillEval v1 tasks with the Venus Harbor harness."""

import asyncio
import json
import os
from pathlib import Path
import shutil
import tempfile
from uuid import uuid4

from .environment import VenusDockerEnvironment

def prepare(source, environment, setting, venus_root):
    workspace = environment / "workspace"
    workspace.mkdir()
    for path in sorted((source / "environment").iterdir()):
        if path.name == "skills":
            continue
        target = workspace / path.name
        if path.is_dir():
            shutil.copytree(path, target)
        else:
            shutil.copy2(path, target)
    if setting == "gold":
        shutil.copytree(source / "environment/skills", environment / "skills")
    elif setting == "meta":
        meta = venus_root / "tasksets/meta"
        shutil.copytree(meta / "meta-skills", environment / "meta-skills")
        shutil.copy2(meta / "bin/skill-search", environment / "skill-search")


class SkillEvalDockerEnvironment(VenusDockerEnvironment):
    async def grade_submission(self, task):
        descriptor = json.loads((task / "venus.json").read_text())
        source = Path(descriptor["source_task"])
        logs = self.trial_paths.trial_dir / "skilleval-grader"
        logs.mkdir(parents=True, exist_ok=True)
        container = f"skill-venus-skilleval-{uuid4().hex}"
        with tempfile.TemporaryDirectory(prefix="skill-venus-skilleval-") as tmp:
            snapshot = Path(tmp)
            await self.capture_submission(snapshot)
            argv = [
                "docker", "run", "--rm", "--name", container, "--pull=never", "--network", "none",
                "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                "--user", f"{os.getuid()}:{os.getgid()}",
                "--tmpfs", "/tmp:rw,nosuid,nodev,mode=1777",
                "--mount", f"type=bind,src={source},dst=/task,readonly",
                "--mount", f"type=bind,src={snapshot / 'workspace'},dst=/app,readonly",
                "--entrypoint", "python3", os.environ["VENUS_GRADER_IMAGE"],
                "/task/tests/evaluate_skillssh_objective_outputs.py",
                "--task-json", "/task/task.json", "--workspace", "/app",
                "--details-output", "/tmp/details.json",
            ]
            process = await asyncio.create_subprocess_exec(
                *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            try:
                stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=120)
            except BaseException:
                if process.returncode is None:
                    process.kill()
                    await process.wait()
                cleanup = await asyncio.create_subprocess_exec(
                    "docker", "rm", "-f", container, stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await cleanup.wait()
                raise
        (logs / "stdout.json").write_bytes(stdout)
        (logs / "stderr.txt").write_bytes(stderr)
        try:
            report = json.loads(stdout)
            score = report["pass_rate"]
            assert report["task_id"] == source.name and report["details"]
            assert type(report["passed"]) is bool and process.returncode == (0 if report["passed"] else 1)
            assert type(score) in (int, float) and 0 <= score <= 1
        except (AssertionError, KeyError, TypeError, ValueError) as error:
            raise RuntimeError("SkillEval scorer failed. See skilleval-grader logs.") from error
        self.trial_paths.verifier_dir.mkdir(parents=True, exist_ok=True)
        self.trial_paths.reward_json_path.write_text(json.dumps({"reward": score}))
