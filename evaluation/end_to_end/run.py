"""Prepare and run a SkillBench-Venus-E setting with Harbor."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.parse import urlparse

from harbor.models.job.config import JobConfig

from venus_harbor.environment import VenusDockerEnvironment
from venus_harbor.grading import VERIFIER_TIMEOUT, resolve_image, validate_task_id
from venus_harbor.results import summarize, write_summary
from venus_harbor import skilleval

HERE = Path(__file__).resolve().parent
VENUS_DATASET = HERE.parents[1] / "benchmarks" / "skillbench-venus-e"
IMAGE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./:@-]*")


def read_url(value):
    parsed = urlparse(value)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None:
        raise argparse.ArgumentTypeError("Use an HTTP(S) URL with no embedded credentials.")
    return value


def read_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("venus", "skilleval"), default="venus")
    parser.add_argument("--dataset", type=Path, help="Local dataset directory")
    parser.add_argument("--setting", choices=("none", "gold", "meta"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="A new directory for task contexts and results")
    parser.add_argument("--grader-image", default=os.environ.get("VENUS_GRADER_IMAGE", "skill-venus-grader:local"))
    parser.add_argument("--agent-image", default="skillbench-venus-agent:opencode")
    parser.add_argument("--model", help="Model ID served by an OpenAI-compatible endpoint")
    parser.add_argument("--model-url", type=read_url, help="OpenAI-compatible base URL reachable from Docker")
    parser.add_argument("--search-url", type=read_url, help="Skill search base URL reachable from Docker")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--task-id", action="append", help="Repeat to select several tasks")
    parser.add_argument("--context-tokens", type=int, default=262144)
    parser.add_argument("--output-tokens", type=int, default=32768)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--plain-model", action="store_true",
                        help="Disable reasoning-specific configuration for ordinary chat models")
    parser.add_argument("--reasoning-effort", help="Optional effort value supported by the endpoint")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--nop", action="store_true", help="Validate Docker and grading with Harbor's no-op agent")
    args = parser.parse_args()
    if args.dataset is None:
        args.dataset = VENUS_DATASET if args.benchmark == "venus" else HERE.parents[1] / "benchmarks" / "skilleval-v1"
    if not all(IMAGE_NAME.fullmatch(ref) for ref in (args.agent_image, args.grader_image)):
        parser.error("Invalid Docker image name")
    if min(args.concurrency, args.attempts, args.context_tokens, args.output_tokens) < 1:
        parser.error("Concurrency, attempts and token limits must be positive")
    if not args.nop and (not args.model or not args.model_url):
        parser.error("--model and --model-url are required for OpenCode")
    if args.plain_model and args.reasoning_effort:
        parser.error("--plain-model and --reasoning-effort cannot be combined")
    if args.setting == "meta" and not args.nop and not args.search_url:
        parser.error("--search-url is required for meta")
    return args


def generate_task(args, row, root, destination, manifest_hash):
    task_id = row["query_id"]
    validate_task_id(task_id, args.benchmark)
    task = destination / task_id
    environment = task / "environment"
    prepared_dir = task / "prepared"
    environment.mkdir(parents=True)
    descriptor = {"benchmark": args.benchmark, "query_id": task_id}
    if args.benchmark == "skilleval":
        source = root / "tasks" / task_id
        skilleval.prepare(source, environment, args.setting, VENUS_DATASET)
        shutil.copyfile(source / "instruction.md", task / "instruction.md")
        if args.setting == "meta":
            with (task / "instruction.md").open("a") as prompt:
                prompt.write("\n\nYou may use the available skill search tool to find and fetch helpful skills.\n")
        descriptor["source_task"] = str(source)
    else:
        result = subprocess.check_output([
            sys.executable, "-B", str(root / "prepare_task.py"), "--task-id", task_id,
            "--setting", args.setting, "--output", str(prepared_dir),
        ], text=True)
        prepared = json.loads(result)
        shutil.move(prepared_dir / "workspace", environment / "workspace")
        shutil.copyfile(prepared["prompt_file"], task / "instruction.md")
        if args.setting == "gold":
            shutil.move(prepared["skills_directory"], environment / "skills")
        elif args.setting == "meta":
            shutil.move(prepared["meta_skills_directory"], environment / "meta-skills")
            shutil.move(Path(prepared["cli_directory"]) / "skill-search", environment / "skill-search")
        shutil.rmtree(prepared_dir)
        descriptor.update(dataset_root=str(root), manifest_sha256=manifest_hash)
    (environment / "submission").mkdir()
    (environment / "submission" / "answer.txt").touch()
    skill_mounts = {"gold": "/harbor/skills", "meta": "/harbor/meta-skills"}
    skills_dir = f'skills_dir = "{skill_mounts[args.setting]}"\n' if args.setting in skill_mounts else ""
    tests = task / "tests"
    tests.mkdir()
    # Harbor 0.22 validates this file even with a custom verifier.
    # A raw Harbor invocation without the host verifier must fail closed.
    (tests / "test.sh").write_text(
        '#!/bin/sh\necho "This task requires the Skill-Venus host verifier." >&2\nexit 2\n',
        encoding="utf-8",
    )
    (tests / "test.sh").chmod(0o755)
    (task / "task.toml").write_text(f'''schema_version = "1.4"

[task]
name = "{args.benchmark}/{task_id}"
description = "Skill search evaluation task"

[metadata]
task_id = "{task_id}"
setting = "{args.setting}"

[agent]
timeout_sec = {row["timeout_seconds"]}.0

[verifier]
timeout_sec = {float(VERIFIER_TIMEOUT)}

[environment]
{skills_dir}docker_image = "{args.agent_image}"
build_timeout_sec = 1200.0
network_mode = "no-network"
cpus = 2
memory_mb = 8192
storage_mb = 10240
''', encoding="utf-8")
    (task / "venus.json").write_text(json.dumps(descriptor), encoding="utf-8")


def create_agent(args):
    if args.nop:
        return {"name": "nop"}
    env = {}
    urls = [args.model_url]
    if args.setting == "meta":
        env["SKILL_SEARCH_URL"] = args.search_url
        env["SKILL_SEARCH_OUTPUT_ROOT"] = "/app/.skill-search/skills"
        urls.append(args.search_url)
    hosts = sorted({urlparse(url).hostname for url in urls})
    config = {
        "permission": {"webfetch": "deny", "websearch": "deny", "question": "deny", "task": "deny"},
        "agent": {"build": {"temperature": args.temperature, "top_p": args.top_p}},
        "provider": {"venus": {
            "npm": "@ai-sdk/openai-compatible",
            "name": "Evaluation model",
            "options": {"baseURL": args.model_url, "apiKey": "unused"},
            "models": {args.model: {
                "name": args.model,
                "reasoning": True,
                "limit": {"context": args.context_tokens, "output": args.output_tokens},
                "interleaved": {"field": "reasoning_content"},
            }},
        }},
    }
    model = config["provider"]["venus"]["models"][args.model]
    if args.plain_model:
        model["reasoning"] = False
        del model["interleaved"]
    if args.reasoning_effort:
        model["options"] = {"reasoningEffort": args.reasoning_effort}
    return {
        "import_path": "venus_harbor.agent:PreinstalledOpenCode",
        "model_name": f"venus/{args.model}",
        "env": env,
        "extra_allowed_hosts": hosts,
        "kwargs": {"opencode_config": config},
    }


def main():
    args = read_args()
    root = args.dataset.resolve()
    output = args.output.resolve()
    if output == root or root in output.parents:
        raise ValueError("Use an output directory outside the benchmark data.")
    if output.exists():
        raise FileExistsError(output)
    if args.benchmark == "venus":
        manifest_hash = hashlib.sha256((root / "manifest.jsonl").read_bytes()).hexdigest()
        index = root / "tasksets" / args.setting / "tasks.jsonl"
        records = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines()]
        count = 250
    else:
        manifest_hash = None
        records = [{"query_id": path.name, "setting": args.setting, "timeout_seconds": 1800}
                   for path in sorted((root / "tasks").iterdir()) if (path / "task.json").is_file()]
        count = 100
    by_id = {row["query_id"]: row for row in records}
    if len(by_id) != count or len(records) != count:
        raise ValueError(f"Expected {count} unique {args.benchmark} task IDs.")
    rows = [by_id[task_id] for task_id in dict.fromkeys(args.task_id)] if args.task_id else records
    assert all(row["setting"] == args.setting for row in rows)

    grader_image = args.grader_image
    if not args.prepare_only:
        if not VenusDockerEnvironment._egress_control_kernel_support():
            raise RuntimeError("Build the egress image from docker/egress and enable Docker nftables support.")
        subprocess.run(["docker", "image", "inspect", args.agent_image], stdout=subprocess.DEVNULL, check=True)
        grader_image = resolve_image(grader_image)
    if args.benchmark == "venus" or args.setting == "meta":
        mode_root = root if args.benchmark == "venus" else VENUS_DATASET
        subprocess.run([sys.executable, "-B", str(mode_root / "tooling/restore_modes.py")], check=True)
    output.mkdir(parents=True)
    tasks = output / "tasks"
    for row in rows:
        generate_task(args, row, root, tasks, manifest_hash)

    job = JobConfig.model_validate({
        "job_name": f"{args.benchmark}-{args.setting}",
        "jobs_dir": str(output / "jobs"),
        "n_attempts": args.attempts,
        "n_concurrent_trials": args.concurrency,
        "retry": {"max_retries": 0},
        "environment": {"import_path": "venus_harbor.environment:VenusDockerEnvironment", "delete": True},
        "verifier": {
            "import_path": "venus_harbor.verifier:HostVerifier",
            "kwargs": {"grader_image": grader_image},
        },
        "agents": [create_agent(args)],
        "datasets": [{"path": str(tasks)}],
        "metrics": [{"type": "mean"}],
    })
    config = output / "harbor.json"
    config.write_text(job.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(config, flush=True)
    if not args.prepare_only:
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(HERE), env.get("PYTHONPATH")]))
        env.pop("VENUS_MODEL_API_KEY", None)
        harbor = Path(sys.executable).with_name("harbor")
        run = subprocess.run([str(harbor), "run", "-c", str(config)], env=env, check=False)
        summary = summarize(output / "jobs", (row["query_id"] for row in rows), args.attempts)
        summary["harbor_exit_code"] = run.returncode
        write_summary(output / "summary.json", summary)
        print(f"Scored {summary['scored_trials']} of {summary['expected_trials']} trials", flush=True)
        if run.returncode or summary["status"] != "complete":
            raise SystemExit(f"Evaluation incomplete. Inspect {output / 'summary.json'}.")


if __name__ == "__main__":
    main()
