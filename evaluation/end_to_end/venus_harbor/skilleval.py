"""Prepare and grade public SkillEval v1 tasks with the Venus Harbor harness."""

import asyncio
import json
import os
from pathlib import Path
import shutil
from uuid import uuid4

from .grading import run_grader, valid_score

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



async def grade_skilleval(descriptor, snapshot, image, output):
    source = Path(descriptor["source_task"])
    container = f"skill-venus-skilleval-{uuid4().hex}"
    command = [
        "docker", "run", "--rm", "--name", container, "--pull=never", "--network", "none",
        "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "--tmpfs", "/tmp:rw,nosuid,nodev,mode=1777",
        "--mount", f"type=bind,src={source},dst=/task,readonly",
        "--mount", f"type=bind,src={snapshot / 'workspace'},dst=/app,readonly",
        "--entrypoint", "python3", image,
        "/task/tests/evaluate_skillssh_objective_outputs.py",
        "--task-json", "/task/task.json", "--workspace", "/app",
        "--details-output", "/tmp/details.json",
    ]
    try:
        code = await run_grader(command, output, timeout=120)
    except BaseException:
        cleanup = await asyncio.create_subprocess_exec(
            "docker", "rm", "-f", container, stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await asyncio.wait_for(cleanup.wait(), timeout=30)
        raise
    report = json.loads((output / "grade.stdout").read_bytes())
    score, passed = report.get("pass_rate"), report.get("passed")
    if (report.get("task_id") != source.name or not report.get("details")
            or type(passed) is not bool or code != (0 if passed else 1) or not valid_score(score)):
        raise RuntimeError(f"SkillEval scorer failed. See {output / 'grade.stdout'}.")
    return score
