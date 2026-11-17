"""Grade frozen Venus submissions on the trusted Harbor host."""

import asyncio
from functools import cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from harbor.environments.docker.docker import DockerEnvironment


class VenusDockerEnvironment(DockerEnvironment):
    @staticmethod
    def egress_image():
        return os.environ.get("VENUS_EGRESS_IMAGE", "skillbench-venus:egress")

    @staticmethod
    @cache
    def _egress_control_kernel_support():
        # Use the installed sidecar as the kernel probe on offline Docker hosts.
        probe = subprocess.run([
            "docker", "run", "--rm", "--pull", "never", "--network", "none", "--cap-add", "NET_ADMIN",
            "--entrypoint", "sh", VenusDockerEnvironment.egress_image(),
            "-c", "network-policy deny-all >/dev/null",
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        return probe.returncode == 0

    async def _ensure_egress_control_sidecar_image_built(self):
        self._env_vars.egress_control_sidecar_image_name = self.egress_image()

    async def run_setup(self, command):
        result = await self.exec(command, user="root", timeout_sec=60)
        if result.return_code:
            raise RuntimeError(f"Venus input setup failed: {result.stderr}")

    async def start(self, force_build):
        await super().start(force_build)
        root = self.environment_dir
        await self.run_setup(
            "rm -rf /harbor/skills /harbor/meta-skills && "
            "mkdir -p /app /submission /harbor && rm -f /usr/local/bin/skill-search"
        )
        await self.upload_dir(root / "workspace", "/app")
        await self.upload_file(root / "submission" / "answer.txt", "/submission/answer.txt")
        if (root / "skills").is_dir():
            await self.upload_dir(root / "skills", "/harbor/skills")
        if (root / "meta-skills").is_dir():
            await self.upload_dir(root / "meta-skills", "/harbor/meta-skills")
            await self.upload_file(root / "skill-search", "/usr/local/bin/skill-search")
            await self.run_setup("chmod 0755 /usr/local/bin/skill-search")
        await self.run_setup(
            "chown -R 0:0 /app /submission/answer.txt /harbor && "
            "chmod 0777 /app /submission && chmod 0666 /submission/answer.txt"
        )

    async def upload_dir(self, source_dir, target_dir):
        task = self.environment_dir.resolve().parent
        if target_dir == "/tests" and Path(source_dir).resolve() == task / "tests":
            await self.grade_submission(task)
        await super().upload_dir(source_dir, target_dir)

    async def capture_submission(self, directory):
        restore = "unpause"
        try:
            await self._run_docker_compose_command(["pause", "main"], timeout_sec=30)
        except RuntimeError as error:
            if "unable to freeze" not in str(error):
                raise
            await self._run_docker_compose_command(["stop", "--timeout", "0", "main"], timeout_sec=30)
            restore = "start"
        try:
            await self.download_dir("/app", directory / "workspace")
            await self.download_file("/submission/answer.txt", directory / "answer.txt")
        finally:
            await self._run_docker_compose_command([restore, "main"], timeout_sec=30)

    async def grade_submission(self, task):
        descriptor = json.loads((task / "venus.json").read_text(encoding="utf-8"))
        root = Path(descriptor["dataset_root"])
        actual = hashlib.sha256((root / "manifest.jsonl").read_bytes()).hexdigest()
        if actual != descriptor["manifest_sha256"]:
            raise RuntimeError("The Venus task manifest changed after preparation.")

        private = self.trial_paths.trial_dir / "venus-grader"
        private.mkdir(mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="venus-submission-") as tmp:
            snapshot = Path(tmp)
            await self.capture_submission(snapshot)
            command = [
                sys.executable, "-B", str(root / "tooling/dataset.py"), "--root", str(root),
                "grade", "--id", descriptor["query_id"], "--workspace", str(snapshot / "workspace"),
                "--answer", str(snapshot / "answer.txt"), "--output-dir", str(private / "receipts"),
            ]
            native = self.trial_paths.agent_dir / "trajectory.json"
            if native.is_file():
                command.extend(["--native-trace", str(native)])
            proc = await asyncio.create_subprocess_exec(
                *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=850)
            except BaseException:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
                raise
        (private / "grade.stdout").write_bytes(stdout)
        (private / "grade.stderr").write_bytes(stderr)
        result = json.loads(stdout.decode().splitlines()[-1])
        score = result.get("score")
        if proc.returncode or result.get("status") != "scored" or type(score) not in (int, float) or not 0 <= score <= 1:
            raise RuntimeError(f"Venus grader failed. See {private / 'grade.stdout'}.")
        self.trial_paths.verifier_dir.mkdir(parents=True, exist_ok=True)
        self.trial_paths.reward_json_path.write_text(json.dumps({"reward": score}), encoding="utf-8")
