"""Stage task inputs and capture submissions from the agent container."""

import asyncio
from codecs import getincrementaldecoder
from functools import cache
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from harbor.environments.base import ExecResult
from harbor.environments.docker.docker import DockerEnvironment


def _transient_docker_error(error):
    return isinstance(error, (TimeoutError, ConnectionError)) or any(
        message in str(error).lower() for message in (
            "command timed out after", "context deadline exceeded",
            "i/o timeout", "connection reset by peer", "unexpected eof",
        )
    )


class VenusDockerEnvironment(DockerEnvironment):
    def __init__(self, *args, mounts=None, **kwargs):
        # Harbor's OpenCode adapter and the verifier write these logs on the host.
        private_logs = {"/logs/agent", "/logs/verifier"}
        super().__init__(
            *args,
            mounts=[mount for mount in mounts or () if mount["target"].rstrip("/") not in private_logs],
            **kwargs,
        )

    @staticmethod
    async def _collect_streamed_output(process, *, timeout_sec, stdin_data=None, on_output):
        if stdin_data is not None:
            return await DockerEnvironment._collect_streamed_output(
                process, timeout_sec=timeout_sec, stdin_data=stdin_data, on_output=on_output,
            )
        # OpenCode can emit a single JSON event larger than asyncio's readline limit.
        # Read chunks and keep split UTF-8 characters together.
        stdout = process.stdout
        if stdout is None:
            raise RuntimeError("Streaming requires a captured stdout pipe")
        decoder = getincrementaldecoder("utf-8")(errors="replace")
        chunks = []

        async def emit(chunk):
            if chunk:
                chunks.append(chunk)
                await on_output(chunk, "stdout")

        try:
            async with asyncio.timeout(timeout_sec or None):
                while data := await stdout.read(65536):
                    await emit(decoder.decode(data))
                await emit(decoder.decode(b"", final=True))
                await process.wait()
        except BaseException as error:
            await DockerEnvironment._terminate_process(process)
            if isinstance(error, TimeoutError):
                raise RuntimeError(f"Command timed out after {timeout_sec} seconds") from error
            raise

        return ExecResult(stdout="".join(chunks) or None, stderr=None, return_code=process.returncode or 0)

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

    async def _upload_environment_dir_after_start(self):
        # The staging tree is unpacked at its protocol paths below.
        return

    async def start(self, force_build):
        await super().start(force_build)
        root = self.environment_dir
        await self.run_setup(
            "rm -rf /harbor/skills /harbor/meta-skills && "
            "mkdir -p /app /submission /harbor && "
            "install -d -m 0777 /logs/agent && rm -f /usr/local/bin/skill-search"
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

    async def _copy_submission_path(self, source, target, *, timeout):
        for attempt in range(2):
            with TemporaryDirectory(prefix=".copy-", dir=target.parent) as temp:
                copied = Path(temp) / target.name
                try:
                    await self._run_docker_compose_command(
                        ["cp", f"main:{source}", str(copied)], timeout_sec=timeout,
                    )
                except (RuntimeError, TimeoutError, ConnectionError) as error:
                    if attempt == 0 and _transient_docker_error(error):
                        continue
                    if copied.exists() or copied.is_symlink():
                        copied.rename(target)
                    raise
                copied.rename(target)
                return

    async def _freeze_submission(self):
        for attempt in range(2):
            try:
                await self._run_docker_compose_command(["pause", "main"], timeout_sec=30)
            except (RuntimeError, TimeoutError, ConnectionError) as error:
                message = str(error).lower()
                if "unable to freeze" in message:
                    await self._run_docker_compose_command(["stop", "--timeout", "0", "main"], timeout_sec=30)
                    return "start"
                if "already paused" not in message and not _transient_docker_error(error):
                    raise

                # The request may have reached Docker even if the CLI timed out.
                result = await self._run_docker_compose_command(
                    ["ps", "--all", "--format", "state={{.State}}", "main"], timeout_sec=10,
                )
                states = [line for line in (result.stdout or "").splitlines() if line.startswith("state=")]
                if states == ["state=paused"]:
                    return "unpause"
                if states != ["state=running"] or attempt == 1:
                    raise
            else:
                return "unpause"

    async def capture_submission(self, directory):
        # A lost pause response can leave the container paused on a failed capture.
        restore = "unpause"
        try:
            restore = await self._freeze_submission()
            await self._copy_submission_path("/app/.", directory / "workspace", timeout=120)
            await self._copy_submission_path("/submission/answer.txt", directory / "answer.txt", timeout=30)
        finally:
            try:
                await self._run_docker_compose_command([restore, "main"], timeout_sec=30)
            except (RuntimeError, OSError):
                self.logger.warning("Failed to restore the agent container after capture", exc_info=True)

