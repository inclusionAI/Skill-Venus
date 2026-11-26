"""Return a host-only grading result through Harbor's verifier interface."""

import asyncio
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile

from harbor.models.verifier.result import VerifierResult
from harbor.verifier.base import BaseVerifier

from .grading import VERIFIER_TIMEOUT, grade_saved, resolve_image, seal


def copy_trace(source, destination):
    try:
        fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("The native trace must be a regular file")
        with destination.open("xb") as output:
            shutil.copyfileobj(stream, output)


class HostVerifier(BaseVerifier):
    def __init__(self, *, grader_image, **kwargs):
        super().__init__(**kwargs)
        self.grader_image = grader_image

    async def verify(self):
        deadline = asyncio.get_running_loop().time() + VERIFIER_TIMEOUT
        descriptor = json.loads((self.environment.environment_dir.parent / "venus.json").read_bytes())
        private = self.trial_paths.trial_dir / "venus-grader"
        private.mkdir(mode=0o700)
        snapshot = private / "submission"
        with tempfile.TemporaryDirectory(prefix=".capture-", dir=private) as directory:
            capture = Path(directory)
            try:
                await self.environment.capture_submission(capture)
                if descriptor["benchmark"] == "venus":
                    # The agent log directory is host-only in VenusDockerEnvironment.
                    copy_trace(self.trial_paths.agent_dir / "trajectory.json", capture / "trajectory.json")
                image = self.grader_image
                if not image.startswith("sha256:"):
                    image = await asyncio.to_thread(resolve_image, image)
                seal(capture, descriptor, image)
            except BaseException:
                # Keep evidence already collected outside the sealed submission path.
                capture.rename(private / "capture-failed")
                raise
            capture.rename(snapshot)

        receipt = await grade_saved(snapshot, private / "grading", verifier_deadline=deadline)
        rewards = {"reward": receipt["score"]}
        self.trial_paths.reward_json_path.write_text(json.dumps(rewards) + "\n", encoding="utf-8")
        return VerifierResult(rewards=rewards)
