import asyncio
from contextvars import ContextVar
import hashlib
import json
import logging
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from harbor.environments.base import ExecResult
from harbor.environments.docker.docker import DockerEnvironment
from harbor.models.agent.context import AgentContext

from run import generate_task
from venus_harbor.agent import PreinstalledOpenCode
from venus_harbor.environment import VenusDockerEnvironment
from venus_harbor.grading import (
    VENUS_CLEANUP_TIMEOUT, VERIFIER_EXIT_MARGIN, file_tree, grade_saved, grade_venus, source_binding,
)
from venus_harbor.results import summarize
from venus_harbor.verifier import HostVerifier


class HostGradingTests(unittest.IsolatedAsyncioTestCase):
    async def test_venus_retries_only_a_safe_grading_failure(self):
        for retryable in (True, False):
            with self.subTest(retryable=retryable), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                snapshot = root / "submission"
                output = root / "grading"
                output.mkdir()
                failed = {"query_id": "example", "status": "evaluation_error", "score": None,
                          "retryable": retryable}
                success = {"query_id": "example", "status": "scored", "score": 0.25}
                attempts = []

                async def run(command, folder, *, timeout, env, cleanup_timeout):
                    self.assertEqual(command[command.index("--workspace") + 1], str(snapshot / "workspace"))
                    self.assertEqual(env["VENUS_GRADER_IMAGE"], "test-image")
                    self.assertEqual(cleanup_timeout, VENUS_CLEANUP_TIMEOUT)
                    self.assertLessEqual(timeout, 20 - VERIFIER_EXIT_MARGIN)
                    attempts.append((folder, timeout))
                    result = failed if len(attempts) == 1 else success
                    (folder / "grade.stdout").write_text(json.dumps(result) + "\n")
                    return 2 if result is failed else 0

                descriptor = {"dataset_root": str(root / "dataset"), "query_id": "example"}
                deadline = asyncio.get_running_loop().time() + VENUS_CLEANUP_TIMEOUT + 20
                with patch("venus_harbor.grading.run_grader", side_effect=run):
                    if retryable:
                        self.assertEqual(await grade_venus(
                            descriptor, snapshot, "test-image", output, verifier_deadline=deadline,
                        ), 0.25)
                        self.assertEqual([path.name for path, _ in attempts], ["grading", "attempt-02"])
                        self.assertLess(attempts[1][1], attempts[0][1])
                    else:
                        with self.assertRaises(RuntimeError):
                            await grade_venus(
                                descriptor, snapshot, "test-image", output, verifier_deadline=deadline,
                            )
                        self.assertEqual(len(attempts), 1)
                self.assertEqual(json.loads((output / "grade.stdout").read_bytes()), failed)

    async def test_capture_retries_copy_while_frozen_and_survives_a_restore_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(DockerEnvironment, "__init__", return_value=None):
                environment = VenusDockerEnvironment()
            environment.logger = logging.getLogger("venus-capture-test")
            copies = []

            async def compose(command, *, timeout_sec):
                if command[0] == "unpause":
                    raise RuntimeError("restore failed")
                if command[0] != "cp":
                    return
                target = Path(command[2])
                if command[1] == "main:/app/.":
                    target.mkdir()
                    (target / "result.txt").write_text("submission")
                else:
                    copies.append(target)
                    if len(copies) == 1:
                        target.write_text("partial answer")
                        raise RuntimeError("Docker compose output: context deadline exceeded")
                    self.assertFalse(target.exists())
                    target.write_text("complete answer")

            environment._run_docker_compose_command = AsyncMock(side_effect=compose)
            capture = Path(directory)
            with self.assertLogs(environment.logger, level="WARNING"):
                await environment.capture_submission(capture)
            self.assertEqual([call.args[0][0] for call in
                              environment._run_docker_compose_command.await_args_list],
                             ["pause", "cp", "cp", "cp", "unpause"])
            self.assertNotEqual(copies[0].parent, copies[1].parent)
            self.assertEqual((capture / "answer.txt").read_text(), "complete answer")
            self.assertEqual((capture / "workspace/result.txt").read_text(), "submission")
            self.assertFalse(any(capture.glob(".copy-*")))

    async def test_capture_reconciles_pause_failures_before_copying(self):
        timeout = RuntimeError("Command timed out after 30 seconds")
        cases = (
            ("paused after timeout", [timeout], ["state=paused"], ["pause", "ps"], "unpause"),
            ("still running", [timeout, None], ["state=running"], ["pause", "ps", "pause"], "unpause"),
            ("late pause", [timeout, RuntimeError("container already paused")],
             ["state=running", "state=paused"], ["pause", "ps", "pause", "ps"], "unpause"),
            ("pause unsupported", [RuntimeError("unable to freeze")], [], ["pause", "stop"], "start"),
        )
        for label, pauses, states, before_copy, restore in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as directory:
                with patch.object(DockerEnvironment, "__init__", return_value=None):
                    environment = VenusDockerEnvironment()
                pause_results = iter(pauses)
                status_rows = iter(states)

                async def compose(command, *, timeout_sec):
                    operation = command[0]
                    if operation == "pause" and (error := next(pause_results)) is not None:
                        raise error
                    if operation == "ps":
                        self.assertEqual(command, ["ps", "--all", "--format", "state={{.State}}", "main"])
                        return ExecResult(stdout="Compose warning\n" + next(status_rows), stderr=None, return_code=0)
                    if operation == "cp":
                        target = Path(command[2])
                        if command[1] == "main:/app/.":
                            target.mkdir()
                        else:
                            target.write_text("sealed answer")

                environment._run_docker_compose_command = AsyncMock(side_effect=compose)
                capture = Path(directory)
                await environment.capture_submission(capture)
                self.assertEqual([call.args[0][0] for call in
                                  environment._run_docker_compose_command.await_args_list],
                                 before_copy + ["cp", "cp", restore])
                self.assertEqual((capture / "answer.txt").read_text(), "sealed answer")
                self.assertTrue((capture / "workspace").is_dir())

    async def test_capture_stops_when_pause_cannot_be_confirmed(self):
        timeout = TimeoutError("pause timeout")
        running = ExecResult(stdout="state=running", stderr=None, return_code=0)
        ambiguous = ExecResult(stdout="state=paused\nstate=running", stderr=None, return_code=0)
        cases = (
            ([timeout, ambiguous, None], ["pause", "ps", "unpause"]),
            ([timeout, running, timeout, running, None], ["pause", "ps", "pause", "ps", "unpause"]),
            ([timeout, RuntimeError("cannot query state"), None], ["pause", "ps", "unpause"]),
            ([RuntimeError("permission denied"), None], ["pause", "unpause"]),
        )
        for results, expected in cases:
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as directory:
                with patch.object(DockerEnvironment, "__init__", return_value=None):
                    environment = VenusDockerEnvironment()
                environment._run_docker_compose_command = AsyncMock(side_effect=results)
                capture = Path(directory)
                with self.assertRaises((RuntimeError, TimeoutError)):
                    await environment.capture_submission(capture)
                self.assertEqual([call.args[0][0] for call in
                                  environment._run_docker_compose_command.await_args_list], expected)
                self.assertEqual(list(capture.iterdir()), [])

    async def test_failed_capture_retains_partial_files_without_sealing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task = root / "task"
            (task / "environment").mkdir(parents=True)
            (task / "venus.json").write_text('{"benchmark":"venus","query_id":"example"}')

            async def capture(path):
                (path / "workspace").mkdir()
                (path / "workspace" / "output.txt").write_text("preserved evidence")
                raise FileNotFoundError("answer.txt")

            paths = SimpleNamespace(trial_dir=root / "trial")
            paths.trial_dir.mkdir()
            environment = SimpleNamespace(environment_dir=task / "environment", capture_submission=capture)
            verifier = HostVerifier(task=None, trial_paths=paths, environment=environment,
                                    grader_image="sha256:" + "a" * 64)
            with self.assertRaisesRegex(FileNotFoundError, "answer.txt"):
                await verifier.verify()
            private = paths.trial_dir / "venus-grader"
            self.assertFalse((private / "submission").exists())
            self.assertEqual((private / "capture-failed/workspace/output.txt").read_text(), "preserved evidence")

    def test_skilleval_dotted_task_id_can_be_prepared_and_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task_id = "sb-skillssh-evalhard100-20260707-r00-k2-0071-secrets-scan-next.js-security-scan"
            source = root / "dataset" / "tasks" / task_id
            (source / "environment").mkdir(parents=True)
            (source / "instruction.md").write_text("Complete the task.", encoding="utf-8")
            destination = root / "prepared"
            args = SimpleNamespace(benchmark="skilleval", setting="none", agent_image="test:local")
            row = {"query_id": task_id, "timeout_seconds": 1800}

            generate_task(args, row, root / "dataset", destination, manifest_hash=None)

            descriptor = json.loads((destination / task_id / "venus.json").read_bytes())
            self.assertEqual(descriptor["query_id"], task_id)
            self.assertEqual(source_binding(descriptor), {"task": file_tree(source)})

    def test_agent_receives_no_host_log_mounts(self):
        mounts = [
            {"type": "bind", "source": "/saved/verifier", "target": "/logs/verifier"},
            {"type": "bind", "source": "/saved/agent", "target": "/logs/agent/"},
            {"type": "bind", "source": "/saved/artifacts", "target": "/logs/artifacts"},
        ]
        with patch.object(DockerEnvironment, "__init__", return_value=None) as parent:
            VenusDockerEnvironment(mounts=mounts)
        self.assertEqual(parent.call_args.kwargs["mounts"], mounts[2:])

    async def test_opencode_trajectory_uses_host_captured_stdout(self):
        with tempfile.TemporaryDirectory() as directory:
            logs = Path(directory)
            agent = PreinstalledOpenCode(logs_dir=logs, model_name="venus/test")
            with patch.object(DockerEnvironment, "__init__", return_value=None):
                environment = VenusDockerEnvironment()
            environment._output_callbacks = ContextVar("output_callbacks", default=())
            # A single event exceeds the stream's default line limit.
            message = "轨" * 30000
            events = [
                {"type": "step_start", "sessionID": "captured-session"},
                {"type": "text", "part": {"type": "text", "text": message}},
                {"type": "step_finish", "part": {"tokens": {"input": 12, "output": 3}}},
            ]
            stdout = "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events)

            async def execute(command, **kwargs):
                if "opencode --model=" not in command:
                    return ExecResult(return_code=0)
                self.assertNotIn("tee", command)
                process = await asyncio.create_subprocess_exec(
                    sys.executable, "-c",
                    "import sys; sys.stdout.buffer.write(sys.argv[1].encode('utf-8'))", stdout,
                    stdout=asyncio.subprocess.PIPE,
                )
                return await environment._collect_streamed_output(
                    process, timeout_sec=10, on_output=environment._output_callback(),
                )

            environment.exec = execute
            context = AgentContext()
            await agent.run("solve the task", environment, context)
            agent.populate_context_post_run(context)
            self.assertEqual((logs / "opencode.txt").read_text(), stdout)
            trajectory = json.loads((logs / "trajectory.json").read_text())
            self.assertEqual(trajectory["session_id"], "captured-session")
            self.assertEqual(trajectory["steps"][-1]["message"], message)
            self.assertEqual(context.n_input_tokens, 12)

    async def test_cancelled_capture_keeps_stdout_and_reaps_process(self):
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-c", "import time; print('partial event', flush=True); time.sleep(60)",
            stdout=asyncio.subprocess.PIPE,
        )
        started = asyncio.Event()
        output = []

        async def capture(chunk, _stream):
            output.append(chunk)
            started.set()

        capture_task = asyncio.create_task(VenusDockerEnvironment._collect_streamed_output(
            process, timeout_sec=None, on_output=capture,
        ))
        try:
            await asyncio.wait_for(started.wait(), timeout=10)
        finally:
            capture_task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await capture_task
        self.assertEqual("".join(output), "partial event\n")
        self.assertIsNotNone(process.returncode)

    async def test_prebuilt_start_uploads_only_protocol_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("workspace", "submission", "skills"):
                (root / name).mkdir()
            with patch.object(DockerEnvironment, "__init__", return_value=None):
                environment = VenusDockerEnvironment()
            environment.environment_dir = root
            environment.run_setup = AsyncMock()
            environment.upload_dir = AsyncMock()
            environment.upload_file = AsyncMock()

            async def start(instance, force_build):
                await instance._upload_environment_dir_after_start()

            with patch.object(DockerEnvironment, "start", start):
                await environment.start(False)
            self.assertEqual(
                [entry.args for entry in environment.upload_dir.await_args_list],
                [(root / "workspace", "/app"), (root / "skills", "/harbor/skills")],
            )

    async def test_failed_score_can_be_recovered_from_the_original_submission(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset"
            (dataset / "tasks/example").mkdir(parents=True)
            (dataset / "tooling").mkdir()
            manifest = b'{"query_id":"example"}\n'
            (dataset / "manifest.jsonl").write_bytes(manifest)
            task = root / "tasks/example"
            (task / "environment").mkdir(parents=True)
            descriptor = {
                "benchmark": "venus", "query_id": "example", "dataset_root": str(dataset),
                "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
            }
            (task / "venus.json").write_text(json.dumps(descriptor))
            jobs = root / "jobs"
            trial = jobs / "job/trial"
            (trial / "verifier").mkdir(parents=True)
            (trial / "agent").mkdir()
            trajectory = '{"session_id":"captured-session","steps":[]}'
            (trial / "agent/trajectory.json").write_text(trajectory)
            reward = trial / "verifier/reward.json"
            paths = SimpleNamespace(trial_dir=trial, agent_dir=trial / "agent", reward_json_path=reward)

            async def capture(path):
                (path / "workspace").mkdir()
                (path / "answer.txt").write_text("saved submission")

            environment = SimpleNamespace(environment_dir=task / "environment", capture_submission=capture)
            verifier = HostVerifier(task=None, trial_paths=paths, environment=environment,
                                    grader_image="sha256:" + "a" * 64)
            with patch("venus_harbor.grading.grade_venus", side_effect=RuntimeError("grading failed")):
                with self.assertRaisesRegex(RuntimeError, "grading failed"):
                    await verifier.verify()
            self.assertFalse(reward.exists())
            snapshot = trial / "venus-grader/submission"
            self.assertEqual((snapshot / "answer.txt").read_text(), "saved submission")
            self.assertEqual((snapshot / "trajectory.json").read_text(), trajectory)
            result = trial / "result.json"
            result.write_text(json.dumps({"config": {"task": {"path": str(task)}}}))
            original = result.read_bytes()
            partial = summarize(jobs, ["example", "missing"], 1)
            self.assertEqual((partial["missing_trials"], partial["unscored_trials"]), (1, 1))
            self.assertIsNone(partial["mean_reward"])

            output = root / "recovery"
            with patch("venus_harbor.grading.grade_venus", return_value=0.0):
                recovered = await grade_saved(snapshot, output, result)
            self.assertEqual(recovered["score"], 0.0)
            self.assertEqual(result.read_bytes(), original)
            self.assertFalse(reward.exists())
            summary = summarize(jobs, ["example"], 1, [output / "grading.json"])
            self.assertEqual(summary["status"], "complete")
            self.assertEqual(summary["mean_reward"], 0.0)
            (snapshot / "answer.txt").write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                await grade_saved(snapshot, root / "changed-recovery", result)
