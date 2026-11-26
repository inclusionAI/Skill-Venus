"""Run preinstalled OpenCode and capture its event stream on the host."""

import shlex
from typing import override

from harbor.agents.installed.base import NonZeroAgentExitCodeError, with_prompt_template
from harbor.agents.installed.opencode import OpenCode
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext


class PreinstalledOpenCode(OpenCode):
    """Reuse the pinned OpenCode binary baked into the task image.

    The raw event stream and the ATIF derived from it live in a host-only log
    directory. Use Harbor's OpenCode configuration and ATIF converter.
    """

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        await self.exec_as_agent(
            environment,
            command=(
                "command -v node >/dev/null && "
                "command -v opencode >/dev/null && "
                "node_version=\"$(node --version)\" && "
                "opencode_version=\"$(opencode --version)\" && "
                "printf 'node=%s opencode=%s\\n' "
                "\"$node_version\" \"$opencode_version\" && "
                "case \"$node_version\" in v22.*) ;; *) exit 1 ;; esac && "
                "test \"$opencode_version\" = '1.18.23'"
            ),
        )

    @override
    def build_cli_flags(self) -> str:
        flags = super().build_cli_flags()
        return f"{flags} --title skilleval-trial".strip()

    @override
    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        if not self.model_name or "/" not in self.model_name:
            raise ValueError("Model name must be in the format provider/model_name")
        self._instruction = instruction
        env = {
            **self.model_connection.env,
            "OPENCODE_FAKE_VCS": "git",
            "XDG_DATA_HOME": "/logs/agent/opencode/xdg-data",
            "XDG_STATE_HOME": "/logs/agent/opencode/xdg-state",
        }
        try:
            for setup in (self._build_register_skills_command(), self._build_register_config_command()):
                if setup:
                    await self.exec_as_agent(environment, command=setup, env=env)

            resume = "--continue " if self._resume else ""
            command = (
                f"opencode --model={shlex.quote(self.model_name)} run --format=json "
                f"{resume}{self.build_cli_flags()} --thinking --dangerously-skip-permissions "
                f"-- {shlex.quote(instruction)} 2>&1 </dev/null"
            )
            (self.logs_dir / "trajectory.json").unlink(missing_ok=True)
            with (self.logs_dir / self._OUTPUT_FILENAME).open("w", encoding="utf-8") as log:
                async def capture(chunk, _stream):
                    log.write(chunk)

                with environment.scoped_output_callback(capture):
                    await self.exec_as_agent(environment, command=command, env=env)

            if messages := self._error_messages():
                raise NonZeroAgentExitCodeError(
                    "OpenCode emitted error event(s): " + "; ".join(messages[:3])
                )
        finally:
            # Discard the in-container native session state when the run ends.
            try:
                await self.exec_as_agent(
                    environment,
                    command=(
                        "rm -rf -- /logs/agent/opencode/xdg-data "
                        "/logs/agent/opencode/xdg-state"
                    ),
                )
            except Exception:
                self.logger.warning("Failed to remove OpenCode XDG state", exc_info=True)
