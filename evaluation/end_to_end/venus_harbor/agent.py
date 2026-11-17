"""OpenCode adapter for an image that already contains the CLI."""

import json
from typing import override

from harbor.agents.installed.opencode import OpenCode
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext


class PreinstalledOpenCode(OpenCode):
    """Reuse the pinned OpenCode binary baked into the task image.

    Harbor's built-in OpenCode adapter installs the npm package during every
    trial setup. This variant retains the built-in run and ATIF conversion
    behavior but replaces installation with a local availability check.
    """

    def _parse_stdout(self):
        try:
            return super()._parse_stdout()
        except UnicodeDecodeError as error:
            # A stopped process can leave one UTF-8 character incomplete at
            # EOF. Preserve every complete event; do not alter the raw file or
            # hide malformed bytes anywhere else in the stream.
            if error.reason != "unexpected end of data" or error.end != len(error.object):
                raise
            text = error.object[:error.start].decode("utf-8")
            events = []
            for line in text.splitlines():
                try:
                    events.append(json.loads(line.strip()))
                except json.JSONDecodeError:
                    continue
            self.logger.warning("Ignored incomplete UTF-8 character at stdout EOF")
            return events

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
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        try:
            await super().run(instruction, environment, context)
        finally:
            # Docker tasks mount /logs directly into the host trial directory,
            # so Harbor's download-time exclude_logs filter cannot remove these
            # native session trees. Keep ATIF/opencode.txt, but remove XDG state.
            try:
                await self.exec_as_agent(
                    environment,
                    command=(
                        "rm -rf -- /logs/agent/opencode/xdg-data "
                        "/logs/agent/opencode/xdg-state"
                    ),
                )
            except Exception:
                # Never replace the agent's real result/exception with a
                # best-effort log cleanup failure. The batch launcher repeats
                # the cleanup against the host-side run directory on exit.
                self.logger.warning("Failed to remove OpenCode XDG state", exc_info=True)
