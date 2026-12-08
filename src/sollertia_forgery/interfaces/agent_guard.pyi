import click

_MCP_SERVER: str
_CLI_REFERENCE_SKILL: str
_AGENT_REPLACEMENTS: dict[str, str | None]

class AgentGuardedGroup(click.Group):
    group_class = type
    def resolve_command(
        self, ctx: click.Context, args: list[str]
    ) -> tuple[str | None, click.Command | None, list[str]]: ...
