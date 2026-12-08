"""Provides the Click group that refuses AI agent calls to the CLI commands replaced by MCP tools."""

import click
from ataraxis_base_utilities import guard_agent_call

_MCP_SERVER: str = "sollertia-forgery"
"""The name of the MCP server whose tools replace the CLI commands for AI agents."""

_CLI_REFERENCE_SKILL: str = "forging:cli-reference"
"""The name of the skill that documents when an AI agent may run a CLI command."""

_AGENT_REPLACEMENTS: dict[str, str | None] = {
    "slf mcp": None,
    "slf omp": None,
    "slf plan session": "the plan_session_jobs_tool tool",
    "slf plan dataset": "the plan_dataset_jobs_tool tool",
    "slf plan project": "the generate_project_plan_tool tool",
    "slf process video": "the prepare_batch_tool and execute_jobs_tool tools with the 'video' pipeline",
    "slf process microcontroller": (
        "the prepare_batch_tool and execute_jobs_tool tools with the 'microcontroller' pipeline"
    ),
    "slf process runtime": "the prepare_batch_tool and execute_jobs_tool tools with the 'runtime' pipeline",
    "slf process two-photon": "the prepare_batch_tool and execute_jobs_tool tools with the 'two_photon' pipeline",
    "slf forge": "the define_forging_dataset_tool, prepare_batch_tool, and execute_jobs_tool tools",
    "slf manifest create": "the generate_project_manifest_tool tool",
    "slf manifest print": "the read_project_manifest_tool tool",
    "slf checksum": "the prepare_batch_tool and execute_jobs_tool tools with the 'checksum' pipeline",
    "slf dataset-state": "the generate_dataset_state_tool tool",
    "slf reset": "the reset_processing_jobs_tool tool",
    "slf clean": "the clean_processing_output_tool tool",
    "slf server configure": "the write_server_configuration_tool tool",
    "slf server print": "the read_scheduler_jobs_tool tool",
    "slf server discover": "the discover_remote_project_tool tool",
    "slf server batches": "the get_processing_status_tool tool with the 'remote' host",
    "slf server retire-batch": "the retire_remote_batches_tool tool",
    "slf server pull": "the pull_remote_path_tool tool",
}
"""Maps the full name of every CLI command to the MCP tools that replace it for AI agents, or to None for a command
that AI agents may run."""


class AgentGuardedGroup(click.Group):
    """Refuses an AI agent's call to any subcommand replaced by an MCP tool."""

    group_class = type
    """Makes every subgroup declared through this group's group() decorator a guarded group as well."""

    def resolve_command(
        self, ctx: click.Context, args: list[str]
    ) -> tuple[str | None, click.Command | None, list[str]]:
        """Resolves the called subcommand, refusing an AI agent's call to a command replaced by an MCP tool.

        Args:
            ctx: The context of this group's invocation.
            args: The remaining command-line arguments, starting with the subcommand name.

        Returns:
            A tuple of the subcommand name, the subcommand, and the arguments that follow the subcommand name.

        Raises:
            PermissionError: If an AI agent calls a command replaced by an MCP tool.
        """
        name, command, remaining = super().resolve_command(ctx=ctx, args=args)
        if command is None or isinstance(command, click.Group):
            return name, command, remaining

        command_path = f"{ctx.command.name} {command.name}"
        parent = ctx.parent
        while parent is not None:
            command_path = f"{parent.command.name} {command_path}"
            parent = parent.parent

        # Forwards only Click's own help flags, since the guard lets through any call carrying '-h', which this CLI
        # never treats as a help request.
        guard_agent_call(
            server=_MCP_SERVER,
            command=command_path,
            replacement=_AGENT_REPLACEMENTS[command_path],
            skill=_CLI_REFERENCE_SKILL,
            arguments=[argument for argument in remaining if argument in ctx.help_option_names],
        )
        return name, command, remaining
