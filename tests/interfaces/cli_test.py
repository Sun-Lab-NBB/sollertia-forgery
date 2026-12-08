"""Contains tests for the AI agent guard of the slf command-line interface."""

from __future__ import annotations

from typing import TYPE_CHECKING

import click
import pytest
from click.testing import CliRunner

from sollertia_forgery.interfaces.agent_guard import _AGENT_REPLACEMENTS, AgentGuardedGroup
from sollertia_forgery.interfaces.entry_points import slf_cli

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def human_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Removes the AI agent environment variables, so that each test starts from a human caller."""
    for variable in ("CLAUDECODE", "CLAUDE_CODE_CHILD_SESSION", "ATARAXIS_AGENT_CLI"):
        monkeypatch.delenv(name=variable, raising=False)


def test_agent_replacements_cover_every_command() -> None:
    """Verifies that the replacement entries match the commands one to one and that every group is guarded."""
    commands = _collect_commands(group=slf_cli, path="slf")

    assert {path for path, command in commands.items() if not isinstance(command, click.Group)} == set(
        _AGENT_REPLACEMENTS
    )
    assert isinstance(slf_cli, AgentGuardedGroup)
    assert all(
        isinstance(command, AgentGuardedGroup) for command in commands.values() if isinstance(command, click.Group)
    )


@pytest.mark.parametrize(
    "environment, arguments, expected",
    [
        ({}, ["process", "runtime"], "runtime"),
        ({"CLAUDECODE": "1"}, ["plan", "session"], "session"),
        ({"CLAUDE_CODE_CHILD_SESSION": "1", "ATARAXIS_AGENT_CLI": "1"}, ["checksum"], "checksum"),
        ({"CLAUDE_CODE_CHILD_SESSION": "1"}, ["process", "runtime", "--help"], "runtime"),
        ({"CLAUDE_CODE_CHILD_SESSION": "1"}, ["mcp"], "mcp"),
    ],
)
def test_agent_guard_allows(
    monkeypatch: pytest.MonkeyPatch, environment: dict[str, str], arguments: list[str], expected: str
) -> None:
    """Verifies that human, MCP server, override, help, and unreplaced command calls pass the guard."""
    for variable, value in environment.items():
        monkeypatch.setenv(name=variable, value=value)

    assert _resolve_command(arguments=arguments).name == expected


def test_agent_guard_passes_an_unresolved_command(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies that the guard returns an unknown name untouched when Click resolves without failing."""
    monkeypatch.setenv(name="CLAUDE_CODE_CHILD_SESSION", value="1")
    context = click.Context(command=slf_cli, info_name="slf", resilient_parsing=True)

    _, command, _ = slf_cli.resolve_command(ctx=context, args=["unknown"])

    assert command is None


@pytest.mark.parametrize(
    "arguments, command, tool",
    [
        (["checksum"], "slf checksum", "'checksum' pipeline"),
        (["forge"], "slf forge", "define_forging_dataset_tool"),
        (["server", "pull"], "slf server pull", "pull_remote_path_tool"),
        (["manifest", "print"], "slf manifest print", "read_project_manifest_tool"),
    ],
)
def test_agent_guard_refuses(monkeypatch: pytest.MonkeyPatch, arguments: list[str], command: str, tool: str) -> None:
    """Verifies that an AI agent's call to a replaced command is refused before the command runs."""
    monkeypatch.setenv(name="CLAUDE_CODE_CHILD_SESSION", value="1")

    result = CliRunner().invoke(cli=slf_cli, args=arguments)

    assert isinstance(result.exception, PermissionError)
    assert f"'{command}'" in str(result.exception)
    assert tool in str(result.exception)
    assert "sollertia-forgery" in str(result.exception)
    assert "forging:cli-reference" in str(result.exception)


def test_agent_guard_refuses_past_group_options(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verifies that a group option placed ahead of the subcommand name leaves the subcommand guarded."""
    monkeypatch.setenv(name="CLAUDE_CODE_CHILD_SESSION", value="1")

    result = CliRunner().invoke(cli=slf_cli, args=["process", "-sp", str(tmp_path), "runtime"])

    assert isinstance(result.exception, PermissionError)
    assert "'slf process runtime'" in str(result.exception)


def _collect_commands(group: click.Group, path: str) -> dict[str, click.Command]:
    """Maps the full name of every command and subgroup below the group to its Click object."""
    commands: dict[str, click.Command] = {}
    for name, command in group.commands.items():
        commands[f"{path} {name}"] = command
        if isinstance(command, click.Group):
            commands.update(_collect_commands(group=command, path=f"{path} {name}"))
    return commands


def _resolve_command(arguments: list[str]) -> click.Command:
    """Resolves the command named by the arguments through each group's resolve_command() method, without running it."""
    context = click.Context(command=slf_cli, info_name="slf")
    group: click.Group = slf_cli
    remaining = arguments
    while True:
        _, command, remaining = group.resolve_command(ctx=context, args=remaining)
        assert command is not None
        if not isinstance(command, click.Group):
            return command
        context = click.Context(command=command, info_name=command.name, parent=context)
        group = command
