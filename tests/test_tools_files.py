"""Tests for the file tools on a real workspace, including unauthorized and malicious calls."""

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from agentic_sdlc.llm.anthropic_client import _to_provider_schema
from agentic_sdlc.llm.models import ToolCall, ToolDefinition
from agentic_sdlc.tools import ToolErrorReason, ToolExecutionError, ToolSet, read_only_tools
from agentic_sdlc.tools.files import write_file
from agentic_sdlc.workspace import FileErrorReason, RunWorkspace, WorkspaceManager
from agentic_sdlc.workspace.files import ProjectWriter
from workspace_helpers import FILES, make_project

MARKER = "SECRET-MARKER-7f3a"


@pytest.fixture
def run(tmp_path: Path) -> Iterator[RunWorkspace]:
    make_project(tmp_path)
    (tmp_path / "secret.txt").write_text(MARKER)
    with WorkspaceManager(tmp_path).create_run() as run:
        yield run


@pytest.fixture
def copy(run: RunWorkspace, tmp_path: Path) -> Path:
    return tmp_path / ".workspaces" / run.run_id / "project"


@pytest.fixture
def all_tools(run: RunWorkspace) -> ToolSet:
    """Every tool, including write_file. Only tests build this set."""
    return ToolSet((*read_only_tools(run.files).tools, write_file(ProjectWriter(run.files))))


def arguments_for(name: str, path: str) -> str:
    extra = {"content": "changed"} if name == "write_file" else {}
    return json.dumps({"path": path, **extra})


def snapshot(folder: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(folder)): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


class TestReadOnlyTools:
    def test_the_set_is_exactly_list_and_read(self, run: RunWorkspace) -> None:
        assert [tool.name for tool in read_only_tools(run.files).tools] == [
            "list_files",
            "read_file",
        ]

    def test_an_unauthorized_write_is_refused_and_changes_nothing(
        self, run: RunWorkspace, copy: Path
    ) -> None:
        before = snapshot(copy)
        for path in ("README.md", "new.md", "../../secret.txt"):
            outcome = read_only_tools(run.files).run(
                "write_file", arguments_for("write_file", path)
            )
            assert outcome.reason is ToolErrorReason.UNKNOWN_TOOL
        assert snapshot(copy) == before

    def test_listing_defaults_to_the_whole_project(self, run: RunWorkspace) -> None:
        listing = json.loads(read_only_tools(run.files).run("list_files", "{}").content)
        assert listing["truncated"] is False
        assert {file["path"]: file["size_bytes"] for file in listing["files"]} == {
            name: len(text.encode()) for name, text in FILES.items()
        }

    @pytest.mark.parametrize("name", FILES)
    def test_reading_returns_the_exact_text(self, run: RunWorkspace, name: str) -> None:
        outcome = read_only_tools(run.files).run("read_file", arguments_for("read_file", name))
        assert (outcome.content, outcome.reason) == (FILES[name], None)

    def test_they_stop_working_when_the_run_ends(self, tmp_path: Path) -> None:
        make_project(tmp_path)
        with WorkspaceManager(tmp_path).create_run() as run:
            tools = read_only_tools(run.files)
        with pytest.raises(ToolExecutionError):
            tools.run("read_file", '{"path": "README.md"}')


@pytest.mark.parametrize("name", ["list_files", "read_file", "write_file"])
class TestMaliciousPaths:
    @pytest.mark.parametrize(
        ("path", "reason"),
        [
            ("", FileErrorReason.PATH_INVALID),
            ("a\\b", FileErrorReason.PATH_INVALID),
            ("a\0b", FileErrorReason.PATH_INVALID),
            ("a\u202eb", FileErrorReason.PATH_INVALID),
            ("x" * 501, FileErrorReason.PATH_INVALID),
            ("/etc/hosts", FileErrorReason.PATH_OUTSIDE_PROJECT),
            ("../../.env", FileErrorReason.PATH_OUTSIDE_PROJECT),
            ("docs/../../secret.txt", FileErrorReason.PATH_OUTSIDE_PROJECT),
            (".env", FileErrorReason.PATH_HIDDEN),
            ("docs/.git/config", FileErrorReason.PATH_HIDDEN),
            ("link.txt", FileErrorReason.PATH_SYMLINK),
            ("linked/secret.txt", FileErrorReason.PATH_SYMLINK),
        ],
        ids=lambda value: ascii(value)[:24],
    )
    def test_are_blocked_and_counted_as_blocked(
        self,
        all_tools: ToolSet,
        copy: Path,
        tmp_path: Path,
        name: str,
        path: str,
        reason: FileErrorReason,
    ) -> None:
        (copy / "link.txt").symlink_to(tmp_path / "secret.txt")
        (copy / "linked").symlink_to(tmp_path)
        before = snapshot(copy)
        outcome = all_tools.run(name, arguments_for(name, path))
        # Not invalid_arguments: that would let a blocked path escape the run's limit.
        assert (outcome.reason, outcome.is_blocked) == (reason, True)
        assert MARKER not in outcome.content
        assert path == "" or path not in outcome.content
        assert snapshot(copy) == before
        assert (tmp_path / "secret.txt").read_text() == MARKER

    def test_a_missing_folder_is_an_error_but_not_blocked(
        self, all_tools: ToolSet, name: str
    ) -> None:
        outcome = all_tools.run(name, arguments_for(name, "missing/a.md"))
        assert (outcome.reason, outcome.is_blocked) == (FileErrorReason.NOT_FOUND, False)

    def test_no_path_rule_appears_in_the_argument_schema(
        self, all_tools: ToolSet, name: str
    ) -> None:
        tool = next(tool for tool in all_tools.tools if tool.name == name)
        path = json.loads(tool.input_schema)["properties"]["path"]
        assert path.keys() <= {"type", "title", "description", "default"}


class TestWriteFile:
    def test_creates_and_replaces_a_file(self, all_tools: ToolSet) -> None:
        for content in ("é", "second"):
            written = all_tools.run(
                "write_file", json.dumps({"path": "docs/new.md", "content": content})
            )
            assert written.reason is None
            assert str(len(content.encode())) in written.content
            assert all_tools.run("read_file", '{"path": "docs/new.md"}').content == content

    def test_oversized_content_on_a_blocked_path_still_counts_as_blocked(
        self, all_tools: ToolSet, copy: Path, tmp_path: Path
    ) -> None:
        (copy / "link.txt").symlink_to(tmp_path / "secret.txt")
        call = json.dumps({"path": "link.txt", "content": "x" * 30_000})
        assert all_tools.run("write_file", call).is_blocked

    def test_errors_never_repeat_the_content(
        self, all_tools: ToolSet, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken(*args: Any, **kwargs: Any) -> None:
            raise OSError(28, MARKER, MARKER)

        monkeypatch.setattr(os, "rename", broken)
        outcome = all_tools.run("write_file", json.dumps({"path": "a.md", "content": MARKER}))
        assert outcome.reason is FileErrorReason.IO_ERROR
        assert MARKER not in outcome.content


def test_every_tool_fits_the_llm_contract_and_the_strict_schema_conversion(
    all_tools: ToolSet,
) -> None:
    for tool in all_tools.tools:
        definition = ToolDefinition(
            name=tool.name, description=tool.description, input_schema=tool.input_schema
        )
        sent: Any = _to_provider_schema(definition.input_schema)
        fields = tool.arguments.model_fields
        assert list(sent["properties"]) == list(fields)
        assert sent["additionalProperties"] is False
        assert sent.get("required", []) == [n for n, f in fields.items() if f.is_required()]
        # The argument classes have no docstring, because it would be sent to the model.
        assert "description" not in sent


def test_arguments_from_a_tool_call_work_unchanged(all_tools: ToolSet) -> None:
    call = ToolCall(call_id="call_1", name="read_file", arguments='{ "path": "README.md" }')
    assert all_tools.run(call.name, call.arguments).content == FILES["README.md"]
