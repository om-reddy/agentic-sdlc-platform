"""Boundary tests: what the tools package may import, and that no agent can write (ADR-0009)."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import agentic_sdlc.tools
import agentic_sdlc.workspace

TOOLS_DIR = Path(agentic_sdlc.tools.__file__).parent
TOOLS_MODULES = sorted(TOOLS_DIR.glob("*.py"))
SOURCE_DIR = TOOLS_DIR.parent
PACKAGE = "agentic_sdlc.tools"

# A short list instead of the whole standard library. Without os, pathlib, subprocess or socket,
# a tool can reach files only through the workspace, and nothing else at all.
ALLOWED = {
    "agentic_sdlc.workspace",
    "agentic_sdlc.workspace.files",
    "collections.abc",
    "dataclasses",
    "enum",
    "json",
    "pydantic",
    "re",
    "typing",
}
ALLOWED_USERS = {"agents", "cli.py", "orchestration"}  # only its steps, see its own tests
WRITE_NAMES = {"ProjectWriter", "write_file", "WriteFileArguments", "write_text"}


def imported_modules(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "this project uses absolute imports"
            names.add(node.module or "")
    return names


def used_names(source: str) -> set[str]:
    """Every name a source file uses in code, not in comments or strings."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.alias):
            names.update(node.name.split("."))
    return names


def package_of(path: Path) -> str:
    return path.relative_to(SOURCE_DIR).parts[0]


@pytest.mark.parametrize("path", TOOLS_MODULES, ids=lambda path: path.name)
def test_modules_import_only_what_tools_need(path: Path) -> None:
    own = {name for name in imported_modules(path) if name.startswith(PACKAGE)}
    assert imported_modules(path) - own <= ALLOWED


@pytest.mark.parametrize("path", TOOLS_MODULES, ids=lambda path: path.name)
def test_modules_do_not_open_or_run_anything_themselves(path: Path) -> None:
    forbidden = {"open", "eval", "exec", "__import__"}
    assert used_names(path.read_text(encoding="utf-8")).isdisjoint(forbidden)


def test_only_the_agents_the_cli_and_the_steps_use_the_tools() -> None:
    users = {
        package_of(path)
        for path in SOURCE_DIR.rglob("*.py")
        if TOOLS_DIR not in path.parents
        and any(name.startswith(PACKAGE) for name in imported_modules(path))
    }
    assert users == ALLOWED_USERS


@pytest.mark.parametrize(
    "source",
    [
        "from agentic_sdlc.tools.files import write_file as w",
        "import agentic_sdlc.workspace.files as f\nf.ProjectWriter(files)",
    ],
)
def test_the_write_check_sees_imports_and_attributes(source: str) -> None:
    assert not used_names(source).isdisjoint(WRITE_NAMES)


def test_no_production_code_can_write_to_a_project() -> None:
    users = {
        str(path.relative_to(SOURCE_DIR))
        for path in SOURCE_DIR.rglob("*.py")
        if not used_names(path.read_text(encoding="utf-8")).isdisjoint(WRITE_NAMES)
    }
    # tools/files.py defines the tool. workspace/files.py only defines the writer.
    assert users == {"tools/files.py"}


def test_write_access_is_not_a_public_name() -> None:
    for package in (agentic_sdlc.tools, agentic_sdlc.workspace):
        assert WRITE_NAMES.isdisjoint(package.__all__)
        assert WRITE_NAMES.isdisjoint(vars(package))


def test_public_names_are_all_importable_from_the_package() -> None:
    for name in agentic_sdlc.tools.__all__:
        assert hasattr(agentic_sdlc.tools, name), name


def test_importing_the_package_loads_only_the_workspace() -> None:
    code = (
        "import sys, agentic_sdlc.tools;"
        "print(sorted(m for m in sys.modules if m.startswith(('agentic_sdlc.', 'anthropic'))"
        " and not m.startswith(('agentic_sdlc.tools', 'agentic_sdlc.workspace'))))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=True
    )
    assert result.stdout.strip() == "[]"
