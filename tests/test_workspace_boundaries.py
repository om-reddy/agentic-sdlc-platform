"""Import-boundary tests: the workspace package stands alone (ADR-0009, section 1).

``agentic_sdlc.workspace`` may import only the Python standard library, Pydantic and itself. Only
the tools package, the CLI and the CLI's two modules use it.
"""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import agentic_sdlc.workspace

WORKSPACE_DIR = Path(agentic_sdlc.workspace.__file__).parent
WORKSPACE_MODULES = sorted(WORKSPACE_DIR.glob("*.py"))
SOURCE_DIR = WORKSPACE_DIR.parent
PACKAGE = "agentic_sdlc.workspace"
ALLOWED_THIRD_PARTY = {"pydantic"}
ALLOWED_USERS = {"tools", "cli.py", "run_log.py", "run_settings.py", "orchestration"}


def imported_modules(path: Path) -> set[str]:
    """Absolute names of every module that a source file imports."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "this project uses absolute imports"
            names.add(node.module or "")
    return names


def is_allowed(module: str) -> bool:
    top_level = module.split(".")[0]
    return (
        module == PACKAGE
        or module.startswith(PACKAGE + ".")
        or top_level in sys.stdlib_module_names
        or top_level in ALLOWED_THIRD_PARTY
    )


@pytest.mark.parametrize(
    "module",
    [
        "anthropic",
        "httpx2",
        "agentic_sdlc.agents",
        "agentic_sdlc.cli",
        "agentic_sdlc.domain.requirements",
        "agentic_sdlc.llm",
        "agentic_sdlc.tools",
        "agentic_sdlc.workspaces",
    ],
)
def test_the_rule_rejects_every_other_package(module: str) -> None:
    assert not is_allowed(module)


@pytest.mark.parametrize("path", WORKSPACE_MODULES, ids=lambda path: path.name)
def test_modules_import_only_the_standard_library_pydantic_and_workspace(path: Path) -> None:
    assert sorted(name for name in imported_modules(path) if not is_allowed(name)) == []


def test_only_the_tools_the_cli_and_the_steps_use_the_workspace() -> None:
    users = {
        path.relative_to(SOURCE_DIR).parts[0]
        for path in SOURCE_DIR.rglob("*.py")
        if WORKSPACE_DIR not in path.parents
        and any(name.startswith(PACKAGE) for name in imported_modules(path))
    }
    assert users == ALLOWED_USERS


def test_importing_the_package_loads_no_other_application_package() -> None:
    code = (
        "import sys, agentic_sdlc.workspace;"
        "print(sorted(m for m in sys.modules if m.startswith(('agentic_sdlc.', 'anthropic'))"
        " and not m.startswith('agentic_sdlc.workspace')))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=True
    )
    assert result.stdout.strip() == "[]"
