"""Import-boundary tests for the CLI (ADR-0008).

``agentic_sdlc.cli`` is the composition root. It may import the standard library, the
``agentic_sdlc`` package itself (for ``__version__``), ``agentic_sdlc.agents`` and
``agentic_sdlc.llm`` (including the Anthropic adapter, which it creates). It never imports a
provider SDK directly, and never the web application, services, storage or domain packages.
"""

import ast
import sys
from pathlib import Path

import pytest

import agentic_sdlc.cli

CLI_PATH = Path(agentic_sdlc.cli.__file__)
ALLOWED_PACKAGES = ("agentic_sdlc.agents", "agentic_sdlc.llm")


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
    return names


def is_allowed(module: str) -> bool:
    if module == "agentic_sdlc":
        return True
    if any(module == package or module.startswith(package + ".") for package in ALLOWED_PACKAGES):
        return True
    return module.split(".")[0] in sys.stdlib_module_names


@pytest.mark.parametrize(
    "module",
    ["anthropic", "httpx2", "agentic_sdlc.web", "agentic_sdlc.storage", "agentic_sdlc.domain"],
)
def test_the_rule_rejects_sdks_and_other_application_packages(module: str) -> None:
    assert not is_allowed(module)


def test_the_cli_imports_only_the_standard_library_agents_and_llm() -> None:
    assert sorted(name for name in imported_modules(CLI_PATH) if not is_allowed(name)) == []


ADAPTER = "agentic_sdlc.llm.anthropic_client"


def module_level_imports(path: Path) -> set[str]:
    """Modules imported at the top level of a file, outside any function."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
    return names


def test_the_adapter_and_sdk_are_never_imported_at_module_level() -> None:
    # The SDK reads ANTHROPIC_LOG when imported, so it must load only after the CLI has
    # checked the environment (see cli.anthropic_client_factory).
    top_level = module_level_imports(CLI_PATH)
    assert ADAPTER not in top_level
    assert not any(name.split(".")[0] == "anthropic" for name in top_level)


def test_the_adapter_is_imported_only_inside_the_default_factory() -> None:
    tree = ast.parse(CLI_PATH.read_text(encoding="utf-8"))
    importers = sorted(
        function.name
        for function in ast.walk(tree)
        if isinstance(function, ast.FunctionDef)
        for node in ast.walk(function)
        if isinstance(node, ast.ImportFrom) and node.module == ADAPTER
    )
    assert importers == ["anthropic_client_factory"]
