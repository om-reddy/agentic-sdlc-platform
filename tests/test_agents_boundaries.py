"""Import-boundary tests: the agents package stays provider-neutral (ADR-0008).

``agentic_sdlc.agents`` may import only the Python standard library, Pydantic, its own
modules, the provider-neutral ``agentic_sdlc.llm`` package (never the Anthropic adapter), the
``agentic_sdlc.tools`` package (ADR-0009) and the domain, for ``AgentRole`` and ``Requirements``
only.
"""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import agentic_sdlc.agents

AGENTS_DIR = Path(agentic_sdlc.agents.__file__).parent
AGENT_MODULES = sorted(AGENTS_DIR.glob("*.py"))
ALLOWED_THIRD_PARTY = {"pydantic"}
ADAPTER_MODULE = "agentic_sdlc.llm.anthropic_client"
DOMAIN_NAMES = {
    "agentic_sdlc.domain.models": {"AgentRole"},
    "agentic_sdlc.domain.requirements": {"Requirements"},
}


def import_nodes(path: Path) -> list[ast.Import | ast.ImportFrom]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [node for node in ast.walk(tree) if isinstance(node, ast.Import | ast.ImportFrom)]


def imported_modules(path: Path) -> set[str]:
    """Absolute names of every module a source file imports."""
    names: set[str] = set()
    for node in import_nodes(path):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        else:
            # Relative imports (level > 0) stay inside the package.
            names.add(node.module or "" if node.level == 0 else "agentic_sdlc.agents")
    return names


def is_allowed(module: str) -> bool:
    top_level = module.split(".")[0]
    if module == ADAPTER_MODULE:
        return False
    return (
        module == "agentic_sdlc.agents"
        or module.startswith("agentic_sdlc.agents.")
        or module == "agentic_sdlc.llm"
        or module.startswith("agentic_sdlc.llm.")
        or module == "agentic_sdlc.tools"
        or module in DOMAIN_NAMES
        or top_level in sys.stdlib_module_names
        or top_level in ALLOWED_THIRD_PARTY
    )


@pytest.mark.parametrize(
    "module",
    [
        "anthropic",
        "httpx",
        "httpx2",
        ADAPTER_MODULE,
        "agentic_sdlc.web",
        "agentic_sdlc.services.agents",
        "agentic_sdlc.storage.repository",
        "agentic_sdlc.domain",
        "agentic_sdlc.tools.files",
        "agentic_sdlc.workspace",
    ],
)
def test_the_rule_rejects_providers_the_adapter_and_other_application_packages(
    module: str,
) -> None:
    assert not is_allowed(module)


def test_the_package_has_the_expected_modules() -> None:
    assert [path.name for path in AGENT_MODULES] == [
        "__init__.py",
        "bounded.py",
        "errors.py",
        "ledger.py",
        "models.py",
        "requirements.py",
        "runs.py",
    ]


@pytest.mark.parametrize("path", AGENT_MODULES, ids=lambda path: path.name)
def test_modules_import_only_allowed_packages(path: Path) -> None:
    disallowed = sorted(name for name in imported_modules(path) if not is_allowed(name))
    assert disallowed == []


@pytest.mark.parametrize("path", AGENT_MODULES, ids=lambda path: path.name)
def test_only_agent_role_and_requirements_are_imported_from_the_domain(path: Path) -> None:
    names = {
        (node.module, alias.name)
        for node in import_nodes(path)
        if isinstance(node, ast.ImportFrom) and node.module in DOMAIN_NAMES
        for alias in node.names
    }
    allowed = {(module, name) for module, names in DOMAIN_NAMES.items() for name in names}
    assert names <= allowed


def test_importing_the_package_loads_no_provider_sdk_or_unrelated_application_package() -> None:
    # A fresh interpreter, because other tests in this process import the SDK and the web app.
    script = (
        "import sys, agentic_sdlc.agents\n"
        "allowed = tuple('agentic_sdlc.' + name for name in "
        "('agents', 'llm', 'domain', 'tools', 'workspace'))\n"
        "loaded = sorted(n for n in sys.modules if n.split('.')[0] in "
        "{'anthropic', 'httpx', 'httpx2'} or n == 'agentic_sdlc.llm.anthropic_client' or "
        "(n.startswith('agentic_sdlc.') and not n.startswith(allowed)))\n"
        "print(loaded)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


def test_public_names_are_all_importable_from_the_package() -> None:
    for name in agentic_sdlc.agents.__all__:
        assert hasattr(agentic_sdlc.agents, name), name
