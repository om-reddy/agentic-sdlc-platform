"""Import-boundary tests: the llm package stays provider-neutral and independent (ADR-0008).

``agentic_sdlc.llm`` may import only the Python standard library, Pydantic and its own
modules: no provider SDK, no HTTP library and no other application package.
"""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import agentic_sdlc.llm

LLM_DIR = Path(agentic_sdlc.llm.__file__).parent
LLM_MODULES = sorted(LLM_DIR.glob("*.py"))
ALLOWED_THIRD_PARTY = {"pydantic"}


def imported_modules(path: Path) -> set[str]:
    """Absolute names of every module a source file imports."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            # Relative imports (level > 0) stay inside the package.
            names.add(node.module or "" if node.level == 0 else "agentic_sdlc.llm")
    return names


def is_allowed(module: str) -> bool:
    top_level = module.split(".")[0]
    return (
        module == "agentic_sdlc.llm"
        or module.startswith("agentic_sdlc.llm.")
        or top_level in sys.stdlib_module_names
        or top_level in ALLOWED_THIRD_PARTY
    )


@pytest.mark.parametrize(
    "module", ["anthropic", "httpx2", "httpx", "agentic_sdlc.domain.models", "agentic_sdlc.web"]
)
def test_the_rule_rejects_provider_sdks_and_other_application_packages(module: str) -> None:
    assert not is_allowed(module)


def test_the_package_has_the_expected_modules() -> None:
    assert [path.name for path in LLM_MODULES] == [
        "__init__.py",
        "client.py",
        "errors.py",
        "fake.py",
        "models.py",
        "settings.py",
    ]


@pytest.mark.parametrize("path", LLM_MODULES, ids=lambda path: path.name)
def test_modules_import_only_the_standard_library_pydantic_and_llm(path: Path) -> None:
    disallowed = sorted(name for name in imported_modules(path) if not is_allowed(name))
    assert disallowed == []


def test_importing_the_package_loads_no_provider_sdk_or_other_application_package() -> None:
    # A fresh interpreter, because other tests in this process import the Anthropic SDK.
    script = (
        "import sys, agentic_sdlc.llm\n"
        "loaded = sorted(n for n in sys.modules if n.split('.')[0] in "
        "{'anthropic', 'httpx', 'httpx2'} or (n.startswith('agentic_sdlc.') "
        "and not n.startswith('agentic_sdlc.llm')))\n"
        "print(loaded)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


def test_public_names_are_all_importable_from_the_package() -> None:
    for name in agentic_sdlc.llm.__all__:
        assert hasattr(agentic_sdlc.llm, name), name
