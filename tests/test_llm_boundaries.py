"""Import-boundary tests: the llm package stays provider-neutral and independent (ADR-0008).

``agentic_sdlc.llm`` may import only the Python standard library, Pydantic and its own
modules: no provider SDK, no HTTP library and no other application package. The one exception
is ``anthropic_client.py``, the adapter, which is the only application module allowed to
import the Anthropic SDK.
"""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import agentic_sdlc.llm

LLM_DIR = Path(agentic_sdlc.llm.__file__).parent
LLM_MODULES = sorted(LLM_DIR.glob("*.py"))
SOURCE_DIR = LLM_DIR.parent
ALLOWED_THIRD_PARTY = {"pydantic"}
ADAPTER = LLM_DIR / "anthropic_client.py"
PROVIDER_PACKAGES = {"anthropic", "httpx", "httpx2"}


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
        "anthropic_client.py",
        "client.py",
        "errors.py",
        "fake.py",
        "models.py",
        "settings.py",
    ]


@pytest.mark.parametrize(
    "path", [p for p in LLM_MODULES if p != ADAPTER], ids=lambda path: path.name
)
def test_modules_import_only_the_standard_library_pydantic_and_llm(path: Path) -> None:
    disallowed = sorted(name for name in imported_modules(path) if not is_allowed(name))
    assert disallowed == []


def test_the_adapter_adds_only_the_anthropic_sdk() -> None:
    # httpx2 is a development dependency: the adapter must not need it at run time.
    extra = sorted(name for name in imported_modules(ADAPTER) if not is_allowed(name))
    assert {name.split(".")[0] for name in extra} == {"anthropic"}


def test_only_the_adapter_imports_a_provider_sdk_anywhere_in_the_application() -> None:
    importers = sorted(
        str(path.relative_to(SOURCE_DIR))
        for path in SOURCE_DIR.rglob("*.py")
        if any(name.split(".")[0] in PROVIDER_PACKAGES for name in imported_modules(path))
    )
    assert importers == ["llm/anthropic_client.py"]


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
