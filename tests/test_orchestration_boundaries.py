"""Boundary tests: only the steps know agents, and only the engine knows storage (ADR-0011)."""

import subprocess
import sys
from pathlib import Path

import pytest

import agentic_sdlc.orchestration
from test_tools_boundaries import imported_modules, package_of, used_names

PACKAGE = "agentic_sdlc.orchestration"
FOLDER = Path(agentic_sdlc.orchestration.__file__).parent
MODULES = sorted(FOLDER.glob("*.py"))
STEP_MODULES = sorted((FOLDER / "steps").rglob("*.py"))
SOURCE_DIR = FOLDER.parent


@pytest.mark.parametrize("path", MODULES, ids=lambda path: path.name)
def test_modules_import_only_storage_and_domain(path: Path) -> None:
    allowed = {"agentic_sdlc.domain", "agentic_sdlc.storage", PACKAGE}
    if path.name not in ("engine.py", "__init__.py"):
        allowed.discard("agentic_sdlc.storage")  # only the engine saves anything
    internal = {name for name in imported_modules(path) if name.startswith("agentic_sdlc")}
    assert {".".join(name.split(".")[:2]) for name in internal} <= allowed


@pytest.mark.parametrize("path", STEP_MODULES, ids=lambda path: path.name)
def test_steps_know_neither_the_engine_nor_storage_nor_a_provider(path: Path) -> None:
    allowed = {f"agentic_sdlc.{name}" for name in ("agents", "domain", "llm", "tools", "workspace")}
    internal = {name for name in imported_modules(path) if name.startswith("agentic_sdlc")}
    own = {name for name in internal if name.startswith(PACKAGE)}
    assert own <= {f"{PACKAGE}.step"}
    assert {".".join(name.split(".")[:2]) for name in internal - own} <= allowed
    assert "agentic_sdlc.llm.anthropic_client" not in internal


@pytest.mark.parametrize("path", [*MODULES, *STEP_MODULES], ids=lambda path: path.name)
def test_modules_start_nothing_and_use_no_network_or_sql(path: Path) -> None:
    forbidden = {"subprocess", "socket", "sqlite3", "urllib", "http", "anthropic", "asyncio"}
    assert {name.split(".")[0] for name in imported_modules(path)}.isdisjoint(forbidden)
    names = used_names(path.read_text(encoding="utf-8"))
    assert names.isdisjoint({"eval", "exec", "__import__", "system", "unlink", "rmtree", "remove"})


def test_the_engine_does_not_know_the_steps() -> None:
    assert STEP_MODULES
    for path in MODULES:
        assert not any(name.startswith(f"{PACKAGE}.steps") for name in imported_modules(path))


def test_nothing_uses_the_orchestration_yet() -> None:
    # Step 4.7 adds the command line. The website must never be here.
    users = {
        package_of(path)
        for path in SOURCE_DIR.rglob("*.py")
        if FOLDER not in path.parents
        and any(name.startswith(PACKAGE) for name in imported_modules(path))
    }
    assert users == set()


def test_loading_it_does_not_load_agents_or_a_provider() -> None:
    names = ", ".join(f"{PACKAGE}.{path.stem}" for path in MODULES if path.stem != "__init__")
    code = f"import sys, {names}\nprint(sorted(n for n in sys.modules if n.startswith('agentic_')))"
    command = [sys.executable, "-c", code]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    for package in ("agents", "llm", "tools", "workspace", "web", "cli"):
        assert f"agentic_sdlc.{package}" not in result.stdout
