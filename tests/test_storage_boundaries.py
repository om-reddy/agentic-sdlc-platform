"""Boundary tests: who may use the run store and create databases (ADR-0011, sections 1 and 11)."""

import subprocess
import sys
from pathlib import Path

import pytest

import agentic_sdlc.storage
from test_tools_boundaries import imported_modules, package_of, used_names

STORAGE_DIR = Path(agentic_sdlc.storage.__file__).parent
SOURCE_DIR = STORAGE_DIR.parent
SOURCES = sorted(SOURCE_DIR.rglob("*.py"))
RUN_STORE = "agentic_sdlc.storage.run_store"
NEVER = ("web", "services", "demo", "agents", "llm", "tools", "workspace", "domain")
"""Packages that must never change live runs, whatever later steps add."""


def files_that_use(*names: str) -> set[str]:
    return {
        path.relative_to(SOURCE_DIR).as_posix()
        for path in SOURCES
        if used_names(path.read_text(encoding="utf-8")) & set(names)
    }


def uses_run_store(path: Path) -> bool:
    # "from agentic_sdlc.storage import run_store" imports it too, but names only the package.
    source = path.read_text(encoding="utf-8")
    return RUN_STORE in imported_modules(path) or "run_store" in used_names(source)


def test_the_check_recognizes_every_kind_of_import(tmp_path: Path) -> None:
    for number, line in enumerate(
        (
            "from agentic_sdlc.storage.run_store import RunStore",
            "from agentic_sdlc.storage import run_store as r",
            "import agentic_sdlc.storage.run_store as r",
        )
    ):
        file = tmp_path / f"m{number}.py"
        file.write_text(line, encoding="utf-8")
        assert uses_run_store(file)


def test_only_the_orchestration_uses_the_run_store() -> None:
    # Step 4.7 adds the command line, which creates the store.
    users = {package_of(path) for path in SOURCES if uses_run_store(path)}
    assert users == {"orchestration"}
    assert users.isdisjoint(NEVER)


def test_loading_the_website_and_the_seeder_does_not_load_the_run_store() -> None:
    # Also finds an indirect import through another module.
    code = (
        "import sys, agentic_sdlc.web.app, agentic_sdlc.demo.seed, agentic_sdlc.cli\n"
        f"print({RUN_STORE!r} in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"


def test_storage_depends_only_on_the_domain() -> None:
    own = {"agentic_sdlc.storage", "agentic_sdlc.domain"}
    for path in STORAGE_DIR.glob("*.py"):
        internal = {n for n in imported_modules(path) if n.startswith("agentic_sdlc")}
        assert {".".join(name.split(".")[:2]) for name in internal} <= own, path.name


def test_the_run_store_starts_no_process_and_uses_no_network() -> None:
    allowed = {
        "collections.abc",
        "contextlib",
        "datetime",
        "logging",
        "pathlib",
        "pydantic",
        "sqlite3",
        "typing",
    }
    external = {
        name
        for name in imported_modules(STORAGE_DIR / "run_store.py")
        if not name.startswith("agentic_sdlc")
    }
    assert external <= allowed


def test_no_application_code_creates_a_live_database() -> None:
    # Step 4.7 may add one place, but only together with the private folder for live data.
    assert files_that_use("open_database", "initialize_schema") == {
        "demo/seed.py",
        "storage/schema.py",
    }
    seeder = (SOURCE_DIR / "demo/seed.py").read_text(encoding="utf-8")
    assert "LIVE" not in used_names(seeder)


@pytest.mark.parametrize("name", ["open_database", "initialize_schema"])
def test_the_run_store_itself_can_not_create_one(name: str) -> None:
    assert name not in used_names((STORAGE_DIR / "run_store.py").read_text(encoding="utf-8"))
