"""Smoke tests: the package is installed correctly and runs on a supported Python."""

import sys
import tomllib
from pathlib import Path

import agentic_sdlc

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_runtime_meets_minimum_python_version() -> None:
    """The project requires Python 3.12 or later (pyproject.toml: requires-python)."""
    assert sys.version_info >= (3, 12)


def test_package_is_importable_and_documented() -> None:
    """The package imports from the src layout and describes itself."""
    assert agentic_sdlc.__doc__ is not None
    assert "Agentic SDLC Platform" in agentic_sdlc.__doc__


def test_version_matches_project_metadata() -> None:
    """__version__ must always equal the version declared in pyproject.toml."""
    with (PROJECT_ROOT / "pyproject.toml").open("rb") as f:
        declared_version = tomllib.load(f)["project"]["version"]

    assert agentic_sdlc.__version__ == declared_version
