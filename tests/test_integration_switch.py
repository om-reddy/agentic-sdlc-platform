"""Tests for the opt-in switch that keeps integration tests from running by accident (ADR-0008).

Each test runs pytest in a fresh process on small probe tests, using this project's real
configuration and ``conftest.py``. The probes only assert local facts: they make no network
request and need no credentials, even when the switch is on.
"""

import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
PYPROJECT = TESTS_DIR.parent / "pyproject.toml"
VARIABLE = "AGENTIC_SDLC_RUN_INTEGRATION"

PROBE_TESTS = """
import os
import pytest

def test_ordinary():
    # Ordinary tests keep the credential protection whether the switch is on or off.
    assert "ANTHROPIC_API_KEY" not in os.environ

@pytest.mark.integration
def test_marked_function():
    pass

@pytest.mark.integration
class TestMarkedClass:
    def test_method(self):
        pass

@pytest.fixture
def forbidden_setup():
    raise RuntimeError("fixture ran")

@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("AGENTIC_SDLC_RUN_INTEGRATION") == "1", reason="probe")
def test_marked_with_fixture(forbidden_setup):
    pass
"""

PROBE_MARKED_MODULE = """
import pytest

pytestmark = pytest.mark.integration

def test_in_marked_module():
    pass
"""

ORDINARY = {"test_ordinary"}
MARKED = {"test_marked_function", "test_method", "test_in_marked_module"}
# Marked too, but its fixture raises: it proves that skipped tests never run their fixtures.
# The probe skips itself when the switch is on, so it is "skipped" in every run.
MARKED_WITH_FIXTURE = {"test_marked_with_fixture"}


def run_probes(tmp_path: Path, value: str | None) -> tuple[set[str], dict[str, str]]:
    """Run the probe tests in a new pytest process, with the switch set to ``value``.

    Returns the names of the tests that passed, and the skipped tests with their reasons.
    """
    (tmp_path / "test_probe.py").write_text(PROBE_TESTS, encoding="utf-8")
    (tmp_path / "test_probe_module.py").write_text(PROBE_MARKED_MODULE, encoding="utf-8")
    report = tmp_path / "report.xml"
    # A minimal environment: nothing from the developer's shell can affect the result.
    environment = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "PYTHONPATH": str(TESTS_DIR),
        "PYTHONDONTWRITEBYTECODE": "1",
        "ANTHROPIC_API_KEY": "placeholder-not-a-real-key",
    }
    if value is not None:
        environment[VARIABLE] = value
    # "-p conftest" loads tests/conftest.py, which pytest wouldn't find from the temp folder.
    command = [sys.executable, "-m", "pytest", "-c", str(PYPROJECT), "-p", "conftest"]
    command += ["-p", "no:cacheprovider", f"--junitxml={report}", str(tmp_path)]
    completed = subprocess.run(
        command,
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr

    passed: set[str] = set()
    skipped: dict[str, str] = {}
    for case in ET.parse(report).getroot().iter("testcase"):
        name = case.attrib["name"]
        skip = case.find("skipped")
        if skip is None:
            passed.add(name)
        else:
            skipped[name] = skip.attrib["message"]
    return passed, skipped


@pytest.mark.parametrize(
    "value",
    [None, "0", "", "true", "TRUE", "yes", "on", "2", "11", "01", "1.0", " 1", "1 "],
    ids=repr,
)
def test_integration_tests_are_skipped_unless_the_variable_is_exactly_1(
    tmp_path: Path, value: str | None
) -> None:
    passed, skipped = run_probes(tmp_path, value)
    assert passed == ORDINARY
    assert set(skipped) == MARKED | MARKED_WITH_FIXTURE
    # The reason tells the reader how to opt in.
    assert all(f"{VARIABLE}=1" in reason for reason in skipped.values())


def test_integration_tests_run_when_the_variable_is_1(tmp_path: Path) -> None:
    passed, skipped = run_probes(tmp_path, "1")
    assert passed == ORDINARY | MARKED
    assert skipped == {name: "probe" for name in MARKED_WITH_FIXTURE}
