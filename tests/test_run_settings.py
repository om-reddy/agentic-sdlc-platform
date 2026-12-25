"""Tests for the run settings that come from environment variables."""

from pathlib import Path

import pytest

from agentic_sdlc.agents import RunLimits
from agentic_sdlc.run_settings import (
    LIMIT_VARIABLES,
    WORKSPACE_VARIABLES,
    RunSettings,
    RunSettingsError,
)
from agentic_sdlc.workspace import WorkspaceSettings

ROOT = Path(__file__).resolve().parents[1]
VARIABLES = {**LIMIT_VARIABLES, **WORKSPACE_VARIABLES}
REQUESTS = "AGENTIC_SDLC_RUN_MAX_MODEL_REQUESTS"
ESTIMATED = "AGENTIC_SDLC_RUN_MAX_ESTIMATED_TOKENS"
MINIMUM = "AGENTIC_SDLC_RUN_MIN_OUTPUT_TOKENS"


def load(**environ: str) -> RunSettings:
    return RunSettings.from_env(environ, request_timeout_seconds=60)


def test_defaults_are_those_of_the_limits_and_the_workspace() -> None:
    settings = load()
    assert settings.limits == RunLimits(request_timeout_seconds=60)
    assert settings.workspace == WorkspaceSettings()
    assert settings.workspace.retention_days == 30


def test_every_variable_sets_its_own_field() -> None:
    values = dict(zip(VARIABLES, ("4", "6", "7000", "30000", "1500", "90", "2"), strict=True))
    settings = load(**values)
    actual = settings.limits.model_dump() | settings.workspace.model_dump()
    assert {name: float(value) for name, value in values.items()} == {
        name: actual[field] for name, field in VARIABLES.items()
    }


def test_the_request_timeout_comes_from_the_llm_settings() -> None:
    limits = RunSettings.from_env({}, request_timeout_seconds=12.5).limits
    assert limits.request_timeout_seconds == 12.5


def test_empty_and_unknown_variables_are_ignored() -> None:
    assert load(**dict.fromkeys(VARIABLES, ""), AGENTIC_SDLC_RUN_OTHER="x") == load()


@pytest.mark.parametrize("name", VARIABLES)
@pytest.mark.parametrize("value", ["0", "-1", "PLANTED", "nan", "inf", " "])
def test_an_invalid_value_is_refused_by_name_only(name: str, value: str) -> None:
    with pytest.raises(RunSettingsError) as caught:
        load(**{name: value})
    assert name in str(caught.value)
    assert "PLANTED" not in str(caught.value) + repr(caught.value)
    assert caught.value.__cause__ is None and caught.value.__context__ is None


@pytest.mark.parametrize(
    ("name", "value"),
    [
        (REQUESTS, "2"),  # no request could use tools
        (REQUESTS, "51"),
        ("AGENTIC_SDLC_RUN_MAX_TOOL_CALLS", "201"),
        ("AGENTIC_SDLC_RUN_MAX_TOOL_RESULT_BYTES", "1048577"),
    ],
)
def test_values_outside_the_range_are_refused(name: str, value: str) -> None:
    with pytest.raises(RunSettingsError, match=name):
        load(**{name: value})


def test_several_problems_are_reported_together() -> None:
    with pytest.raises(RunSettingsError) as caught:
        load(**{REQUESTS: "x", MINIMUM: "y"})
    assert REQUESTS in str(caught.value) and MINIMUM in str(caught.value)


def test_a_budget_that_allows_no_request_is_refused() -> None:
    with pytest.raises(RunSettingsError) as caught:
        load(**{ESTIMATED: "1999"})
    assert ESTIMATED in str(caught.value) and MINIMUM in str(caught.value)
    assert "1999" not in str(caught.value)
    assert load(**{ESTIMATED: "2000"}).limits.max_estimated_tokens == 2_000


@pytest.mark.parametrize("name", VARIABLES)
def test_every_variable_is_documented(name: str) -> None:
    for file in (".env.example", "README.md"):
        assert name in (ROOT / file).read_text(encoding="utf-8"), file
