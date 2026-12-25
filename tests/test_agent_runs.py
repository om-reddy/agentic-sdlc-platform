"""Tests for the limits, events and result of a bounded run, and for its two errors."""

from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from agentic_sdlc.agents import (
    AgentLimitError,
    AgentOutputError,
    BoundedResult,
    RunLimit,
    RunLimits,
    RunSummary,
    ToolCallEvent,
)
from agentic_sdlc.agents.runs import MAX_BLOCKED_PATHS, RESERVED_REQUESTS
from agentic_sdlc.domain.models import AgentRole
from agentic_sdlc.llm.errors import LLMError
from agentic_sdlc.llm.models import TokenUsage
from agentic_sdlc.llm.settings import DEFAULT_TIMEOUT_SECONDS


class Answer(BaseModel):
    text: str


def summary(**overrides: Any) -> RunSummary:
    values: dict[str, Any] = {
        "model_requests": 1,
        "tool_calls_executed": 0,
        "tool_calls_not_executed": 0,
        "blocked_paths": 0,
        "corrections": 0,
        "usage": TokenUsage(input_tokens=1, output_tokens=1),
        "budget_overrun_tokens": 0,
        "unconfirmed_tokens": 0,
        "duration_ms": 0,
        "observer_failures": 0,
    }
    return RunSummary(**{**values, **overrides})


def test_the_defaults_are_those_of_adr_0009() -> None:
    assert RunLimits().model_dump() == {
        "max_model_requests": 10,
        "max_tool_calls": 20,
        "max_tool_result_bytes": 64 * 1024,
        "max_estimated_tokens": 100_000,
        "min_output_tokens": 2_000,
        "max_seconds": 300,
        "request_timeout_seconds": DEFAULT_TIMEOUT_SECONDS,
    }
    assert (MAX_BLOCKED_PATHS, RESERVED_REQUESTS) == (3, 2)


@pytest.mark.parametrize(
    "values",
    [
        {"max_model_requests": 2},
        {"max_tool_calls": 0},
        {"max_tool_result_bytes": 0},
        {"max_estimated_tokens": 0},
        {"min_output_tokens": 0},
        {"max_seconds": 0},
        {"max_seconds": float("inf")},
        {"max_seconds": float("nan")},
        {"request_timeout_seconds": 0},
        {"max_corrections": 2},  # fixed: there is no such setting
        {"max_blocked_paths": 9},
    ],
    ids=str,
)
def test_unusable_or_unknown_limits_are_rejected(values: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        RunLimits(**values)


def test_three_requests_are_the_minimum() -> None:
    assert RunLimits(max_model_requests=3).max_model_requests == 3


def test_limits_and_events_are_immutable() -> None:
    with pytest.raises(ValidationError, match="frozen"):
        RunLimits().max_tool_calls = 99  # type: ignore[misc]
    with pytest.raises(ValidationError, match="frozen"):
        summary().corrections = 5  # type: ignore[misc]


def test_events_accept_no_extra_field() -> None:
    with pytest.raises(ValidationError, match="path"):
        ToolCallEvent(
            sequence=1,
            tool="read_file",
            status="success",
            reason=None,
            result_bytes=1,
            duration_ms=1,
            path="docs/a.md",  # type: ignore[call-arg]
        )


def test_a_result_hides_its_output_in_repr_but_serializes_all_of_it() -> None:
    result = BoundedResult[Answer](
        role=AgentRole.REQUIREMENTS,
        prompt_version="v1",
        model="claude-haiku-5-5",
        output=Answer(text="PLANTED"),
        summary=summary(),
    )
    assert "PLANTED" not in repr(result)
    assert result.model_dump()["output"] == {"text": "PLANTED"}


def test_errors_have_fixed_messages_and_are_not_llm_errors() -> None:
    assert len({str(AgentLimitError(limit)) for limit in RunLimit}) == 1
    assert AgentLimitError(RunLimit.TIME).limit is RunLimit.TIME
    for error in (AgentLimitError(RunLimit.TIME), AgentOutputError()):
        assert not isinstance(error, (LLMError, ValueError))
