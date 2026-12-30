"""Tests for ``ModelOptions`` and for the public names of the agents package."""

from typing import Any

import pytest
from pydantic import ValidationError

import agentic_sdlc.agents as agents
from agentic_sdlc.agents import ModelOptions
from agentic_sdlc.llm.models import (
    MAX_OUTPUT_TOKENS,
    LLMMessage,
    LLMRequest,
    MessageRole,
    ReasoningEffort,
)


def options(**overrides: Any) -> ModelOptions:
    values: dict[str, Any] = {"model": "claude-haiku-5-5", "max_tokens": 8_000}
    values.update(overrides)
    return ModelOptions(**values)


class TestModelOptions:
    def test_minimal_options_are_valid_and_have_no_effort_by_default(self) -> None:
        opts = options()
        assert (opts.model, opts.max_tokens, opts.effort) == ("claude-haiku-5-5", 8_000, None)

    def test_effort_text_becomes_the_existing_reasoning_effort_enum(self) -> None:
        assert options(effort="high").effort is ReasoningEffort.HIGH

    @pytest.mark.parametrize("max_tokens", [1, MAX_OUTPUT_TOKENS])
    def test_accepts_max_tokens_at_the_limits(self, max_tokens: int) -> None:
        assert options(max_tokens=max_tokens).max_tokens == max_tokens

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("max_tokens", 0),
            ("max_tokens", MAX_OUTPUT_TOKENS + 1),
            ("model", ""),
            ("model", "claude haiku"),
            ("model", "x" * 101),
            ("effort", "extreme"),
        ],
    )
    def test_rejects_invalid_values(self, field: str, value: Any) -> None:
        with pytest.raises(ValidationError, match=field):
            options(**{field: value})

    @pytest.mark.parametrize("missing", ["model", "max_tokens"])
    def test_model_and_max_tokens_are_required(self, missing: str) -> None:
        values: dict[str, Any] = {"model": "claude-haiku-5-5", "max_tokens": 8_000}
        del values[missing]
        with pytest.raises(ValidationError, match=missing):
            ModelOptions(**values)

    def test_valid_options_always_build_a_valid_llm_request(self) -> None:
        # The limits match LLMRequest, so options never make an agent's request invalid.
        opts = options(max_tokens=MAX_OUTPUT_TOKENS, effort=ReasoningEffort.MAX)
        request = LLMRequest(
            model=opts.model,
            system="You write user stories.",
            messages=(LLMMessage(role=MessageRole.USER, content="<idea>wishlist</idea>"),),
            max_tokens=opts.max_tokens,
            effort=opts.effort,
        )
        assert (request.model, request.max_tokens, request.effort) == (
            opts.model,
            opts.max_tokens,
            opts.effort,
        )

    def test_are_immutable(self) -> None:
        with pytest.raises(ValidationError, match="frozen"):
            options().model = "another-model"  # type: ignore[misc]

    def test_reject_unknown_fields(self) -> None:
        with pytest.raises(ValidationError, match="Extra inputs"):
            options(temperature=0.5)


def test_the_package_exports_exactly_these_names() -> None:
    assert set(agents.__all__) == {
        "AgentInputError",
        "AgentLimitError",
        "AgentOutputError",
        "BoundedAgent",
        "BoundedResult",
        "InvalidIdeaError",
        "LedgerError",
        "LedgerState",
        "ModelOptions",
        "ModelRequestEvent",
        "RequestPurpose",
        "Requirements",
        "RequirementsAgent",
        "RunEvent",
        "RunLimit",
        "RunLimits",
        "RunObserver",
        "RunSummary",
        "TokenLedger",
        "ToolCallEvent",
        "ToolCallStatus",
    }
