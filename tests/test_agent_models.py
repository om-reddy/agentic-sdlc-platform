"""Tests for the agent data models: ModelOptions and AgentResult."""

from typing import Any

import pytest
from pydantic import ValidationError

from agentic_sdlc.agents import AgentResult, ModelOptions
from agentic_sdlc.agents.models import MAX_PROMPT_VERSION_CHARS
from agentic_sdlc.domain.models import AgentRole
from agentic_sdlc.llm.models import (
    MAX_OUTPUT_TOKENS,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    MessageRole,
    ReasoningEffort,
    StopReason,
    TokenUsage,
)

USAGE = TokenUsage(input_tokens=5, output_tokens=7)


def options(**overrides: Any) -> ModelOptions:
    values: dict[str, Any] = {"model": "claude-haiku-5-5", "max_tokens": 8_000}
    values.update(overrides)
    return ModelOptions(**values)


def result(**overrides: Any) -> AgentResult:
    values: dict[str, Any] = {
        "role": AgentRole.REQUIREMENTS,
        "prompt_version": "requirements-v1",
        "text": "As a reader, I want a wishlist...",
        "model": "claude-haiku-5-5",
        "stop_reason": StopReason.END_TURN,
        "usage": USAGE,
    }
    values.update(overrides)
    return AgentResult(**values)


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


class TestAgentResult:
    def test_minimal_result_is_valid_and_has_no_request_id_by_default(self) -> None:
        res = result()
        assert res.role is AgentRole.REQUIREMENTS
        assert res.prompt_version == "requirements-v1"
        assert res.request_id is None

    def test_can_be_built_from_a_usable_llm_response(self) -> None:
        response = LLMResponse(
            text="As a reader, I want a wishlist...",
            model="claude-haiku-5-5",
            stop_reason=StopReason.END_TURN,
            usage=USAGE,
            request_id="req_1",
        )
        res = result(
            text=response.text,
            model=response.model,
            stop_reason=response.stop_reason,
            usage=response.usage,
            request_id=response.request_id,
        )
        assert (res.text, res.model, res.request_id) == (response.text, "claude-haiku-5-5", "req_1")
        assert res.usage == USAGE
        assert res.usage.total_tokens == 12

    @pytest.mark.parametrize("reason", [StopReason.END_TURN, StopReason.STOP_SEQUENCE])
    def test_accepts_the_usable_stop_reasons(self, reason: StopReason) -> None:
        assert result(stop_reason=reason).stop_reason is reason

    def test_stop_reason_text_becomes_the_enum(self) -> None:
        assert result(stop_reason="stop_sequence").stop_reason is StopReason.STOP_SEQUENCE

    @pytest.mark.parametrize("reason", [StopReason.REFUSAL, StopReason.MAX_TOKENS])
    def test_rejects_stop_reasons_that_must_be_raised_as_errors(self, reason: StopReason) -> None:
        with pytest.raises(ValidationError, match="must be raised as an error"):
            result(stop_reason=reason)

    def test_stop_reason_is_required(self) -> None:
        values = result().model_dump()
        del values["stop_reason"]
        with pytest.raises(ValidationError, match="stop_reason"):
            AgentResult(**values)

    def test_role_text_becomes_the_existing_agent_role_enum(self) -> None:
        assert result(role="requirements_agent").role is AgentRole.REQUIREMENTS

    def test_keeps_text_whitespace_as_written(self) -> None:
        assert result(text="  stories\n").text == "  stories\n"

    def test_accepts_a_prompt_version_at_the_length_limit(self) -> None:
        version = "v" * MAX_PROMPT_VERSION_CHARS
        assert result(prompt_version=version).prompt_version == version

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("role", "poet"),
            ("prompt_version", ""),
            ("prompt_version", "requirements v1"),
            ("prompt_version", "v" * (MAX_PROMPT_VERSION_CHARS + 1)),
            ("text", ""),
            ("text", "  \n"),
            ("model", "claude haiku"),
            ("usage", {"input_tokens": -1, "output_tokens": 0}),
        ],
    )
    def test_rejects_invalid_values(self, field: str, value: Any) -> None:
        with pytest.raises(ValidationError, match=field):
            result(**{field: value})


class TestBothModels:
    @pytest.mark.parametrize("build", [options, result], ids=["ModelOptions", "AgentResult"])
    def test_are_immutable(self, build: Any) -> None:
        with pytest.raises(ValidationError, match="frozen"):
            build().model = "another-model"

    @pytest.mark.parametrize("build", [options, result], ids=["ModelOptions", "AgentResult"])
    def test_reject_unknown_fields(self, build: Any) -> None:
        with pytest.raises(ValidationError, match="Extra inputs"):
            build(temperature=0.5)

    def test_are_exported_from_the_package(self) -> None:
        import agentic_sdlc.agents as agents

        assert set(agents.__all__) == {
            "AgentInputError",
            "AgentLimitError",
            "AgentOutputError",
            "AgentResult",
            "BoundedAgent",
            "BoundedResult",
            "InvalidIdeaError",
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
            "SDLCBaseAgent",
            "ToolCallEvent",
            "ToolCallStatus",
        }
