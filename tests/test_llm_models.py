"""Tests for the provider-neutral LLM request and response models."""

from typing import Any

import pytest
from pydantic import ValidationError

from agentic_sdlc.llm.models import (
    MAX_MESSAGE_CHARS,
    MAX_MESSAGES,
    MAX_OUTPUT_TOKENS,
    MAX_SYSTEM_CHARS,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    MessageRole,
    ReasoningEffort,
    StopReason,
    TokenUsage,
)

USER = MessageRole.USER
ASSISTANT = MessageRole.ASSISTANT


def message(role: MessageRole, content: str = "Acme Bookstore needs a wishlist") -> LLMMessage:
    return LLMMessage(role=role, content=content)


def request(**overrides: Any) -> LLMRequest:
    values: dict[str, Any] = {
        "model": "claude-haiku-5-5",
        "system": "You write user stories.",
        "messages": (message(USER),),
        "max_tokens": 8_000,
    }
    values.update(overrides)
    return LLMRequest(**values)


def usage(**overrides: Any) -> TokenUsage:
    values: dict[str, Any] = {"input_tokens": 12, "output_tokens": 30}
    values.update(overrides)
    return TokenUsage(**values)


def response(**overrides: Any) -> LLMResponse:
    values: dict[str, Any] = {
        "text": "As a reader, I want a wishlist...",
        "model": "claude-haiku-5-5",
        "stop_reason": StopReason.END_TURN,
        "usage": usage(),
    }
    values.update(overrides)
    return LLMResponse(**values)


class TestLLMRequest:
    def test_minimal_request_is_valid_and_has_no_effort_by_default(self) -> None:
        req = request()
        assert req.max_tokens == 8_000
        assert req.effort is None
        assert req.messages[0].role is USER

    def test_is_immutable(self) -> None:
        with pytest.raises(ValidationError, match="frozen"):
            request().max_tokens = 1  # type: ignore[misc]

    def test_rejects_unknown_fields(self) -> None:
        with pytest.raises(ValidationError, match="Extra inputs"):
            request(temperature=0.5)

    @pytest.mark.parametrize("max_tokens", [1, MAX_OUTPUT_TOKENS])
    def test_accepts_max_tokens_at_the_limits(self, max_tokens: int) -> None:
        assert request(max_tokens=max_tokens).max_tokens == max_tokens

    @pytest.mark.parametrize("max_tokens", [0, -1, MAX_OUTPUT_TOKENS + 1])
    def test_rejects_max_tokens_outside_the_limits(self, max_tokens: int) -> None:
        with pytest.raises(ValidationError, match="max_tokens"):
            request(max_tokens=max_tokens)

    @pytest.mark.parametrize("model", ["", "claude haiku", " claude-haiku-5-5", "x" * 101])
    def test_rejects_invalid_model_ids(self, model: str) -> None:
        with pytest.raises(ValidationError, match="model"):
            request(model=model)

    @pytest.mark.parametrize("system", ["", "   ", "\n\t"])
    def test_rejects_blank_system_prompts(self, system: str) -> None:
        with pytest.raises(ValidationError, match="system"):
            request(system=system)

    def test_rejects_a_system_prompt_over_the_limit(self) -> None:
        request(system="s" * MAX_SYSTEM_CHARS)
        with pytest.raises(ValidationError, match="system"):
            request(system="s" * (MAX_SYSTEM_CHARS + 1))

    def test_keeps_message_whitespace_as_written(self) -> None:
        assert request(messages=(message(USER, "  idea  "),)).messages[0].content == "  idea  "

    @pytest.mark.parametrize("content", ["", "  ", "\n"])
    def test_rejects_blank_messages(self, content: str) -> None:
        with pytest.raises(ValidationError, match="content"):
            message(USER, content)

    def test_rejects_a_message_over_the_limit(self) -> None:
        message(USER, "m" * MAX_MESSAGE_CHARS)
        with pytest.raises(ValidationError, match="content"):
            message(USER, "m" * (MAX_MESSAGE_CHARS + 1))

    def test_rejects_an_empty_conversation(self) -> None:
        with pytest.raises(ValidationError, match="messages"):
            request(messages=())

    def test_accepts_an_alternating_conversation_ending_with_the_user(self) -> None:
        turns = (message(USER), message(ASSISTANT), message(USER))
        assert len(request(messages=turns).messages) == 3

    def test_rejects_too_many_messages(self) -> None:
        roles = [USER if i % 2 == 0 else ASSISTANT for i in range(MAX_MESSAGES + 1)]
        with pytest.raises(ValidationError, match="messages"):
            request(messages=tuple(message(role) for role in roles))

    @pytest.mark.parametrize(
        ("roles", "error"),
        [
            ((ASSISTANT,), "first message must come from the user"),
            ((USER, USER), "must alternate"),
            ((USER, ASSISTANT), "last message must come from the user"),
        ],
    )
    def test_enforces_role_order(self, roles: tuple[MessageRole, ...], error: str) -> None:
        with pytest.raises(ValidationError, match=error):
            request(messages=tuple(message(role) for role in roles))

    def test_accepts_roles_and_effort_as_plain_strings(self) -> None:
        req = LLMRequest.model_validate(
            {
                "model": "claude-haiku-5-5",
                "system": "s",
                "messages": [{"role": "user", "content": "idea"}],
                "max_tokens": 100,
                "effort": "medium",
            }
        )
        assert req.messages[0].role is USER
        assert req.effort is ReasoningEffort.MEDIUM

    def test_rejects_unknown_effort_levels(self) -> None:
        with pytest.raises(ValidationError, match="effort"):
            request(effort="extreme")


class TestReasoningEffort:
    def test_levels_are_ordered_from_least_to_most(self) -> None:
        assert [level.value for level in ReasoningEffort] == [
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        ]


class TestTokenUsage:
    def test_total_counts_input_output_and_cache_tokens(self) -> None:
        counted = usage(cache_read_input_tokens=5, cache_creation_input_tokens=3)
        assert counted.total_tokens == 12 + 30 + 5 + 3

    def test_cache_counts_default_to_zero(self) -> None:
        assert usage().total_tokens == 42

    @pytest.mark.parametrize(
        "field",
        ["input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"],
    )
    def test_rejects_negative_counts(self, field: str) -> None:
        with pytest.raises(ValidationError, match=field):
            usage(**{field: -1})


class TestLLMResponse:
    @pytest.mark.parametrize("stop_reason", [StopReason.END_TURN, StopReason.STOP_SEQUENCE])
    def test_accepts_usable_stop_reasons(self, stop_reason: StopReason) -> None:
        assert response(stop_reason=stop_reason).stop_reason is stop_reason

    @pytest.mark.parametrize("stop_reason", [StopReason.MAX_TOKENS, StopReason.REFUSAL])
    def test_rejects_stop_reasons_that_must_be_errors(self, stop_reason: StopReason) -> None:
        with pytest.raises(ValidationError, match="must be raised as an error"):
            response(stop_reason=stop_reason)

    @pytest.mark.parametrize("text", ["", " ", "   ", "\n", "\t\n  "])
    def test_rejects_empty_or_whitespace_only_text(self, text: str) -> None:
        with pytest.raises(ValidationError, match="text"):
            response(text=text)

    @pytest.mark.parametrize("text", ["  As a reader...", "As a reader...\n", "\n  Story 1\n\n"])
    def test_keeps_valid_text_exactly_as_written(self, text: str) -> None:
        assert response(text=text).text == text

    def test_request_id_is_optional(self) -> None:
        assert response().request_id is None
        assert response(request_id="req_test_1").request_id == "req_test_1"

    def test_is_immutable(self) -> None:
        with pytest.raises(ValidationError, match="frozen"):
            response().text = "changed"  # type: ignore[misc]
