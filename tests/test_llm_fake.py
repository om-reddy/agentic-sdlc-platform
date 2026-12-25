"""Tests for FakeLLMClient, the deterministic offline LLM client."""

import pytest

from agentic_sdlc.llm.client import LLMClient
from agentic_sdlc.llm.errors import LLMError, LLMRateLimitError, LLMRefusalError
from agentic_sdlc.llm.fake import (
    FAKE_INPUT_TOKENS,
    FAKE_MODEL,
    FAKE_USAGE,
    FakeLLMClient,
    UnexpectedLLMCallError,
    fake_tool_use,
)
from agentic_sdlc.llm.models import (
    LLMMessage,
    LLMRequest,
    LLMResponse,
    MessageRole,
    OutputSchema,
    StopReason,
    TokenUsage,
    ToolCall,
    ToolChoice,
    ToolDefinition,
    ToolResult,
    ToolResults,
)


def ask(idea: str = "Acme Bookstore needs a wishlist feature") -> LLMRequest:
    return LLMRequest(
        model="claude-haiku-5-5",
        system="You write user stories.",
        messages=(LLMMessage(role=MessageRole.USER, content=idea),),
        max_tokens=100,
    )


def answer(text: str) -> LLMResponse:
    return LLMResponse(
        text=text,
        model="claude-haiku-5-5",
        stop_reason=StopReason.END_TURN,
        usage=TokenUsage(input_tokens=1, output_tokens=2),
        request_id="req_fake_1",
    )


class TestScriptedOutcomes:
    def test_satisfies_the_llm_client_protocol(self) -> None:
        # mypy checks this assignment structurally, like assigning a class to an interface.
        client: LLMClient = FakeLLMClient.replying("stories")
        assert client.complete(ask()).text == "stories"

    def test_returns_scripted_responses_in_order(self) -> None:
        fake = FakeLLMClient([answer("first"), answer("second")])
        assert [fake.complete(ask()).text, fake.complete(ask()).text] == ["first", "second"]

    def test_raises_scripted_errors_in_order(self) -> None:
        refusal = LLMRefusalError("Declined.", request_id="req_9")
        fake = FakeLLMClient([refusal, answer("after the refusal")])
        with pytest.raises(LLMRefusalError) as caught:
            fake.complete(ask())
        assert caught.value is refusal
        assert fake.complete(ask()).text == "after the refusal"

    def test_records_every_request_in_order(self) -> None:
        fake = FakeLLMClient.replying("a", "b")
        first, second = ask("idea one"), ask("idea two")
        fake.complete(first)
        fake.complete(second)
        assert fake.requests == (first, second)

    def test_records_requests_that_end_in_errors(self) -> None:
        fake = FakeLLMClient([LLMRateLimitError("Rate limited.")])
        with pytest.raises(LLMRateLimitError):
            fake.complete(ask())
        assert len(fake.requests) == 1

    def test_remaining_counts_down(self) -> None:
        fake = FakeLLMClient.replying("a", "b")
        assert fake.remaining == 2
        fake.complete(ask())
        assert fake.remaining == 1

    def test_requests_cannot_be_changed_from_outside(self) -> None:
        fake = FakeLLMClient.replying("a")
        fake.complete(ask())
        assert isinstance(fake.requests, tuple)


class TestStructuredOutput:
    SCHEMA = OutputSchema(json_schema='{"type": "object", "properties": {}}')

    def test_the_schema_is_recorded_with_the_request(self) -> None:
        client = FakeLLMClient.replying("{}")
        client.complete(ask().model_copy(update={"output_schema": self.SCHEMA}))
        assert client.requests[0].output_schema == self.SCHEMA

    def test_scripted_text_is_returned_even_if_it_breaks_the_schema(self) -> None:
        # Real answers can be invalid too, so callers must be testable with bad ones.
        client = FakeLLMClient.replying("not json")
        reply = client.complete(ask().model_copy(update={"output_schema": self.SCHEMA}))
        assert reply.text == "not json"


class TestUnscriptedRequests:
    def test_an_extra_request_fails_the_test(self) -> None:
        fake = FakeLLMClient.replying("only one")
        fake.complete(ask())
        with pytest.raises(UnexpectedLLMCallError, match="request 2"):
            fake.complete(ask())

    def test_an_empty_script_fails_on_the_first_request(self) -> None:
        with pytest.raises(UnexpectedLLMCallError, match="request 1"):
            FakeLLMClient().complete(ask())

    def test_the_failure_is_not_an_llm_error(self) -> None:
        # Code that handles LLMError must not be able to swallow an unplanned request.
        assert not issubclass(UnexpectedLLMCallError, LLMError)
        assert issubclass(UnexpectedLLMCallError, AssertionError)


class TestReplying:
    def test_builds_valid_responses_with_fixed_model_and_usage(self) -> None:
        reply = FakeLLMClient.replying("stories").complete(ask())
        assert reply.model == FAKE_MODEL
        assert reply.usage == FAKE_USAGE
        assert reply.stop_reason is StopReason.END_TURN

    def test_model_can_be_chosen(self) -> None:
        reply = FakeLLMClient.replying("x", model="claude-haiku-5-5").complete(ask())
        assert reply.model == "claude-haiku-5-5"

    def test_is_deterministic(self) -> None:
        first = FakeLLMClient.replying("same").complete(ask())
        second = FakeLLMClient.replying("same").complete(ask())
        assert first == second


READ_FILE = ToolDefinition(
    name="read_file", description="Read one file.", input_schema='{"type": "object"}'
)


class TestToolUse:
    def test_a_run_with_tools_an_invalid_answer_and_a_correction_can_be_scripted(self) -> None:
        call = ToolCall(call_id="call_1", name="read_file", arguments='{"path": "README.md"}')
        client = FakeLLMClient([fake_tool_use(call), *_answers("not json", "{}")])

        first = ask().model_copy(update={"tools": (READ_FILE,)})
        reply = client.complete(first)
        assert reply.stop_reason is StopReason.TOOL_USE
        assert reply.turn is not None
        assert reply.turn.tool_calls == (call,)

        results = ToolResults(results=(ToolResult(call_id="call_1", content="# Acme Bookstore"),))
        second = _extend(first, reply, results)
        invalid = client.complete(second)
        assert invalid.text == "not json"

        note = LLMMessage(role=MessageRole.USER, content="The answer was not valid JSON.")
        third = _extend(second, invalid, note, tool_choice=ToolChoice.NONE)
        assert client.complete(third).text == "{}"

        assert client.requests == (first, second, third)
        assert client.remaining == 0
        # Append-only: each request starts with the whole conversation before it, unchanged.
        assert third.messages[: len(second.messages)] == second.messages
        assert third.messages[1] is reply.turn

    def test_replying_sets_a_turn_that_can_continue_the_conversation(self) -> None:
        reply = FakeLLMClient.replying("stories").complete(ask())
        assert reply.turn is not None
        assert (reply.turn.text, reply.turn.tool_calls) == ("stories", ())


def _answers(*texts: str) -> list[LLMResponse]:
    client = FakeLLMClient.replying(*texts)
    return [client.complete(ask()) for _ in texts]


def _extend(
    request: LLMRequest, reply: LLMResponse, item: ToolResults | LLMMessage, **changes: object
) -> LLMRequest:
    """The next request, built and validated from the last one and its reply."""
    assert reply.turn is not None
    values = {name: getattr(request, name) for name in LLMRequest.model_fields}
    values |= {"messages": (*request.messages, reply.turn, item), **changes}
    return LLMRequest.model_validate(values)


class TestTokenCounts:
    def test_a_fixed_count_is_returned_when_none_is_scripted(self) -> None:
        client = FakeLLMClient()
        assert [client.count_input_tokens(ask()) for _ in range(3)] == [FAKE_INPUT_TOKENS] * 3

    def test_scripted_counts_and_errors_are_used_in_order(self) -> None:
        client = FakeLLMClient(token_counts=[5, LLMRateLimitError("Rate limited."), 7])
        assert client.count_input_tokens(ask()) == 5
        with pytest.raises(LLMRateLimitError):
            client.count_input_tokens(ask())
        assert client.count_input_tokens(ask()) == 7

    @pytest.mark.parametrize("counts", [[], [5]])
    def test_an_unscripted_count_fails_the_test(self, counts: list[int]) -> None:
        client = FakeLLMClient(token_counts=counts)
        for _ in counts:
            client.count_input_tokens(ask())
        with pytest.raises(UnexpectedLLMCallError, match="token-count request"):
            client.count_input_tokens(ask())

    def test_counts_are_recorded_separately_from_completions(self) -> None:
        client = FakeLLMClient.replying("stories")
        client.count_input_tokens(ask("counted"))
        assert (client.requests, client.remaining) == ((), 1)
        client.complete(ask("sent"))
        assert client.count_requests == (ask("counted"),)
        assert client.requests == (ask("sent"),)
