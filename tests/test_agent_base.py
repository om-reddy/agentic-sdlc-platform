"""Tests for SDLCBaseAgent and AgentInputError, using a small test agent and FakeLLMClient."""

from typing import Any

import pytest
from pydantic import ValidationError

from agentic_sdlc.agents import AgentInputError, AgentResult, ModelOptions, SDLCBaseAgent
from agentic_sdlc.agents.models import MAX_PROMPT_VERSION_CHARS
from agentic_sdlc.domain.models import AgentRole
from agentic_sdlc.llm.errors import (
    LLMAuthenticationError,
    LLMError,
    LLMOutputTruncatedError,
    LLMRateLimitError,
    LLMRefusalError,
)
from agentic_sdlc.llm.fake import FAKE_MODEL, FAKE_USAGE, FakeLLMClient
from agentic_sdlc.llm.models import (
    MAX_SYSTEM_CHARS,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    MessageRole,
    ReasoningEffort,
    StopReason,
    TokenUsage,
)

OPTIONS = ModelOptions(model="claude-haiku-5-5", max_tokens=2_000, effort=ReasoningEffort.LOW)
TASK = "Acme Bookstore needs a wishlist"


class EchoAgent(SDLCBaseAgent):
    """A minimal agent for tests: wraps the task in <task> tags."""

    @property
    def role(self) -> AgentRole:
        return AgentRole.REQUIREMENTS

    @property
    def system_prompt(self) -> str:
        return "You repeat the task."

    @property
    def prompt_version(self) -> str:
        return "echo-v1"

    def build_user_message(self, task: str) -> str:
        if not task.strip():
            raise AgentInputError()
        return f"<task>{task}</task>"


def make_agent(fake: FakeLLMClient, options: ModelOptions = OPTIONS) -> EchoAgent:
    return EchoAgent(fake, options)


def llm_response(**overrides: Any) -> LLMResponse:
    values: dict[str, Any] = {
        "text": "As a reader, I want a wishlist...",
        "model": "claude-haiku-5-5",
        "stop_reason": StopReason.END_TURN,
        "usage": TokenUsage(input_tokens=40, output_tokens=60, cache_read_input_tokens=5),
        "request_id": "req_123",
    }
    values.update(overrides)
    return LLMResponse(**values)


class TestRequest:
    def test_sends_one_request_built_from_the_options_and_the_agent(self) -> None:
        fake = FakeLLMClient.replying("stories")
        make_agent(fake).run(TASK)
        assert fake.requests == (
            LLMRequest(
                model="claude-haiku-5-5",
                system="You repeat the task.",
                messages=(LLMMessage(role=MessageRole.USER, content=f"<task>{TASK}</task>"),),
                max_tokens=2_000,
                effort=ReasoningEffort.LOW,
            ),
        )

    def test_sends_no_effort_when_the_options_have_none(self) -> None:
        fake = FakeLLMClient.replying("stories")
        make_agent(fake, ModelOptions(model="claude-haiku-5-5", max_tokens=100)).run(TASK)
        assert fake.requests[0].effort is None

    def test_builds_the_message_before_calling_the_model(self) -> None:
        events: list[str] = []

        class RecordingAgent(EchoAgent):
            def build_user_message(self, task: str) -> str:
                events.append("build_user_message")
                return super().build_user_message(task)

        class RecordingClient:
            def complete(self, request: LLMRequest) -> LLMResponse:
                events.append("complete")
                return llm_response()

            def count_input_tokens(self, request: LLMRequest) -> int:
                raise AssertionError("a single-request agent does not count tokens")

        RecordingAgent(RecordingClient(), OPTIONS).run(TASK)
        assert events == ["build_user_message", "complete"]


class TestResult:
    def test_maps_the_response_and_the_agent_definition(self) -> None:
        response = llm_response()
        result = make_agent(FakeLLMClient([response])).run(TASK)
        assert result == AgentResult(
            role=AgentRole.REQUIREMENTS,
            prompt_version="echo-v1",
            text=response.text,
            model="claude-haiku-5-5",
            stop_reason=StopReason.END_TURN,
            usage=response.usage,
            request_id="req_123",
        )

    def test_copies_the_stop_reason_from_the_response(self) -> None:
        fake = FakeLLMClient([llm_response(stop_reason=StopReason.STOP_SEQUENCE)])
        assert make_agent(fake).run(TASK).stop_reason is StopReason.STOP_SEQUENCE

    def test_reports_the_model_that_answered_not_the_one_requested(self) -> None:
        fake = FakeLLMClient([llm_response(model="claude-haiku-5-5-20261201")])
        assert make_agent(fake).run(TASK).model == "claude-haiku-5-5-20261201"

    def test_keeps_a_missing_request_id_as_none(self) -> None:
        result = make_agent(FakeLLMClient.replying("stories")).run(TASK)
        assert (result.request_id, result.model, result.usage) == (None, FAKE_MODEL, FAKE_USAGE)


class TestOneCall:
    def test_a_run_makes_exactly_one_request(self) -> None:
        fake = FakeLLMClient.replying("stories")
        make_agent(fake).run(TASK)
        assert len(fake.requests) == 1
        assert fake.remaining == 0

    def test_each_run_makes_its_own_single_request(self) -> None:
        fake = FakeLLMClient.replying("first", "second")
        agent = make_agent(fake)
        assert [agent.run(TASK).text, agent.run(TASK).text] == ["first", "second"]
        assert len(fake.requests) == 2

    @pytest.mark.parametrize("task", ["", "   ", "\n"])
    def test_invalid_input_sends_no_request(self, task: str) -> None:
        fake = FakeLLMClient.replying("never used")
        with pytest.raises(AgentInputError):
            make_agent(fake).run(task)
        assert fake.requests == ()

    def test_an_invalid_user_message_from_a_subclass_sends_no_request(self) -> None:
        class BlankMessageAgent(EchoAgent):
            def build_user_message(self, task: str) -> str:
                return "   "

        fake = FakeLLMClient.replying("never used")
        with pytest.raises(ValidationError, match="content"):
            BlankMessageAgent(fake, OPTIONS).run(TASK)
        assert fake.requests == ()


class TestLLMErrors:
    @pytest.mark.parametrize(
        "error",
        [
            LLMRefusalError(
                "Declined.", request_id="req_r", usage=TokenUsage(input_tokens=9, output_tokens=1)
            ),
            LLMOutputTruncatedError("Cut off.", request_id="req_t", usage=FAKE_USAGE),
            LLMRateLimitError("Rate limited.", request_id="req_l", status_code=429),
            LLMAuthenticationError("Rejected.", status_code=401),
        ],
        ids=lambda error: type(error).__name__,
    )
    def test_propagate_unchanged_with_their_metadata_and_no_retry(self, error: LLMError) -> None:
        request_id, status_code, usage = error.request_id, error.status_code, error.usage
        fake = FakeLLMClient([error])
        with pytest.raises(type(error)) as caught:
            make_agent(fake).run(TASK)
        assert caught.value is error  # the same object: not wrapped or replaced
        assert (caught.value.request_id, caught.value.status_code, caught.value.usage) == (
            request_id,
            status_code,
            usage,
        )
        assert len(fake.requests) == 1


class TestDefinition:
    @pytest.mark.parametrize(
        "missing", ["role", "system_prompt", "prompt_version", "build_user_message"]
    )
    def test_a_missing_member_prevents_instantiation(self, missing: str) -> None:
        members = ("role", "system_prompt", "prompt_version", "build_user_message")
        namespace = {name: EchoAgent.__dict__[name] for name in members if name != missing}
        incomplete = type("IncompleteAgent", (SDLCBaseAgent,), namespace)
        fake = FakeLLMClient()
        with pytest.raises(TypeError, match=missing):
            incomplete(fake, OPTIONS)
        assert fake.requests == ()

    @pytest.mark.parametrize(
        ("member", "value"),
        [
            ("role", "poet"),
            ("system_prompt", ""),
            ("system_prompt", "  \n"),
            ("system_prompt", "s" * (MAX_SYSTEM_CHARS + 1)),
            ("prompt_version", ""),
            ("prompt_version", "echo v1"),
            ("prompt_version", "v" * (MAX_PROMPT_VERSION_CHARS + 1)),
        ],
    )
    def test_an_invalid_definition_fails_at_construction(self, member: str, value: str) -> None:
        broken = type("BrokenAgent", (EchoAgent,), {member: property(lambda self: value)})
        with pytest.raises(ValidationError):
            broken(FakeLLMClient(), OPTIONS)

    def test_accepts_definitions_at_the_limits(self) -> None:
        class LimitAgent(EchoAgent):
            @property
            def system_prompt(self) -> str:
                return "s" * MAX_SYSTEM_CHARS

            @property
            def prompt_version(self) -> str:
                return "v" * MAX_PROMPT_VERSION_CHARS

        result = LimitAgent(FakeLLMClient.replying("ok"), OPTIONS).run(TASK)
        assert result.prompt_version == "v" * MAX_PROMPT_VERSION_CHARS

    def test_the_definition_is_read_once_and_cached(self) -> None:
        reads: list[str] = []

        class CountingAgent(EchoAgent):
            @property
            def role(self) -> AgentRole:
                reads.append("role")
                return AgentRole.REQUIREMENTS

            @property
            def system_prompt(self) -> str:
                reads.append("system_prompt")
                return "You repeat the task."

            @property
            def prompt_version(self) -> str:
                reads.append("prompt_version")
                return "echo-v1"

        agent = CountingAgent(FakeLLMClient.replying("a", "b"), OPTIONS)
        agent.run(TASK)
        agent.run(TASK)
        assert sorted(reads) == ["prompt_version", "role", "system_prompt"]

    def test_runs_use_the_definition_validated_at_construction(self) -> None:
        class ChangingAgent(EchoAgent):
            version = "echo-v1"

            @property
            def prompt_version(self) -> str:
                return self.version

        fake = FakeLLMClient.replying("stories")
        agent = ChangingAgent(fake, OPTIONS)
        agent.version = "not valid now"  # would fail validation if run() read it again
        assert agent.run(TASK).prompt_version == "echo-v1"


class TestAgentInputError:
    def test_has_a_fixed_generic_message(self) -> None:
        error = AgentInputError()
        assert str(error) == error.message == "The input for this agent is not valid."

    def test_cannot_be_given_a_message(self) -> None:
        # No argument means the user's input can never be put into the message.
        with pytest.raises(TypeError):
            AgentInputError(TASK)  # type: ignore[call-arg]

    def test_a_subclass_can_set_its_own_fixed_message(self) -> None:
        class IdeaTooLongError(AgentInputError):
            default_message = "The idea must be at most 500 characters."

        error = IdeaTooLongError()
        assert isinstance(error, AgentInputError)
        assert str(error) == error.message == "The idea must be at most 500 characters."

    def test_is_neither_an_llm_error_nor_a_value_error(self) -> None:
        assert not issubclass(AgentInputError, LLMError)
        assert not issubclass(AgentInputError, ValueError)

    def test_the_message_never_contains_the_input(self) -> None:
        class RejectingAgent(EchoAgent):
            def build_user_message(self, task: str) -> str:
                raise AgentInputError()

        with pytest.raises(AgentInputError) as caught:
            RejectingAgent(FakeLLMClient(), OPTIONS).run("PLANTED-secret-idea")
        for text in (str(caught.value), repr(caught.value)):
            assert "PLANTED-secret-idea" not in text
