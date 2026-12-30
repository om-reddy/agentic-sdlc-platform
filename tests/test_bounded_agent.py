"""Tests for the bounded loop, with scripted answers, a fake clock and controlled tools (ADR-0009).

No test uses the network, real time or the disk. ``Requirements`` is used as the output model, so
that corrections are tested with the real rules.
"""

import json
import traceback
from collections.abc import Callable, Iterable
from functools import partial
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from agentic_sdlc.agents import (
    AgentInputError,
    AgentLimitError,
    AgentOutputError,
    BoundedAgent,
    BoundedResult,
    ModelOptions,
    ModelRequestEvent,
    RunEvent,
    RunLimit,
    RunLimits,
    RunSummary,
    ToolCallEvent,
    ToolCallStatus,
)
from agentic_sdlc.agents.bounded import MAX_CORRECTION_ENTRIES
from agentic_sdlc.domain.models import AgentRole
from agentic_sdlc.domain.requirements import Requirements
from agentic_sdlc.llm.errors import (
    LLMError,
    LLMOutputTruncatedError,
    LLMRateLimitError,
    LLMRefusalError,
    LLMResponseError,
    LLMTimeoutError,
)
from agentic_sdlc.llm.fake import FakeLLMClient, UnexpectedLLMCallError, fake_tool_use
from agentic_sdlc.llm.models import (
    MAX_SYSTEM_CHARS,
    AssistantTurn,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    MessageRole,
    OpaqueProviderContent,
    StopReason,
    TokenUsage,
    ToolCall,
    ToolChoice,
    ToolResults,
)
from agentic_sdlc.tools import Tool, ToolArguments, ToolExecutionError, ToolSet
from agentic_sdlc.workspace import FileErrorReason, ProjectFileError

MARKER = "PLANTED-7f3a"
NO_ROOM = "The result does not fit in what is left for this run."

GOOD = json.dumps(
    {
        "summary": f"A wishlist {MARKER}.",
        "assumptions": [],
        "user_stories": [],
        "open_questions": ["Who may use it?"],
    }
)
BAD = json.dumps(
    {"summary": MARKER, "assumptions": [], "user_stories": [], "open_questions": []}
)  # breaks a rule that only the full model knows


# --- Building blocks ----------------------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


class TextArguments(ToolArguments):
    text: str = "ok"


class World:
    """One agent with scripted answers, tools that do what they are told, and recorded events."""

    def __init__(
        self,
        answers: Iterable[LLMResponse | LLMError],
        *,
        counts: Iterable[int | LLMError] | None = None,
        limits: dict[str, Any] | None = None,
        max_tokens: int = 8_000,
        tool_seconds: float = 0,
        count_seconds: float = 0,
        complete_seconds: float = 0,
        observer: Callable[[RunEvent], None] | None = None,
    ) -> None:
        self.clock = Clock()
        self.events: list[RunEvent] = []
        self.ran: list[str] = []
        self.client = SlowClient(
            answers, counts, self.clock, count_seconds=count_seconds, seconds=complete_seconds
        )
        self.tool_seconds = tool_seconds
        self.agent = SampleAgent(
            self.client,
            ModelOptions(model="claude-haiku-5-5", max_tokens=max_tokens),
            ToolSet((self._tool("echo", self._echo), self._tool("blocked", self._blocked))),
            limits=RunLimits(**(limits or {})),
            observer=observer or self.events.append,
            clock=self.clock,
        )

    def _tool(self, name: str, run: Callable[[TextArguments], str]) -> Tool[TextArguments]:
        def timed(arguments: TextArguments) -> str:
            self.clock.now += self.tool_seconds
            self.ran.append(arguments.text)
            return run(arguments)

        return Tool(name, "A test tool.", TextArguments, timed)

    def _echo(self, arguments: TextArguments) -> str:
        if arguments.text == "missing":
            raise ProjectFileError(FileErrorReason.NOT_FOUND)
        if arguments.text == "bug":
            raise RuntimeError(MARKER)
        if arguments.text == "ctrl-c":
            raise KeyboardInterrupt
        return arguments.text

    def _blocked(self, arguments: TextArguments) -> str:
        raise ProjectFileError(FileErrorReason.PATH_OUTSIDE_PROJECT)

    def run(self) -> BoundedResult[Requirements]:
        return self.agent.run("idea")

    def fails_with(self, limit: RunLimit) -> None:
        with pytest.raises(AgentLimitError) as caught:
            self.run()
        assert caught.value.limit is limit
        assert self.summary.limit is limit

    @property
    def requests(self) -> tuple[LLMRequest, ...]:
        return self.client.requests

    @property
    def summary(self) -> RunSummary:
        (summary,) = [event for event in self.events if isinstance(event, RunSummary)]
        assert self.events[-1] is summary
        return summary

    @property
    def request_events(self) -> list[ModelRequestEvent]:
        return [event for event in self.events if isinstance(event, ModelRequestEvent)]

    @property
    def tool_events(self) -> list[ToolCallEvent]:
        return [event for event in self.events if isinstance(event, ToolCallEvent)]

    @property
    def purposes(self) -> list[str]:
        """The purpose of each request, after checking that its tool mode agrees."""
        purposes = [event.purpose.value for event in self.request_events]
        for purpose, request in zip(purposes, self.requests, strict=True):
            expected = ToolChoice.AUTO if purpose == "tools" else ToolChoice.NONE
            assert request.tool_choice is expected
        return purposes

    def results(self, request_number: int) -> list[str]:
        """The tool results at the end of a request."""
        last = self.requests[request_number - 1].messages[-1]
        assert isinstance(last, ToolResults)
        return [result.content for result in last.results]


class SlowClient(FakeLLMClient):
    """A fake client whose operations take time on the fake clock."""

    def __init__(
        self,
        answers: Iterable[LLMResponse | LLMError],
        counts: Iterable[int | LLMError] | None,
        clock: Clock,
        *,
        count_seconds: float,
        seconds: float,
    ) -> None:
        super().__init__(answers, token_counts=counts)
        self.clock = clock
        self.count_seconds = count_seconds
        self.seconds = seconds

    def count_input_tokens(self, request: LLMRequest) -> int:
        self.clock.now += self.count_seconds
        return super().count_input_tokens(request)

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.clock.now += self.seconds
        return super().complete(request)


class SampleAgent(BoundedAgent[Requirements]):
    @property
    def role(self) -> AgentRole:
        return AgentRole.REQUIREMENTS

    @property
    def system_prompt(self) -> str:
        return "Write requirements."

    @property
    def prompt_version(self) -> str:
        return "sample-v1"

    @property
    def allowed_tools(self) -> frozenset[str]:
        return frozenset({"echo", "blocked"})

    @property
    def output_model(self) -> type[Requirements]:
        return Requirements

    def build_user_message(self, task: str) -> str:
        if task == "invalid":
            raise AgentInputError
        return f"<idea>{task}</idea>"


_ids = iter(range(10**9))


def calls(*texts: str) -> LLMResponse:
    """An answer that asks for tools: ``blocked`` for that word, a new tool for ``?x``, or echo."""
    tool_calls = []
    for text in texts:
        name = text[1:] if text.startswith("?") else "blocked" if text == "blocked" else "echo"
        arguments = json.dumps({"text": text})
        tool_calls.append(ToolCall(call_id=f"call_{next(_ids)}", name=name, arguments=arguments))
    return fake_tool_use(*tool_calls)


def answer(
    text: str, usage: TokenUsage | None = None, stop: StopReason = StopReason.END_TURN
) -> LLMResponse:
    return LLMResponse(
        text=text,
        model="claude-haiku-5-5",
        stop_reason=stop,
        usage=usage or TokenUsage(input_tokens=10, output_tokens=20),
        turn=AssistantTurn(
            text=text, provider_content=OpaqueProviderContent(provider="fake", payload="[]")
        ),
    )


# --- The request rules --------------------------------------------------------------------


class TestRequestRules:
    """Every row of the examples in ADR-0009, section 4, and the same rules for other limits."""

    @pytest.mark.parametrize(
        ("limit", "tool_requests", "answers", "purposes", "error"),
        [
            (10, 3, [GOOD], ["tools"] * 4, None),
            (10, 3, [BAD, GOOD], ["tools"] * 4 + ["correction"], None),
            (10, 3, [BAD, BAD], ["tools"] * 4 + ["correction"], AgentOutputError),
            (10, 7, [BAD, GOOD], ["tools"] * 8 + ["correction"], None),
            (10, 8, [GOOD], ["tools"] * 8 + ["final"], None),
            (10, 8, [BAD, GOOD], ["tools"] * 8 + ["final", "correction"], None),
            (10, 8, [BAD, BAD], ["tools"] * 8 + ["final", "correction"], AgentOutputError),
            (4, 0, [GOOD], ["tools"], None),
            (4, 1, [BAD, GOOD], ["tools"] * 2 + ["correction"], None),
            (4, 2, [GOOD], ["tools"] * 2 + ["final"], None),
            (4, 2, [BAD, GOOD], ["tools"] * 2 + ["final", "correction"], None),
            (4, 2, [BAD, BAD], ["tools"] * 2 + ["final", "correction"], AgentOutputError),
            (3, 0, [GOOD], ["tools"], None),
            (3, 0, [BAD, GOOD], ["tools", "correction"], None),
            (3, 1, [GOOD], ["tools", "final"], None),
            (3, 1, [BAD, GOOD], ["tools", "final", "correction"], None),
            (3, 1, [BAD, BAD], ["tools", "final", "correction"], AgentOutputError),
        ],
    )
    def test_number_purpose_and_tool_mode_of_each_request(
        self,
        limit: int,
        tool_requests: int,
        answers: list[str],
        purposes: list[str],
        error: type[Exception] | None,
    ) -> None:
        script = [calls("ok") for _ in range(tool_requests)] + [answer(text) for text in answers]
        # One more answer than needed: a request too many would use it.
        world = World([*script, answer(GOOD)], limits={"max_model_requests": limit})
        if error:
            with pytest.raises(error):
                world.run()
        else:
            assert isinstance(world.run().output, Requirements)
        assert world.purposes == purposes
        assert world.client.remaining == 1
        assert world.summary.model_requests == len(purposes)
        assert world.summary.corrections == purposes.count("correction")

    @pytest.mark.parametrize("failure", [LLMOutputTruncatedError, LLMRefusalError])
    def test_a_failed_final_request_gets_no_correction(self, failure: type[LLMError]) -> None:
        world = World([*(calls("ok") for _ in range(8)), failure("Failed.")])
        with pytest.raises(failure):
            world.run()
        assert world.purposes == ["tools"] * 8 + ["final"]

    def test_the_loop_ends_even_if_the_purpose_rules_were_wrong(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from agentic_sdlc.agents import bounded

        monkeypatch.setattr(bounded, "RESERVED_REQUESTS", 0)
        world = World([calls("ok") for _ in range(9)], limits={"max_model_requests": 4})
        world.fails_with(RunLimit.MODEL_REQUESTS)
        assert len(world.requests) == 4


class TestConversation:
    def test_it_only_grows_and_nothing_else_changes(self) -> None:
        world = World([calls("a", "b"), calls("missing"), answer(BAD), answer(GOOD)])
        world.run()
        for earlier, later in zip(world.requests, world.requests[1:], strict=False):
            assert later.messages[: len(earlier.messages)] == earlier.messages
            assert len(later.messages) == len(earlier.messages) + 2
            for field in ("model", "system", "tools", "output_schema", "effort"):
                assert getattr(later, field) == getattr(earlier, field)

    def test_each_count_covers_the_request_that_follows(self) -> None:
        world = World([calls("ok"), answer(BAD), answer(GOOD)])
        world.run()
        for counted, sent in zip(world.client.count_requests, world.requests, strict=True):
            same = {"max_tokens": 1, "timeout_seconds": None}
            assert counted.model_copy(update=same) == sent.model_copy(update=same)

    def test_automatic_retries_are_forbidden_for_both_kinds_of_request(self) -> None:
        world = World([calls("ok"), answer(GOOD)])
        world.run()
        sent = (*world.client.count_requests, *world.requests)
        assert [request.allow_retries for request in sent] == [False] * 4

    def test_results_match_their_calls_in_order(self) -> None:
        first = calls("a", "missing", "c")
        world = World([first, answer(GOOD)])
        world.run()
        assert world.ran == ["a", "missing", "c"]
        assert world.results(2) == ["a", "The file or folder was not found.", "c"]
        results = world.requests[1].messages[-1]
        assert isinstance(results, ToolResults) and first.turn is not None
        assert [r.call_id for r in results.results] == [c.call_id for c in first.turn.tool_calls]
        assert [r.is_error for r in results.results] == [False, True, False]
        assert world.requests[1].messages[1] is first.turn


# --- Tools --------------------------------------------------------------------------------


class TestToolCalls:
    def test_unknown_tools_are_answered_counted_and_never_named(self) -> None:
        world = World([calls(f"?{MARKER}", "?write_file", "ok"), answer(GOOD)])
        world.run()
        assert world.results(2) == ["This tool is not available."] * 2 + ["ok"]
        assert [event.tool for event in world.tool_events] == ["unknown", "unknown", "echo"]
        assert world.summary.tool_calls_executed == 3

    def test_the_third_blocked_path_ends_the_run_at_once(self) -> None:
        world = World([calls("blocked"), calls("a", "blocked", "blocked", "never")])
        world.fails_with(RunLimit.BLOCKED_PATHS)
        assert "never" not in world.ran
        assert len(world.requests) == 2
        summary = world.summary
        assert (summary.tool_calls_executed, summary.tool_calls_not_executed) == (4, 1)
        assert summary.blocked_paths == 3

    def test_two_blocked_paths_are_only_reported_to_the_model(self) -> None:
        world = World([calls("blocked", "blocked"), answer(GOOD)])
        world.run()
        assert world.results(2) == ["The path must be relative and stay in the project."] * 2
        assert [event.status for event in world.tool_events] == [ToolCallStatus.BLOCKED] * 2

    def test_a_batch_that_exactly_uses_the_allowance_runs_and_switches_tools_off(self) -> None:
        world = World(
            [calls("a"), calls("b", "c"), answer(BAD), answer(GOOD)], limits={"max_tool_calls": 3}
        )
        world.run()
        assert world.ran == ["a", "b", "c"]
        assert world.purposes == ["tools", "tools", "final", "correction"]

    def test_a_batch_that_exceeds_the_allowance_does_not_run_at_all(self) -> None:
        world = World([calls("a"), calls("b", "c", "d")], limits={"max_tool_calls": 3})
        world.fails_with(RunLimit.TOOL_CALLS)
        assert world.ran == ["a"]
        assert world.summary.tool_calls_not_executed == 3

    def test_an_unexpected_failure_ends_the_run_and_sends_nothing(self) -> None:
        world = World([calls("a", "bug", "never")])
        with pytest.raises(ToolExecutionError) as caught:
            world.run()
        assert world.ran == ["a", "bug"]
        assert len(world.client.count_requests) == 1
        event = world.tool_events[-1]
        assert (event.tool, event.status, event.reason) == ("echo", "failed", "internal_error")
        summary = world.summary
        assert (summary.tool_calls_executed, summary.tool_calls_not_executed) == (2, 1)
        assert MARKER not in "".join(traceback.format_exception(caught.value)) + str(world.events)


class TestResultBudget:
    """Everything sent back counts, in UTF-8 bytes, including fixed error messages."""

    def test_reaching_the_limit_exactly_is_allowed_and_switches_tools_off(self) -> None:
        # "é" is one character and two bytes.
        world = World([calls("é" * 50), answer(GOOD)], limits={"max_tool_result_bytes": 100})
        world.run()
        assert world.results(2) == ["é" * 50]
        assert world.purposes == ["tools", "final"]

    def test_a_result_that_does_not_fit_is_replaced_and_the_replacement_counts(self) -> None:
        limit = 100 + len(NO_ROOM)
        world = World(
            [calls("x" * 100, "é" * 40), answer(GOOD)], limits={"max_tool_result_bytes": limit}
        )
        world.run()
        assert world.results(2) == ["x" * 100, NO_ROOM]
        assert [event.reason for event in world.tool_events] == [None, "result_limit"]
        assert sum(event.result_bytes for event in world.tool_events) == limit
        assert world.purposes == ["tools", "final"]

    def test_the_run_ends_if_even_the_replacement_does_not_fit(self) -> None:
        limit = 100 + len(NO_ROOM) - 1
        world = World(
            [calls("x" * 100, "y" * 90, "never")], limits={"max_tool_result_bytes": limit}
        )
        world.fails_with(RunLimit.TOOL_RESULTS)
        assert "never" not in world.ran
        assert len(world.client.count_requests) == 1  # the incomplete batch was never sent
        assert sum(event.result_bytes for event in world.tool_events) == 100

    def test_expected_errors_count_too(self) -> None:
        message = len("The file or folder was not found.")
        limits = {"max_tool_result_bytes": 2 * message}
        world = World([calls("missing", "missing"), answer(GOOD)], limits=limits)
        world.run()
        assert world.purposes == ["tools", "final"]

        limits = {"max_tool_result_bytes": 2 * message - 1}
        world = World([calls("missing", "missing")], limits=limits)
        world.fails_with(RunLimit.TOOL_RESULTS)

    def test_repeated_reads_reach_the_default_limit(self) -> None:
        kib_24 = "x" * 24 * 1024
        world = World([calls(kib_24), calls(kib_24), calls(kib_24), answer(GOOD)])
        world.run()
        assert world.results(4) == [NO_ROOM]
        assert sum(event.result_bytes for event in world.tool_events) <= 64 * 1024


# --- Tokens -------------------------------------------------------------------------------


class TestTokenBudget:
    def test_every_usage_field_is_added_once(self) -> None:
        usage = TokenUsage(
            input_tokens=1,
            output_tokens=20,
            cache_read_input_tokens=300,
            cache_creation_input_tokens=4_000,
        )
        world = World([answer(BAD, usage), answer(GOOD, usage)], counts=[5_000, 5_000])
        result = world.run()
        assert result.summary.usage == TokenUsage(
            input_tokens=2,
            output_tokens=40,
            cache_read_input_tokens=600,
            cache_creation_input_tokens=8_000,
        )
        assert result.summary.unconfirmed_tokens == 0

    def test_actual_usage_replaces_the_reservation_and_max_tokens_shrinks(self) -> None:
        used = TokenUsage(input_tokens=1_000, output_tokens=2_000, cache_read_input_tokens=500)
        world = World(
            [answer(BAD, used), answer(GOOD)],
            counts=[1_200, 2_500],
            limits={"max_estimated_tokens": 10_000},
        )
        world.run()
        # 10,000 - 1,320 leaves more than the configured 8,000. Then 10,000 - 3,500 - 2,750.
        # The estimates of 1,200 and 2,500 have the safety margin of 10%.
        assert [request.max_tokens for request in world.requests] == [8_000, 3_750]

    @pytest.mark.parametrize(("estimate", "sent"), [(7_272, True), (7_273, False)])
    def test_the_minimum_for_an_answer_is_exact(self, estimate: int, sent: bool) -> None:
        world = World([answer(GOOD)], counts=[estimate], limits={"max_estimated_tokens": 10_000})
        if sent:
            world.run()
            assert world.requests[0].max_tokens == 2_000
        else:
            world.fails_with(RunLimit.TOKENS)
            assert world.requests == ()
            assert world.summary.model_requests == 0

    def test_usage_above_the_estimate_prevents_tools_and_every_further_request(self) -> None:
        over = TokenUsage(input_tokens=9_000, output_tokens=2_000)
        response = calls("never").model_copy(update={"usage": over})
        world = World([response], counts=[100], limits={"max_estimated_tokens": 10_000})
        world.fails_with(RunLimit.TOKENS)
        assert world.ran == []
        assert len(world.client.count_requests) == 1
        assert world.summary.usage == over
        assert world.summary.budget_overrun_tokens == 1_000

    def test_an_invalid_answer_above_the_estimate_is_not_followed_by_a_token_count(self) -> None:
        over = TokenUsage(input_tokens=9_000, output_tokens=2_000)
        world = World([answer(BAD, over)], limits={"max_estimated_tokens": 10_000})
        world.fails_with(RunLimit.TOKENS)
        assert len(world.client.count_requests) == 1

    @pytest.mark.parametrize(("output", "overrun"), [(1_000, 0), (1_001, 1), (2_000, 1_000)])
    def test_a_valid_answer_above_the_budget_is_kept_reported_and_ends_the_run(
        self, output: int, overrun: int
    ) -> None:
        usage = TokenUsage(input_tokens=9_000, output_tokens=output)
        world = World(
            [answer(GOOD, usage), calls("never")], limits={"max_estimated_tokens": 10_000}
        )
        result = world.run()
        assert result.summary.budget_overrun_tokens == overrun
        assert world.summary == result.summary  # the observer is told too
        assert (result.summary.limit, result.summary.error_type) == (None, None)
        assert (len(world.client.count_requests), len(world.requests), world.ran) == (1, 1, [])

    def test_too_little_budget_for_a_correction_is_a_limit_not_an_output_error(self) -> None:
        world = World([answer(BAD)], counts=[100, 7_246], limits={"max_estimated_tokens": 10_000})
        world.fails_with(RunLimit.TOKENS)
        assert world.summary.corrections == 0  # it was needed, but not sent

    def test_a_failure_without_usage_leaves_its_reservation_unconfirmed(self) -> None:
        world = World([LLMTimeoutError("Timed out.")], counts=[700])
        with pytest.raises(LLMTimeoutError):
            world.run()
        assert world.summary.unconfirmed_tokens == 770 + 8_000
        assert world.summary.usage.total_tokens == 0
        assert world.request_events[0].error_type == "LLMTimeoutError"

    def test_a_failure_with_usage_is_accounted_for(self) -> None:
        usage = TokenUsage(input_tokens=5, output_tokens=6)
        world = World([LLMRefusalError("Refused.", usage=usage, request_id="req_1")])
        with pytest.raises(LLMRefusalError):
            world.run()
        assert (world.summary.usage, world.summary.unconfirmed_tokens) == (usage, 0)
        assert world.request_events[0].request_id == "req_1"

    def test_a_failed_count_ends_the_run_without_a_guess(self) -> None:
        error = LLMRateLimitError("Limited.")
        world = World([answer(GOOD)], counts=[error])
        with pytest.raises(LLMRateLimitError) as caught:
            world.run()
        assert caught.value is error
        assert world.requests == ()
        assert (world.summary.model_requests, world.summary.unconfirmed_tokens) == (0, 0)


# --- Time ---------------------------------------------------------------------------------


class TestDeadline:
    def test_a_run_may_use_all_but_the_last_moment(self) -> None:
        World([answer(GOOD)], complete_seconds=299.9).run()

    @pytest.mark.parametrize(
        ("seconds", "counted", "completed", "ran"),
        [
            ({"count_seconds": 300}, 1, 0, 0),  # after counting
            ({"complete_seconds": 300}, 1, 1, 0),  # after completing, although valid tools follow
            ({"tool_seconds": 300}, 1, 1, 1),  # after a tool: the second call doesn't run
        ],
        ids=lambda value: str(value),
    )
    def test_time_is_checked_after_every_operation(
        self, seconds: dict[str, float], counted: int, completed: int, ran: int
    ) -> None:
        world = World([calls("a", "b"), answer(GOOD)], **seconds)  # type: ignore[arg-type]
        world.fails_with(RunLimit.TIME)
        assert len(world.client.count_requests) == counted
        assert len(world.requests) == completed
        assert len(world.ran) == ran

    @pytest.mark.parametrize(
        ("script", "options"),
        [
            ([], {"count_seconds": 300, "counts": [99_999]}),  # also too many tokens
            ([calls(*"abcd")], {"complete_seconds": 300, "limits": {"max_tool_calls": 3}}),
            ([calls("blocked", "blocked", "blocked")], {"tool_seconds": 100}),
        ],
        ids=["tokens", "tool_calls", "blocked_paths"],
    )
    def test_time_is_the_reported_limit_if_another_is_reached_too(
        self, script: list[LLMResponse], options: dict[str, Any]
    ) -> None:
        World(script, **options).fails_with(RunLimit.TIME)

    def test_a_valid_answer_that_arrives_late_is_not_accepted(self) -> None:
        world = World([answer(GOOD)], complete_seconds=300)
        world.fails_with(RunLimit.TIME)
        assert world.summary.usage.total_tokens == 30  # still accounted for

    def test_time_is_checked_again_after_validating_the_answer(self) -> None:
        world = World([answer(GOOD)])
        clock = world.clock

        class SlowRequirements(Requirements):
            def model_post_init(self, context: Any) -> None:
                clock.now += 300

        world.agent._output_model = SlowRequirements
        world.fails_with(RunLimit.TIME)

    def test_a_late_invalid_answer_is_a_time_limit_not_an_output_error(self) -> None:
        world = World([answer(BAD), answer(BAD)], complete_seconds=150)
        world.fails_with(RunLimit.TIME)

    def test_each_timeout_is_the_smaller_of_the_setting_and_the_time_left(self) -> None:
        world = World([calls("a"), answer(GOOD)], count_seconds=100, complete_seconds=30)
        world.run()
        counts = [request.timeout_seconds for request in world.client.count_requests]
        completions = [request.timeout_seconds for request in world.requests]
        assert (counts, completions) == ([60, 60], [60, 60])

        world = World([calls("a"), answer(GOOD)], count_seconds=100, complete_seconds=60)
        world.fails_with(RunLimit.TIME)
        assert [request.timeout_seconds for request in world.requests] == [60, 40]

    def test_an_llm_error_takes_precedence_over_the_deadline(self) -> None:
        world = World([LLMTimeoutError("Timed out.")], complete_seconds=400)
        with pytest.raises(LLMTimeoutError):
            world.run()
        assert world.summary.limit is None


# --- Answers and correction ---------------------------------------------------------------


def correction_for(text: str) -> str:
    """The correction message that an invalid answer leads to."""
    world = World([answer(text), answer(GOOD)])
    world.run()
    assert world.purposes == ["tools", "correction"]
    message = world.requests[1].messages[-1]
    assert isinstance(message, LLMMessage) and message.role is MessageRole.USER
    first, *problems = message.content.splitlines()
    assert first.startswith("Your answer was not valid.")
    return "\n".join(problems)


class TestCorrection:
    def test_the_output_is_validated_by_the_full_model(self) -> None:
        result = World([answer(GOOD)]).run()
        assert result.output == Requirements.model_validate_json(GOOD)
        assert (result.role, result.prompt_version) == (AgentRole.REQUIREMENTS, "sample-v1")
        assert correction_for(BAD) == "- (whole answer): open_question_required"

    @pytest.mark.parametrize(
        "text",
        [
            "not json",
            f"```json\n{GOOD}\n```",
            GOOD[:-1],
            GOOD[:-1] + f', "summary": "{MARKER}"}}',
            GOOD[:-1] + ', "extra": NaN}',
            GOOD[:-1] + ', "extra": 1e400}',
            GOOD.replace("wishlist", "\\ud800"),
            "[" * 100_000,
        ],
        ids=["text", "fenced", "cut", "duplicate", "nan", "infinite", "surrogate", "deep"],
    )
    def test_text_that_is_not_strict_json_is_corrected(self, text: str) -> None:
        assert correction_for(text) == (
            "- (whole answer): not valid JSON with unique keys, finite numbers and valid Unicode"
        )

    def test_locations_use_only_known_names_and_positions(self) -> None:
        story = {
            "label": MARKER,
            "user_type": "user",
            "capability": 5,
            "benefit": "b",
            "acceptance_criteria": [{MARKER: 1}],
        }
        data = {**json.loads(GOOD), "user_stories": [story], MARKER: {MARKER: MARKER}}
        message = correction_for(json.dumps(data))
        assert MARKER not in message
        assert message.splitlines() == [
            "- user_stories.0.label: string_pattern_mismatch",
            "- user_stories.0.capability: string_type",
            "- user_stories.0.acceptance_criteria.0.given: missing",
            "- user_stories.0.acceptance_criteria.0.when: missing",
            "- user_stories.0.acceptance_criteria.0.then: missing",
            "- user_stories.0.acceptance_criteria.0.assumption_labels: missing",
            "- user_stories.0.acceptance_criteria.0.(unlisted field): extra_forbidden",
            "- user_stories.0.acceptance_criteria: too_short",
            "- (unlisted field): extra_forbidden",
        ]

    def test_at_most_twenty_problems_are_listed(self) -> None:
        data = {**json.loads(GOOD), **{f"x{number}": 1 for number in range(50)}}
        assert len(correction_for(json.dumps(data)).splitlines()) == MAX_CORRECTION_ENTRIES == 20

    def test_a_failed_correction_reveals_nothing(self) -> None:
        world = World([answer(BAD), answer(f'{{"{MARKER}": 1}}')])
        with pytest.raises(AgentOutputError) as caught:
            world.run()
        assert caught.value.__cause__ is None
        assert caught.value.__context__ is None
        assert MARKER not in "".join(traceback.format_exception(caught.value)) + str(world.events)

    @pytest.mark.parametrize(
        "error",
        [
            LLMRefusalError("Refused."),
            LLMOutputTruncatedError("Cut off."),
            LLMResponseError("The model returned no text."),
            LLMRateLimitError("Limited."),
            LLMTimeoutError("Timed out."),
        ],
        ids=lambda error: type(error).__name__,
    )
    def test_llm_errors_pass_through_unchanged_without_a_correction(self, error: LLMError) -> None:
        world = World([error, answer(GOOD)])
        with pytest.raises(LLMError) as caught:
            world.run()
        assert caught.value is error
        assert world.purposes == ["tools"]

    @pytest.mark.parametrize(
        "script",
        [
            [answer(GOOD, stop=StopReason.STOP_SEQUENCE)],
            [answer(GOOD).model_copy(update={"turn": None})],
            [calls("a"), calls("never")],  # request 2 of 3 is final: no tools
            [answer(BAD), calls("never")],  # the correction may not use tools
        ],
        ids=["stop_sequence", "no_turn", "tools_in_final", "tools_in_correction"],
    )
    def test_unexpected_responses_end_the_run(self, script: list[LLMResponse]) -> None:
        world = World([*script, answer(GOOD)], limits={"max_model_requests": 3})
        with pytest.raises(LLMResponseError, match="not expected"):
            world.run()
        assert "never" not in world.ran
        assert world.client.remaining == 1


# --- Observer -----------------------------------------------------------------------------


class TestObserver:
    def test_a_successful_run_reports_requests_calls_and_a_summary_in_order(self) -> None:
        world = World([calls("a", "missing"), answer(GOOD)], complete_seconds=2, tool_seconds=1)
        result = world.run()
        assert [type(event).__name__ for event in world.events] == [
            "ModelRequestEvent",
            "ToolCallEvent",
            "ToolCallEvent",
            "ModelRequestEvent",
            "RunSummary",
        ]
        assert world.events[-1] == result.summary
        assert result.summary.duration_ms == 6_000
        assert [event.duration_ms for event in world.request_events] == [2_000, 2_000]
        assert [event.duration_ms for event in world.tool_events] == [1_000, 1_000]
        assert result.summary.error_type is None

    def test_events_contain_no_text_from_the_model_the_user_or_the_tools(self) -> None:
        world = World([calls(f"?{MARKER}", MARKER, "blocked"), answer(BAD), answer(GOOD)])
        world.agent.run(MARKER)
        text = "".join(event.model_dump_json() + repr(event) for event in world.events)
        assert MARKER not in text
        assert "call_" not in text.replace("tool_calls_", "")

    def test_a_failing_observer_never_changes_a_successful_run(self) -> None:
        def broken(event: RunEvent) -> None:
            raise OSError(MARKER)

        world = World([calls("a"), answer(BAD), answer(GOOD)], observer=broken)
        result = world.run()
        assert [request.tool_choice.value for request in world.requests] == ["auto", "auto", "none"]
        assert result.summary.observer_failures == 5  # 3 requests, 1 call, 1 summary

    @pytest.mark.parametrize(
        ("script", "error"),
        [
            ([LLMRefusalError("Refused.")], LLMRefusalError),
            ([calls("blocked", "blocked", "blocked")], AgentLimitError),
            ([calls("bug")], ToolExecutionError),
            ([answer(BAD), answer(BAD)], AgentOutputError),
            ([calls("ctrl-c")], KeyboardInterrupt),
        ],
        ids=lambda value: getattr(value, "__name__", ""),
    )
    def test_a_failing_observer_never_hides_the_original_error(
        self, script: list[LLMResponse | LLMError], error: type[BaseException]
    ) -> None:
        def broken(event: RunEvent) -> None:
            raise RuntimeError(MARKER)

        with pytest.raises(error) as caught:
            World(script, observer=broken).run()
        assert MARKER not in "".join(traceback.format_exception(caught.value))

    def test_an_interruption_still_reports_a_summary(self) -> None:
        world = World([calls("ctrl-c", "never")])
        with pytest.raises(KeyboardInterrupt):
            world.run()
        assert world.summary.error_type == "KeyboardInterrupt"
        assert world.summary.tool_calls_not_executed == 1

    def test_an_interrupted_request_leaves_its_reservation_unconfirmed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def interrupted(request: LLMRequest) -> LLMResponse:
            raise KeyboardInterrupt

        world = World([], counts=[500])
        monkeypatch.setattr(world.client, "complete", interrupted)
        with pytest.raises(KeyboardInterrupt):
            world.run()
        assert world.summary.model_requests == 1
        assert world.summary.unconfirmed_tokens == 550 + 8_000

    def test_invalid_input_sends_nothing_and_is_reported(self) -> None:
        world = World([answer(GOOD)])
        with pytest.raises(AgentInputError):
            world.agent.run("invalid")
        assert world.client.count_requests == ()
        assert world.summary.error_type == "AgentInputError"


# --- The agent ----------------------------------------------------------------------------


class TestAgent:
    def test_nothing_carries_over_from_one_run_to_the_next(self) -> None:
        world = World(
            [
                calls("a", "blocked", "blocked"),
                answer(BAD),
                answer(BAD),  # run 1: AgentOutputError, with everything partly used
                calls("b", "blocked", "blocked"),
                answer(BAD),
                answer(GOOD),  # run 2: success, but only if run 1 left nothing behind
                LLMTimeoutError("Timed out."),  # run 3
                calls("c", "d", "e"),
                answer(GOOD),  # run 4
            ],
            limits={"max_model_requests": 3, "max_tool_calls": 3, "max_tool_result_bytes": 200},
        )
        with pytest.raises(AgentOutputError):
            world.agent.run("first")
        world.clock.now += 1_000  # far past the first run's deadline
        second = world.agent.run("second")
        with pytest.raises(LLMTimeoutError):
            world.agent.run("third")
        fourth = world.agent.run("fourth")

        assert (second.summary.model_requests, second.summary.blocked_paths) == (3, 2)
        assert second.summary.usage.total_tokens == 90
        assert fourth.summary.model_dump(exclude={"usage", "duration_ms"}) == {
            "model_requests": 2,
            "tool_calls_executed": 3,
            "tool_calls_not_executed": 0,
            "blocked_paths": 0,
            "corrections": 0,
            "budget_overrun_tokens": 0,
            "unconfirmed_tokens": 0,
            "observer_failures": 0,
            "error_type": None,
            "limit": None,
        }
        firsts = [request.messages for request in world.requests if len(request.messages) == 1]
        assert [message.content for (message,) in firsts if isinstance(message, LLMMessage)] == [
            f"<idea>{name}</idea>" for name in ("first", "second", "third", "fourth")
        ]

    def test_tools_outside_the_allowlist_are_refused_at_construction(self) -> None:
        options = ModelOptions(model="claude-haiku-5-5", max_tokens=100)
        extra = Tool("write_file", "Write.", TextArguments, lambda arguments: "")
        with pytest.raises(ValueError, match="must not have"):
            SampleAgent(FakeLLMClient(), options, ToolSet((extra,)))
        with pytest.raises(ValueError, match="at least one tool"):
            SampleAgent(FakeLLMClient(), options, ToolSet(()))

    def test_an_exhausted_script_is_a_test_error_not_a_result(self) -> None:
        with pytest.raises(UnexpectedLLMCallError):
            World([calls("a")]).run()

    def test_another_output_model_can_be_used(self) -> None:
        class Note(BaseModel):
            text: str

        class NoteAgent(SampleAgent):
            @property
            def output_model(self) -> Any:
                return Note

        echo = Tool("echo", "Echo.", TextArguments, lambda arguments: "")
        options = ModelOptions(model="claude-haiku-5-5", max_tokens=100)
        client = FakeLLMClient([answer('{"text": "hi"}')])
        output: Any = NoteAgent(client, options, ToolSet((echo,))).run("idea").output
        assert output == Note(text="hi")


# --- The agent's definition ---------------------------------------------------------------

OPTIONS = ModelOptions(model="claude-haiku-5-5", max_tokens=100)
ECHO = ToolSet((Tool("echo", "Echo.", TextArguments, lambda arguments: ""),))
MEMBERS = (
    "role",
    "system_prompt",
    "prompt_version",
    "allowed_tools",
    "output_model",
    "build_user_message",
)


def _read(values: dict[str, Any], name: str, agent: object) -> Any:
    """A property whose value a test can change after the agent was created."""
    return values[name]


class TestDefinition:
    @pytest.mark.parametrize("missing", MEMBERS)
    def test_a_missing_member_prevents_instantiation(self, missing: str) -> None:
        namespace = {name: SampleAgent.__dict__[name] for name in MEMBERS if name != missing}
        incomplete: Any = type("IncompleteAgent", (BoundedAgent,), namespace)
        with pytest.raises(TypeError, match=missing):
            incomplete(FakeLLMClient(), OPTIONS, ECHO)

    @pytest.mark.parametrize(
        ("member", "value"),
        [
            ("role", "poet"),
            ("system_prompt", ""),
            ("system_prompt", "  \n"),
            ("system_prompt", "s" * (MAX_SYSTEM_CHARS + 1)),
            ("prompt_version", ""),
            ("prompt_version", "has spaces"),
            ("prompt_version", "v" * 51),
        ],
    )
    def test_an_invalid_definition_fails_at_construction(self, member: str, value: str) -> None:
        broken: Any = type("Broken", (SampleAgent,), {member: property(lambda self: value)})
        with pytest.raises(ValidationError, match=member):
            broken(FakeLLMClient(), OPTIONS, ECHO)

    def test_definitions_at_the_limits_are_accepted(self) -> None:
        members = {
            "system_prompt": property(lambda self: "s" * MAX_SYSTEM_CHARS),
            "prompt_version": property(lambda self: "v" * 50),
        }
        agent: Any = type("LimitAgent", (SampleAgent,), members)
        result = agent(FakeLLMClient([answer(GOOD)]), OPTIONS, ECHO).run("idea")
        assert result.prompt_version == "v" * 50

    def test_runs_use_the_definition_checked_at_construction(self) -> None:
        values: dict[str, Any] = {
            "role": AgentRole.REQUIREMENTS,
            "system_prompt": "Write requirements.",
            "prompt_version": "sample-v1",
        }
        members = {name: property(partial(_read, values, name)) for name in values}
        changing: Any = type("ChangingAgent", (SampleAgent,), members)
        client = FakeLLMClient([answer(GOOD)])
        agent = changing(client, OPTIONS, ECHO)
        values.update(role=AgentRole.CODING, system_prompt="Changed.", prompt_version="changed-v2")
        result = agent.run("idea")
        assert client.requests[0].system == "Write requirements."
        assert (result.role, result.prompt_version) == (AgentRole.REQUIREMENTS, "sample-v1")

    def test_an_invalid_first_message_sends_nothing(self) -> None:
        members = {"build_user_message": lambda self, task: "   "}
        blank: Any = type("BlankAgent", (SampleAgent,), members)
        client = FakeLLMClient([answer(GOOD)])
        with pytest.raises(ValidationError, match="content"):
            blank(client, OPTIONS, ECHO).run("idea")
        assert (client.requests, client.count_requests) == ((), ())

    def test_the_result_and_event_report_what_the_provider_answered(self) -> None:
        answered = answer(GOOD).model_copy(update={"model": "claude-haiku-5-5-20261201"})
        world = World([answered])
        assert world.run().model == "claude-haiku-5-5-20261201"
        (event,) = world.request_events
        assert (event.model, event.stop_reason) == (answered.model, StopReason.END_TURN)
