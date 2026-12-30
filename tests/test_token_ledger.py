"""Tests for the token ledger, alone and in the agent loop (ADR-0011, section 7)."""

import sys
import warnings
from pathlib import Path
from types import FrameType
from typing import Any

import pytest

from agentic_sdlc.agents import (
    AgentLimitError,
    AgentOutputError,
    LedgerError,
    RunEvent,
    RunLimit,
    TokenLedger,
)
from agentic_sdlc.agents import bounded as bounded_module
from agentic_sdlc.agents import ledger as ledger_module
from agentic_sdlc.agents.ledger import with_input_margin
from agentic_sdlc.llm.errors import (
    LLMError,
    LLMRefusalError,
    LLMResponseError,
    LLMTimeoutError,
)
from agentic_sdlc.llm.models import LLMRequest, LLMResponse, TokenUsage
from test_bounded_agent import BAD, GOOD, World, answer, calls

SOURCE_DIR = Path(bounded_module.__file__).parents[1]


def used(input_tokens: Any = 10, output_tokens: Any = 20, **cache: Any) -> TokenUsage:
    """A usage report. ``model_construct`` skips validation, as a faulty client could."""
    values = {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 0, **cache}
    return TokenUsage.model_construct(
        input_tokens=input_tokens, output_tokens=output_tokens, **values
    )


UNUSABLE = {
    "missing": None,
    "zero": used(0, 0),
    "no input at all": used(0, 5),
    "text": used("10"),
    "true": used(True),
    "fraction": used(10.0),
    "negative": used(-10, 50),
    "none": used(None),
    "negative cache": used(cache_read_input_tokens=-5),
    "another type": {"input_tokens": 10, "output_tokens": 20},
}


# --- The ledger alone ---------------------------------------------------------------------


class TestLedger:
    def test_a_new_ledger_proves_that_nothing_was_sent(self) -> None:
        ledger = TokenLedger()
        assert ledger.is_unused
        assert (ledger.state.usage.total_tokens, ledger.state.open_reserved_tokens) == (0, 0)

    def test_a_measured_request_replaces_its_reservation(self) -> None:
        ledger = TokenLedger()
        ledger.reserve(500)
        assert (ledger.is_unused, ledger.state.committed_tokens) == (False, 500)
        assert ledger.settle(used(1, 2, cache_read_input_tokens=3, cache_creation_input_tokens=4))
        assert (ledger.is_unused, ledger.state.committed_tokens) == (False, 10)
        ledger.reserve(100)
        assert ledger.settle(used(10, 20, cache_read_input_tokens=30))
        assert ledger.state.usage == TokenUsage(
            input_tokens=11,
            output_tokens=22,
            cache_read_input_tokens=33,
            cache_creation_input_tokens=4,
        )
        assert ledger.state.open_reserved_tokens == 0

    def test_input_that_came_only_from_a_cache_is_a_measurement(self) -> None:
        ledger = TokenLedger()
        ledger.reserve(500)
        assert ledger.settle(used(0, 20, cache_read_input_tokens=400))
        assert ledger.state.committed_tokens == 420

    def test_usage_above_the_reservation_is_never_cut(self) -> None:
        ledger = TokenLedger()
        ledger.reserve(1)
        assert ledger.settle(used(1_000_000, 2_000_000))
        assert ledger.state.usage.total_tokens == 3_000_000

    @pytest.mark.parametrize("report", UNUSABLE.values(), ids=UNUSABLE)
    def test_an_unusable_report_leaves_the_reservation_open(self, report: Any) -> None:
        ledger = TokenLedger()
        ledger.reserve(500)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # a warning could print what the provider sent
            assert not ledger.settle(report)
        assert (ledger.state.usage.total_tokens, ledger.state.open_reserved_tokens) == (0, 500)

    def test_an_unusable_report_that_shows_more_raises_the_reservation(self) -> None:
        ledger = TokenLedger()
        ledger.reserve(500)
        assert not ledger.settle(used(0, 900))
        assert (ledger.state.usage.total_tokens, ledger.state.open_reserved_tokens) == (0, 900)

    @pytest.mark.parametrize("tokens", [0, -1, True, 5.0, "5", None])
    def test_a_reservation_must_be_a_positive_number(self, tokens: Any) -> None:
        ledger = TokenLedger()
        with pytest.raises(LedgerError):
            ledger.reserve(tokens)
        assert ledger.is_unused

    def test_a_second_open_reservation_is_refused(self) -> None:
        ledger = TokenLedger()
        ledger.reserve(500)
        with pytest.raises(LedgerError):
            ledger.reserve(1)
        assert ledger.state.open_reserved_tokens == 500

    def test_settling_needs_a_reservation(self) -> None:
        ledger = TokenLedger()
        with pytest.raises(LedgerError):
            ledger.settle(used())
        assert ledger.is_unused

    @pytest.mark.parametrize(
        ("estimate", "planned"), [(0, 0), (1, 2), (10, 11), (11, 13), (1_000, 1_100)]
    )
    def test_the_margin_is_ten_percent_rounded_up(self, estimate: int, planned: int) -> None:
        assert with_input_margin(estimate) == planned


# --- In the agent loop --------------------------------------------------------------------


def test_only_the_loop_sends_paid_requests() -> None:
    """Every paid request must pass the ledger, so there may be only one place that sends one."""
    places = [
        path.relative_to(SOURCE_DIR).as_posix()
        for path in SOURCE_DIR.rglob("*.py")
        for line in path.read_text(encoding="utf-8").splitlines()
        if ".complete(" in line or "messages.create(" in line
    ]
    assert sorted(places) == ["agents/bounded.py", "llm/anthropic_client.py"]


class BrokenLedger(TokenLedger):
    """Fails in one method."""

    def __init__(self, method: str) -> None:
        super().__init__()
        self.method = method

    def reserve(self, tokens: int) -> None:
        if self.method == "reserve":
            raise LedgerError
        super().reserve(tokens)

    def settle(self, usage: TokenUsage | None) -> bool:
        if self.method == "settle":
            raise LedgerError
        return super().settle(usage)


class TestInTheLoop:
    def test_nothing_is_sent_if_reserving_fails(self) -> None:
        world, ledger = World([answer(GOOD)]), BrokenLedger("reserve")
        with pytest.raises(LedgerError):
            world.agent.run("idea", ledger)
        assert (world.requests, world.summary.model_requests, ledger.is_unused) == ((), 0, True)

    def test_a_failure_to_settle_ends_the_run_with_the_reservation(self) -> None:
        world, ledger = World([answer(BAD), answer(GOOD)]), BrokenLedger("settle")
        with pytest.raises(LedgerError):
            world.agent.run("idea", ledger)
        assert (len(world.requests), ledger.state.open_reserved_tokens) == (1, 8_011)

    def test_a_used_ledger_is_refused_before_anything_is_sent(self) -> None:
        world, ledger = World([answer(GOOD), answer(GOOD)]), TokenLedger()
        world.agent.run("idea", ledger)
        with pytest.raises(ValueError, match="new ledger"):
            world.agent.run("idea", ledger)
        assert len(world.requests) == 1

    def test_the_whole_request_is_reserved_before_it_is_sent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        world, ledger = World([answer(BAD), answer(GOOD)], counts=[1_000, 2_000]), TokenLedger()
        seen = []
        send = world.client.complete

        def complete(request: LLMRequest) -> LLMResponse:
            seen.append((ledger.state.usage.total_tokens, ledger.state.open_reserved_tokens))
            return send(request)

        monkeypatch.setattr(world.client, "complete", complete)
        world.agent.run("idea", ledger)
        assert seen == [(0, 1_100 + 8_000), (30, 2_200 + 8_000)]

    @pytest.mark.parametrize("report", UNUSABLE.values(), ids=UNUSABLE)
    def test_an_answer_without_usable_usage_ends_the_run(self, report: Any) -> None:
        response = answer(GOOD).model_copy(update={"usage": report, "request_id": "req_1"})
        world, ledger = World([response, answer(GOOD)]), TokenLedger()
        with pytest.raises(LLMResponseError) as caught:
            world.agent.run("idea", ledger)
        assert (caught.value.usage, caught.value.request_id) == (None, "req_1")
        assert (len(world.requests), ledger.state.open_reserved_tokens) == (1, 8_011)
        assert world.request_events[0].usage is None
        assert world.summary.unconfirmed_tokens == 8_011

    @pytest.mark.parametrize("report", UNUSABLE.values(), ids=UNUSABLE)
    def test_a_failure_without_usable_usage_keeps_its_error(self, report: Any) -> None:
        error = LLMRefusalError("Refused.", usage=report)
        world, ledger = World([error]), TokenLedger()
        with pytest.raises(LLMRefusalError) as caught:
            world.agent.run("idea", ledger)
        assert caught.value is error
        assert ledger.state.open_reserved_tokens == 8_011

    def test_underestimated_input_is_measured_and_limits_the_next_request(self) -> None:
        much_more = used(6_000, 100)  # counted as 1,000
        world = World(
            [answer(BAD, much_more), answer(GOOD)],
            counts=[1_000, 1_000],
            limits={"max_estimated_tokens": 10_000},
        )
        ledger = TokenLedger()
        world.agent.run("idea", ledger)
        assert ledger.state.usage.total_tokens == 6_130
        assert world.requests[1].max_tokens == 10_000 - 6_100 - 1_100

    def test_usage_far_above_the_budget_is_kept_and_nothing_more_is_sent(self) -> None:
        world = World(
            [answer(BAD, used(50_000, 3)), answer(GOOD)], limits={"max_estimated_tokens": 10_000}
        )
        ledger = TokenLedger()
        with pytest.raises(AgentLimitError) as caught:
            world.agent.run("idea", ledger)
        assert caught.value.limit is RunLimit.TOKENS
        assert (len(world.requests), len(world.client.count_requests)) == (1, 1)
        assert ledger.state.usage.total_tokens == 50_003  # above reservation and budget
        assert world.summary.budget_overrun_tokens == 40_003

    @pytest.mark.parametrize("field", ["cache_read_input_tokens", "cache_creation_input_tokens"])
    def test_cache_tokens_count_against_the_budget(self, field: str) -> None:
        usage = used(1, 1, **{field: 9_000})
        world = World([answer(BAD, usage)], limits={"max_estimated_tokens": 10_000})
        with pytest.raises(AgentLimitError):
            world.run()
        assert world.summary.usage.total_tokens == 9_002

    @pytest.mark.parametrize(
        ("script", "error"),
        [
            ([calls("a"), answer(BAD), answer(GOOD)], None),
            ([answer(BAD), answer(BAD)], AgentOutputError),
            ([calls("a"), LLMTimeoutError("Timed out.")], LLMTimeoutError),
        ],
        ids=["success", "invalid", "timeout"],
    )
    def test_summary_and_ledger_agree_even_if_the_observer_always_fails(
        self, script: Any, error: type[Exception] | None
    ) -> None:
        events: list[RunEvent] = []

        def broken(event: RunEvent) -> None:
            events.append(event)
            raise OSError("disk full")

        world, ledger = World(script, observer=broken), TokenLedger()
        if error is None:
            world.agent.run("idea", ledger)
        else:
            with pytest.raises(error):
                world.agent.run("idea", ledger)
        world.events = events
        assert world.summary.usage == ledger.state.usage
        assert world.summary.unconfirmed_tokens == ledger.state.open_reserved_tokens
        measured = len(script) - (error is LLMTimeoutError)
        assert ledger.state.usage.total_tokens == measured * 30

    def test_ctrl_c_in_the_observer_comes_after_the_usage_is_counted(self) -> None:
        def interrupted(event: RunEvent) -> None:
            raise KeyboardInterrupt

        ledger = TokenLedger()
        with pytest.raises(KeyboardInterrupt):
            World([answer(GOOD)], observer=interrupted).agent.run("idea", ledger)
        assert (ledger.state.usage.total_tokens, ledger.state.open_reserved_tokens) == (30, 0)


# --- Ctrl+C at every line -----------------------------------------------------------------

FILES = {bounded_module.__file__, ledger_module.__file__}


def run_interrupted_at(position: int) -> tuple[bool, World, TokenLedger, list[int]]:
    """A run of three requests that gets Ctrl+C before the given line. Is it still reached?"""
    script: list[LLMResponse | LLMError] = [
        calls("a"),
        answer(BAD),
        LLMRefusalError("Refused.", usage=used(7, 3)),
    ]
    world, ledger = World(script, counts=[100, 200, 300]), TokenLedger()
    sent: list[int] = []
    send = world.client.complete

    def complete(request: LLMRequest) -> LLMResponse:
        sent.append((30, 30, 10)[len(sent)])
        return send(request)

    world.client.complete = complete  # type: ignore[method-assign]
    lines = 0

    def trace(frame: FrameType, event: str, _: Any) -> Any:
        nonlocal lines
        if frame.f_code.co_filename not in FILES:
            return None
        if event == "line":
            lines += 1
            if lines == position:
                sys.settrace(None)
                raise KeyboardInterrupt
        return trace

    before = sys.gettrace()  # a coverage tool may use it
    sys.settrace(trace)
    try:
        world.agent.run("idea", ledger)
    except KeyboardInterrupt:
        return True, world, ledger, sent
    except LLMRefusalError:
        return False, world, ledger, sent
    finally:
        sys.settrace(before)
    raise AssertionError("the run can't succeed")


def test_ctrl_c_at_any_line_never_loses_tokens() -> None:
    position, open_and_closed = 0, set()
    while True:
        position += 1
        interrupted, _, ledger, sent = run_interrupted_at(position)
        state = ledger.state
        assert state.committed_tokens >= sum(sent), position
        if sent:
            assert not ledger.is_unused, position  # never a proof of zero
        # Every finished request is measured exactly. Only the last one can be a reservation.
        assert state.usage.total_tokens in (sum(sent), sum(sent[:-1])), position
        open_and_closed.add(state.open_reserved_tokens > 0)
        if not interrupted:
            break
    assert position > 200  # it really went through the whole run
    assert open_and_closed == {True, False}
    assert (sum(sent), state.usage.total_tokens, state.open_reserved_tokens) == (70, 70, 0)
