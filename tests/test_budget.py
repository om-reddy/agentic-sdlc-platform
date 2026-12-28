"""Tests for the token budget and charge rules (ADR-0011, section 7; ADR-0012, section 3)."""

import sqlite3
from itertools import product
from typing import Any

import pytest
from pydantic import ValidationError

from agentic_sdlc.domain.budget import (
    TokenCounts,
    UsageReport,
    determine_charge,
    failure_after_stop,
    refusal_reason,
    tokens_left,
)
from agentic_sdlc.domain.models import (
    AgentRole,
    AttemptTrigger,
    ChargeBasis,
    RunFailureReason,
    Stage,
    StageExecution,
    StageStatus,
)
from factories import (
    KILLED,
    SUCCEEDED,
    TIMED_OUT,
    make_live_attempt,
    make_live_feature_request,
    make_live_run,
    make_run_detail,
)

ALLOWANCE = 100_000
MEASURED, CONSERVATIVE = ChargeBasis.MEASURED, ChargeBasis.CONSERVATIVE
CATEGORIES = tuple(TokenCounts.model_fields)


def counts(*numbers: int) -> TokenCounts:
    """Input, output, cache read and cache creation tokens. Those left out are 0."""
    padded = (*numbers, 0, 0, 0, 0)[:4]
    return TokenCounts(**dict(zip(CATEGORIES, padded, strict=True)))


def running(stored: TokenCounts | None = None, **changes: Any) -> StageExecution:
    """A running attempt with this usage already stored."""
    return make_live_attempt(**{**(stored or counts()).model_dump(), **changes})


def report(usage: TokenCounts | None, open_reserved: int | None) -> UsageReport:
    return UsageReport(usage=usage, open_reserved_tokens=open_reserved)


class TestReport:
    def test_unknown_must_be_stated(self) -> None:
        with pytest.raises(ValidationError, match="usage"):
            UsageReport.model_validate({"open_reserved_tokens": 0})
        with pytest.raises(ValidationError, match="open_reserved_tokens"):
            UsageReport.model_validate({"usage": None})

    @pytest.mark.parametrize("category", CATEGORIES)
    def test_no_category_can_be_left_out(self, category: str) -> None:
        numbers = dict.fromkeys(CATEGORIES, 1)
        del numbers[category]
        with pytest.raises(ValidationError, match=category):
            TokenCounts.model_validate(numbers)

    @pytest.mark.parametrize("value", [-1, 1.0, "1", True], ids=repr)
    def test_only_whole_numbers_from_zero_are_accepted(self, value: object) -> None:
        with pytest.raises(ValidationError):
            TokenCounts.model_validate({**dict.fromkeys(CATEGORIES, 0), "input_tokens": value})
        with pytest.raises(ValidationError):
            UsageReport.model_validate({"usage": None, "open_reserved_tokens": value})

    def test_total_counts_every_category(self) -> None:
        assert counts(1, 20, 300, 4_000).total == 4_321


class TestCharge:
    @pytest.mark.parametrize(
        ("stored", "usage", "open_reserved", "charged", "basis", "stored_open"),
        [
            # Reliable reports: exactly what is known, whatever the allowance was
            pytest.param(counts(), counts(1_000, 500), 0, 1_500, MEASURED, 0, id="measured"),
            pytest.param(counts(), counts(), 0, 0, MEASURED, 0, id="known-to-be-zero"),
            pytest.param(
                counts(700), counts(700), 0, 700, MEASURED, 0, id="nothing-new-since-stored"
            ),
            pytest.param(
                counts(), counts(1, 20, 300, 4_000), 0, 4_321, MEASURED, 0, id="cache-tokens-count"
            ),
            pytest.param(
                counts(), counts(90_000, 30_000), 0, 120_000, MEASURED, 0, id="measured-overrun"
            ),
            pytest.param(
                counts(), counts(1_000, 500), 9_000, 10_500, CONSERVATIVE, 9_000, id="timeout"
            ),
            pytest.param(
                counts(), counts(1_000, 500), 1, 1_501, CONSERVATIVE, 1, id="one-open-token"
            ),
            pytest.param(
                counts(), counts(95_000), 9_000, 104_000, CONSERVATIVE, 9_000, id="overrun-and-open"
            ),
            # Totals lost
            pytest.param(counts(), None, None, ALLOWANCE, CONSERVATIVE, None, id="killed"),
            pytest.param(
                counts(1_500), None, None, ALLOWANCE, CONSERVATIVE, None, id="killed-with-usage"
            ),
            pytest.param(
                counts(99_999), None, None, ALLOWANCE, CONSERVATIVE, None, id="just-below-allowance"
            ),
            pytest.param(
                counts(100_001), None, None, 100_001, CONSERVATIVE, None, id="just-above-allowance"
            ),
            # One part known: it still counts
            pytest.param(
                counts(95_000), None, 9_000, 104_000, CONSERVATIVE, 9_000, id="only-open-known"
            ),
            pytest.param(counts(5), None, 0, ALLOWANCE, CONSERVATIVE, 0, id="only-none-open-known"),
            pytest.param(
                counts(), counts(1_500), None, ALLOWANCE, CONSERVATIVE, None, id="open-unknown"
            ),
            pytest.param(
                counts(), counts(100_500), None, 100_500, CONSERVATIVE, None, id="overrun-unknown"
            ),
            # The report contradicts stored usage
            pytest.param(
                counts(700), counts(699), 0, ALLOWANCE, CONSERVATIVE, None, id="usage-dropped"
            ),
            pytest.param(
                counts(60_000),
                counts(50_000, 45_000),
                9_000,
                114_000,  # 60,000 + 45,000 + 9,000: the highest of each category
                CONSERVATIVE,
                9_000,
                id="usage-dropped-and-open",
            ),
        ],
    )
    def test_each_case(
        self,
        stored: TokenCounts,
        usage: TokenCounts | None,
        open_reserved: int | None,
        charged: int,
        basis: ChargeBasis,
        stored_open: int | None,
    ) -> None:
        charge = determine_charge(running(stored), report(usage, open_reserved))
        assert (charge.charged_tokens, charge.basis) == (charged, basis)
        assert charge.open_reserved_tokens == stored_open

    @pytest.mark.parametrize("dropped", CATEGORIES)
    def test_a_drop_in_one_category_is_not_hidden_by_a_higher_total(self, dropped: str) -> None:
        stored = counts(100, 100, 100, 100)
        reported = stored.model_dump()
        reported = {name: number + 1_000 for name, number in reported.items()} | {dropped: 99}
        charge = determine_charge(running(stored), report(TokenCounts(**reported), 0))
        assert charge.basis is CONSERVATIVE
        assert charge.charged_tokens == ALLOWANCE
        assert charge.usage == TokenCounts(**{**reported, dropped: 100})

    def test_unknown_open_reservations_are_not_treated_as_none(self) -> None:
        usage = counts(1_500)
        known = determine_charge(running(), report(usage, 0))
        unknown = determine_charge(running(), report(usage, None))
        assert (known.charged_tokens, known.open_reserved_tokens) == (1_500, 0)
        assert (unknown.charged_tokens, unknown.open_reserved_tokens) == (ALLOWANCE, None)

    def test_after_a_crash_only_stored_usage_is_known(self) -> None:
        # The process had 9,000 tokens reserved, but only its measured usage was ever stored.
        # The attempt has no trace of them, so the allowance has to cover them.
        attempt = running(counts(1_000, 500))
        assert attempt.open_reserved_tokens is None
        charge = determine_charge(attempt, report(None, None))
        assert charge.usage == counts(1_000, 500)
        assert charge.open_reserved_tokens is None
        assert charge.charged_tokens == ALLOWANCE >= 1_500 + 9_000

    def test_a_simulated_attempt_is_refused(self) -> None:
        with pytest.raises(ValueError, match="only a live attempt"):
            determine_charge(make_run_detail().stages[0], report(counts(), 0))


def test_every_combination_keeps_what_is_known_and_can_be_stored(
    live_conn: sqlite3.Connection,
) -> None:
    """2,176 combinations, checked against properties and the real tables and triggers."""
    for table, record in (
        ("feature_requests", make_live_feature_request()),
        ("workflow_runs", make_live_run()),
    ):
        _insert(live_conn, table, record.model_dump(mode="json"))
    live_conn.commit()

    usages = [counts(*numbers) for numbers in product((0, 40), repeat=4)]
    checked = 0
    for stored, usage, open_reserved, allowance in product(
        usages, [None, *usages], (None, 0, 7, 90), (50, 130)
    ):
        attempt = running(stored, allowance_tokens=allowance)
        given = report(usage, open_reserved)
        charge = determine_charge(attempt, given)

        for source in (stored, usage or stored):
            for name in CATEGORIES:
                assert getattr(charge.usage, name) >= getattr(source, name)
        assert charge.charged_tokens >= charge.usage.total + (open_reserved or 0)
        if usage is None or open_reserved is None:
            assert charge.charged_tokens >= allowance
        if open_reserved:
            assert charge.open_reserved_tokens == open_reserved
        if open_reserved is None:
            assert charge.open_reserved_tokens is None

        # The model accepts the ended attempt, and the same report gives the same charge again.
        ended = StageExecution.model_validate(
            {
                **attempt.model_dump(),
                **KILLED,
                **charge.usage.model_dump(),
                "open_reserved_tokens": charge.open_reserved_tokens,
                "charged_tokens": charge.charged_tokens,
                "charge_basis": charge.basis,
            }
        )
        assert determine_charge(ended, given) == charge

        # So does the database, when the running attempt is changed into the ended one.
        _insert(live_conn, "stage_executions", attempt.model_dump(mode="json"))
        row = ended.model_dump(mode="json")
        assignments = ", ".join(f"{column} = ?" for column in row)
        live_conn.execute(f"UPDATE stage_executions SET {assignments}", tuple(row.values()))
        live_conn.rollback()
        checked += 1
    assert checked == 2_176


def _insert(conn: sqlite3.Connection, table: str, row: dict[str, Any]) -> None:
    # Table and column names come from this file and the models, never from input.
    marks = ", ".join("?" for _ in row)
    conn.execute(f"INSERT INTO {table} ({', '.join(row)}) VALUES ({marks})", tuple(row.values()))


def charged(tokens: int, **changes: Any) -> StageExecution:
    """A succeeded attempt with this measured charge."""
    usage = {"input_tokens": tokens, "output_tokens": 0, "charged_tokens": tokens}
    return make_live_attempt(**{**SUCCEEDED, **usage, **changes})


def failed(tokens: int, **changes: Any) -> StageExecution:
    """A failed attempt with this measured charge."""
    return charged(tokens, **{"status": StageStatus.FAILED, "error_code": "x", **changes})


def retry(number: int, **changes: Any) -> StageExecution:
    """A failed attempt with this number."""
    trigger = AttemptTrigger.FIRST if number == 1 else AttemptTrigger.RECOVERY
    return failed(1, **{"attempt": number, "trigger_kind": trigger, **changes})


INTAKE = charged(
    0,
    id="att_intake",
    stage=Stage.INTAKE,
    agent_role=AgentRole.ORCHESTRATOR,
    allowance_tokens=0,
    workspace_id=None,
    prompt_version=None,
    model=None,
)


class TestTokensLeft:
    def test_a_new_run_has_its_whole_budget(self) -> None:
        assert tokens_left(make_live_run(), []) == 200_000
        assert tokens_left(make_live_run(), [INTAKE]) == 200_000

    def test_ended_attempts_count_with_their_charge(self) -> None:
        measured = make_live_attempt(**SUCCEEDED)  # 1,500
        timed_out = make_live_attempt(**TIMED_OUT)  # 10,500
        killed = make_live_attempt(**KILLED)  # 100,000
        assert tokens_left(make_live_run(), [measured, timed_out, killed]) == 88_000

    def test_a_running_attempt_counts_with_its_whole_allowance(self) -> None:
        assert tokens_left(make_live_run(), [running(counts(1_500))]) == 100_000

    def test_a_running_attempt_above_its_allowance_counts_with_its_usage(self) -> None:
        assert tokens_left(make_live_run(), [running(counts(100_001))]) == 99_999

    def test_an_overrun_never_gives_a_negative_budget(self) -> None:
        assert tokens_left(make_live_run(), [charged(200_000)]) == 0
        assert tokens_left(make_live_run(), [charged(200_001)]) == 0

    def test_the_runs_own_totals_are_ignored(self) -> None:
        # The summary is wrong in both directions here. Only the attempts may decide.
        attempts = [charged(150_000)]
        too_high = make_live_run(input_tokens=999_999, output_tokens=999_999)
        assert tokens_left(too_high, attempts) == tokens_left(make_live_run(), attempts) == 50_000


class TestRefusalReason:
    @pytest.mark.parametrize(
        ("used", "expected"),
        [
            (197_999, None),
            (198_000, None),  # exactly the minimum is left
            (198_001, RunFailureReason.BUDGET_EXHAUSTED),
            (250_000, RunFailureReason.BUDGET_EXHAUSTED),
        ],
    )
    def test_the_minimum_output_must_be_left(
        self, used: int, expected: RunFailureReason | None
    ) -> None:
        assert refusal_reason(make_live_run(), [charged(used)], Stage.DESIGN) is expected

    @pytest.mark.parametrize(
        ("attempts", "expected"),
        [(0, None), (2, None), (3, RunFailureReason.ATTEMPTS_EXHAUSTED)],
    )
    def test_the_attempt_limit(self, attempts: int, expected: RunFailureReason | None) -> None:
        used = [make_live_attempt(**TIMED_OUT) for _ in range(attempts)]
        assert refusal_reason(make_live_run(), used, Stage.REQUIREMENTS) is expected

    @pytest.mark.parametrize("ending", [{}, SUCCEEDED, TIMED_OUT, KILLED])
    def test_an_attempt_counts_in_every_state(self, ending: dict[str, Any]) -> None:
        run = make_live_run(max_attempts_per_step=1)
        reason = refusal_reason(run, [make_live_attempt(**ending)], Stage.REQUIREMENTS)
        assert reason is RunFailureReason.ATTEMPTS_EXHAUSTED

    def test_attempts_are_counted_for_each_stage(self) -> None:
        used = [make_live_attempt(**TIMED_OUT) for _ in range(3)]
        assert refusal_reason(make_live_run(), [INTAKE, *used], Stage.DESIGN) is None

    def test_the_attempt_limit_is_named_first_if_both_are_reached(self) -> None:
        used = [make_live_attempt(**KILLED) for _ in range(3)]
        reason = refusal_reason(make_live_run(), used, Stage.REQUIREMENTS)
        assert reason is RunFailureReason.ATTEMPTS_EXHAUSTED


class TestFailureAfterStop:
    @pytest.mark.parametrize(
        ("allowance", "token_limit_reached", "expected"),
        [
            (100_000, True, RunFailureReason.BUDGET_EXHAUSTED),  # it had everything that was left
            (100_000, False, None),  # it stopped for another reason
            (99_999, True, None),  # another attempt could have more
        ],
    )
    def test_the_token_limit_counts_only_after_everything_that_was_left(
        self, allowance: int, token_limit_reached: bool, expected: RunFailureReason | None
    ) -> None:
        run = make_live_run(token_budget=150_000)
        earlier = [charged(50_000, id="att_0", stage=Stage.DESIGN)]
        stopped = failed(10_000, allowance_tokens=allowance)
        reason = failure_after_stop(run, earlier, stopped, token_limit_reached=token_limit_reached)
        assert reason is expected

    def test_the_stopped_attempt_counts_towards_the_limits(self) -> None:
        run = make_live_run(max_attempts_per_step=1)
        reason = failure_after_stop(run, [], failed(10), token_limit_reached=True)
        assert reason is RunFailureReason.ATTEMPTS_EXHAUSTED

    def test_a_missing_allowance_is_refused(self) -> None:
        broken = failed(10).model_copy(update={"allowance_tokens": None})
        with pytest.raises(ValueError, match="must have allowance_tokens"):
            failure_after_stop(make_live_run(), [], broken, token_limit_reached=True)

    @pytest.mark.parametrize("attempt", [make_live_attempt(), charged(10)])
    def test_an_attempt_that_was_not_stopped_is_refused(self, attempt: StageExecution) -> None:
        with pytest.raises(ValueError, match="was not stopped"):
            failure_after_stop(make_live_run(), [], attempt, token_limit_reached=False)

    def test_a_missing_charge_is_refused(self) -> None:
        broken = failed(10).model_copy(update={"charged_tokens": None})
        with pytest.raises(ValueError, match="must have charged_tokens"):
            failure_after_stop(make_live_run(), [], broken, token_limit_reached=False)

    def test_the_stopped_attempt_must_not_be_counted_twice(self) -> None:
        stopped = failed(10)
        with pytest.raises(ValueError, match="among the earlier"):
            failure_after_stop(make_live_run(), [stopped], stopped, token_limit_reached=False)

    @pytest.mark.parametrize("numbers", [[], [1], [2], [1, 1], [1, 2, 3]])
    def test_an_incomplete_history_of_the_step_is_refused(self, numbers: list[int]) -> None:
        earlier = [retry(number, id=f"old_{i}") for i, number in enumerate(numbers)]
        run = make_live_run(max_attempts_per_step=9)
        with pytest.raises(ValueError, match="not complete"):
            failure_after_stop(run, earlier, retry(3), token_limit_reached=False)
        assert (
            failure_after_stop(
                run,
                [retry(2, id="old_2"), INTAKE, retry(1, id="old_1")],  # in any order
                retry(3),
                token_limit_reached=False,
            )
            is None
        )


class TestWrongRecordsAreRefused:
    def test_a_simulated_run_has_no_budget(self) -> None:
        run = make_run_detail().run
        with pytest.raises(ValueError, match="only a live run"):
            tokens_left(run, [])
        with pytest.raises(ValueError, match="only a live run"):
            refusal_reason(run, [], Stage.DESIGN)

    def test_attempts_of_another_run_are_refused(self) -> None:
        other = make_live_attempt(run_id="run_other", status=StageStatus.RUNNING)
        with pytest.raises(ValueError, match="belong to the run"):
            tokens_left(make_live_run(), [other])

    def test_simulated_attempts_are_refused(self) -> None:
        simulated = make_run_detail("run_live").stages[0]
        with pytest.raises(ValueError, match="must be live"):
            refusal_reason(make_live_run(), [simulated], Stage.DESIGN)


class TestMissingNumbersAreNeverZero:
    """``model_copy`` skips validation, so it can build a live record that the models forbid."""

    @pytest.mark.parametrize("name", [*CATEGORIES, "allowance_tokens"])
    def test_a_running_attempt_without_a_required_number(self, name: str) -> None:
        broken = running(counts(1, 2, 3, 4)).model_copy(update={name: None})
        with pytest.raises(ValueError, match=f"must have {name}"):
            determine_charge(broken, report(counts(10, 20, 30, 40), 0))
        with pytest.raises(ValueError, match=f"must have {name}"):
            tokens_left(make_live_run(), [broken])

    @pytest.mark.parametrize("ending", [SUCCEEDED, TIMED_OUT, KILLED])
    def test_an_ended_attempt_without_a_charge(self, ending: dict[str, Any]) -> None:
        broken = make_live_attempt(**ending).model_copy(update={"charged_tokens": None})
        with pytest.raises(ValueError, match="must have charged_tokens"):
            tokens_left(make_live_run(), [broken])

    @pytest.mark.parametrize("name", ["token_budget", "max_attempts_per_step", "min_output_tokens"])
    def test_a_run_without_a_limit(self, name: str) -> None:
        broken = make_live_run().model_copy(update={name: None})
        with pytest.raises(ValueError, match=f"must have {name}"):
            refusal_reason(broken, [], Stage.DESIGN)


def test_an_equal_charge_does_not_identify_the_operation() -> None:
    # Two different operations can have the same charge, so it can't prove which one was saved.
    failed = make_live_attempt(**{**TIMED_OUT, "charged_tokens": ALLOWANCE})
    other = make_live_attempt(**KILLED)
    assert failed != other
    lost = report(None, None)
    assert (
        determine_charge(failed, lost).charged_tokens
        == determine_charge(other, lost).charged_tokens
    )
