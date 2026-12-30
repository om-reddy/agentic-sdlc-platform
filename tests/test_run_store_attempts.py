"""Tests for starting attempts, recording usage and stopping attempts with the run store."""

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from agentic_sdlc.domain.models import (
    AgentRole,
    AttemptTrigger,
    ChargeBasis,
    RunDetail,
    RunFailureReason,
    RunStatus,
    Stage,
    StageExecution,
    StageStatus,
    WorkflowRun,
)
from agentic_sdlc.storage import run_store
from agentic_sdlc.storage.run_store import (
    NotSavedError,
    RunNotFoundError,
    RunStore,
    StateConflictError,
)
from agentic_sdlc.storage.schema import DatabaseKind, open_database
from factories import T0, make_counts, make_new_attempt, make_new_run, make_stop
from test_run_store import content, run_sql


class Clock:
    """Moves one second forward with each reading, and can be set back."""

    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def path(tmp_path: Path) -> Path:
    file = tmp_path / "live.sqlite3"
    open_database(file, DatabaseKind.LIVE).close()
    return file


@pytest.fixture
def store(path: Path, clock: Clock) -> RunStore:
    """A store with a new run, so only its requirements step is left."""
    created = RunStore(path, clock=clock, wait_seconds=0.05)
    created.create_run(make_new_run())
    return created


def read(store: RunStore) -> RunDetail:
    detail = store.get_run("run_live")
    assert detail is not None
    return detail


def start(store: RunStore, number: int = 1, **overrides: Any) -> StageExecution:
    result = store.start_attempt(make_new_attempt(number, **overrides))
    assert result.attempt is not None
    return result.attempt


def spend(store: RunStore, number: int, tokens: int, **overrides: Any) -> WorkflowRun:
    """Start an attempt and stop it with exactly this measured usage."""
    start(store, number, **overrides)
    return store.stop_attempt(make_stop(number, usage=make_counts(tokens), open_reserved=0))


class TestStart:
    def test_it_saves_a_running_attempt_with_its_allowance(self, store: RunStore) -> None:
        result = store.start_attempt(make_new_attempt())
        detail = read(store)
        assert result.run == detail.run
        assert result.attempt == detail.stages[-1]
        assert detail.run.status is RunStatus.RUNNING
        assert detail.run.updated_at == result.attempt.started_at

        attempt = result.attempt
        assert (attempt.stage, attempt.status) == (Stage.REQUIREMENTS, StageStatus.RUNNING)
        assert (attempt.attempt, attempt.trigger_kind) == (1, AttemptTrigger.FIRST)
        assert attempt.agent_role is AgentRole.REQUIREMENTS
        assert attempt.workspace_id == make_new_attempt().workspace_id
        assert attempt.prompt_version == "requirements-test"
        assert attempt.allowance_tokens == 100_000
        assert (attempt.measured_tokens, attempt.charged_tokens) == (0, None)

    def test_the_next_attempt_is_a_recovery_and_continues_the_run(self, store: RunStore) -> None:
        assert spend(store, 1, 10).status is RunStatus.PAUSED
        result = store.start_attempt(make_new_attempt(2))
        assert result.run.status is RunStatus.RUNNING
        assert result.attempt is not None
        assert result.attempt.trigger_kind is AttemptTrigger.RECOVERY

    def test_the_allowance_is_never_more_than_what_is_left(self, store: RunStore) -> None:
        spend(store, 1, 150_000)
        assert start(store, 2).allowance_tokens == 50_000

    def test_exactly_the_minimum_left_is_enough(self, store: RunStore) -> None:
        spend(store, 1, 198_000)
        assert start(store, 2).allowance_tokens == 2_000

    def test_the_runs_own_totals_are_never_used(self, path: Path, store: RunStore) -> None:
        spend(store, 1, 10)
        run_sql(path, "UPDATE workflow_runs SET input_tokens = 199999, output_tokens = 199999")
        assert start(store, 2).allowance_tokens == 100_000


class TestStartAtALimit:
    """The limits are checked again inside Start, whatever the run's status says."""

    @staticmethod
    def end_with_sql(path: Path, number: int, charge: int) -> None:
        # Stop would already fail the run, so the state is created without it.
        run_sql(
            path,
            "UPDATE stage_executions SET status = 'failed', error_code = 'x', "
            "finished_at = started_at, charged_tokens = ?, charge_basis = 'conservative', "
            "open_reserved_tokens = 0 WHERE id = ?",
            charge,
            f"att_{number}",
        )

    def test_too_little_budget_fails_the_run_and_starts_nothing(
        self, path: Path, store: RunStore
    ) -> None:
        start(store)
        self.end_with_sql(path, 1, 198_001)  # one token less than the minimum is left
        result = store.start_attempt(make_new_attempt(2))
        assert result.attempt is None
        assert result.run.status is RunStatus.FAILED
        assert result.run.failure_reason is RunFailureReason.BUDGET_EXHAUSTED
        assert result.run.finished_at == result.run.updated_at
        assert read(store).run == result.run
        assert len(read(store).stages) == 2

    def test_too_many_attempts_fail_the_run(self, path: Path, store: RunStore) -> None:
        for number in (1, 2, 3):
            start(store, number)
            self.end_with_sql(path, number, 0)
        result = store.start_attempt(make_new_attempt(4))
        assert result.attempt is None
        assert result.run.failure_reason is RunFailureReason.ATTEMPTS_EXHAUSTED

    def test_a_repeated_call_is_refused(self, path: Path, store: RunStore) -> None:
        start(store)
        self.end_with_sql(path, 1, 200_000)
        store.start_attempt(make_new_attempt(2))
        with pytest.raises(StateConflictError, match="run is failed"):
            store.start_attempt(make_new_attempt(2))


class TestStartIsRefused:
    def refuse(
        self, path: Path, store: RunStore, error: type[Exception], match: str, **change: Any
    ) -> None:
        before = content(path)
        with pytest.raises(error, match=match):
            store.start_attempt(make_new_attempt(**change))
        assert content(path) == before

    def test_an_unknown_run(self, path: Path, store: RunStore) -> None:
        self.refuse(path, store, RunNotFoundError, "no such run", run_id="nope")

    def test_a_repeated_call(self, path: Path, store: RunStore) -> None:
        start(store)
        self.refuse(path, store, StateConflictError, "already started")
        store.stop_attempt(make_stop())
        self.refuse(path, store, StateConflictError, "already started")

    def test_while_another_attempt_is_running(self, path: Path, store: RunStore) -> None:
        start(store)
        self.refuse(path, store, StateConflictError, "still running", number=2)

    @pytest.mark.parametrize("number", [1, 3])
    def test_a_number_that_is_not_the_next_one(
        self, path: Path, store: RunStore, number: int
    ) -> None:
        spend(store, 1, 10)
        change = {"number": number, "attempt_id": "new", "workspace_id": "f" * 32}
        self.refuse(path, store, StateConflictError, "is number 2", **change)

    @pytest.mark.parametrize("number", [1, 2])
    def test_a_step_that_has_succeeded(self, path: Path, store: RunStore, number: int) -> None:
        self.refuse(path, store, StateConflictError, "succeeded", number=number, stage=Stage.INTAKE)

    def test_a_finished_run(self, path: Path, store: RunStore) -> None:
        assert spend(store, 1, 200_000).status is RunStatus.FAILED
        self.refuse(path, store, StateConflictError, "run is failed", number=2)

    def test_an_agent_limit_below_the_minimum(self, path: Path, store: RunStore) -> None:
        # A wrong setting must not use up the run.
        self.refuse(path, store, ValueError, "agent_token_limit", agent_token_limit=1_999)
        assert start(store, agent_token_limit=2_000).allowance_tokens == 2_000

    @pytest.mark.parametrize("used", ["attempt_id", "workspace_id"])
    def test_an_id_that_belongs_to_another_run(
        self, path: Path, store: RunStore, used: str
    ) -> None:
        start(store)
        other = {"run_id": "r2", "feature_request_id": "f2", "intake_attempt_id": "a2"}
        store.create_run(make_new_run(**other))
        change = {"run_id": "r2", "attempt_id": "new", "workspace_id": "f" * 32}
        del change[used]
        self.refuse(path, store, NotSavedError, "nothing was saved", **change)

    @pytest.mark.parametrize(
        "change",
        [
            {"agent_role": AgentRole.ORCHESTRATOR},
            {"workspace_id": "../escape"},
            {"attempt": 0},
            {"agent_token_limit": 0},
            {"trigger_kind": "rework"},
        ],
        ids=str,
    )
    def test_invalid_input(self, change: dict[str, Any]) -> None:
        with pytest.raises(ValidationError):
            make_new_attempt(**change)


class TestRecordUsage:
    def test_it_saves_the_total_and_updates_the_run(self, store: RunStore) -> None:
        spend(store, 1, 1_000)
        start(store, 2)
        store.record_usage("att_2", make_counts(1, 2, 4, 8))
        store.record_usage("att_2", make_counts(10, 20, 40, 80))  # the new total, not an addition
        detail = read(store)
        attempt = detail.stages[-1]
        assert attempt.measured_tokens == 150
        assert (attempt.status, attempt.charged_tokens) == (StageStatus.RUNNING, None)
        # Cached tokens are input too. The first attempt counts as well.
        assert (detail.run.input_tokens, detail.run.output_tokens) == (1_130, 20)
        assert detail.run.status is RunStatus.RUNNING

    def test_the_same_usage_again_writes_nothing(self, path: Path, store: RunStore) -> None:
        start(store)
        store.record_usage("att_1", make_counts(10, 20))
        before = content(path)
        store.record_usage("att_1", make_counts(10, 20))
        assert content(path) == before

    def test_wrong_totals_of_the_run_are_corrected(self, path: Path, store: RunStore) -> None:
        start(store)
        store.record_usage("att_1", make_counts(10, 20))
        run_sql(path, "UPDATE workflow_runs SET input_tokens = 999")
        store.record_usage("att_1", make_counts(10, 20))
        assert read(store).run.input_tokens == 10

    @pytest.mark.parametrize("category", range(4))
    def test_a_drop_in_one_category_is_refused(
        self, path: Path, store: RunStore, category: int
    ) -> None:
        start(store)
        store.record_usage("att_1", make_counts(10, 10, 10, 10))
        before = content(path)
        lower = [1_000] * 4  # the total rises, but one category drops
        lower[category] = 9
        with pytest.raises(StateConflictError, match="lower"):
            store.record_usage("att_1", make_counts(*lower))
        assert content(path) == before

    def test_an_ended_attempt_is_refused(self, path: Path, store: RunStore) -> None:
        spend(store, 1, 10)
        before = content(path)
        for tokens in (10, 11):  # also the same number again
            with pytest.raises(StateConflictError, match="ended"):
                store.record_usage("att_1", make_counts(tokens))
        assert content(path) == before

    def test_an_unknown_attempt_is_refused(self, store: RunStore) -> None:
        with pytest.raises(RunNotFoundError):
            store.record_usage("nope", make_counts())


class TestStop:
    def test_measured_usage_is_charged_and_the_run_is_paused(self, store: RunStore) -> None:
        start(store)
        usage = make_counts(10, 20, 40, 80)
        run = store.stop_attempt(make_stop(usage=usage, open_reserved=0, model="test-model"))
        detail = read(store)
        assert detail.run == run
        assert (run.status, run.failure_reason, run.finished_at) == (RunStatus.PAUSED, None, None)
        assert (run.input_tokens, run.output_tokens) == (130, 20)
        attempt = detail.stages[-1]
        assert (attempt.status, attempt.error_code) == (StageStatus.FAILED, "timeout")
        assert attempt.model == "test-model"
        assert (attempt.charged_tokens, attempt.charge_basis) == (150, ChargeBasis.MEASURED)
        assert attempt.finished_at == run.updated_at

    @pytest.mark.parametrize(
        ("usage", "open_reserved", "charge"),
        [
            (make_counts(1_500), 9_000, 10_500),
            (None, None, 100_000),
            (None, 9_000, 100_000),
            (make_counts(1_500), None, 100_000),
            (make_counts(500), 0, 100_000),  # below the recorded usage, so not reliable
            (make_counts(120_000), None, 120_000),
        ],
    )
    def test_everything_else_is_charged_conservatively(
        self, store: RunStore, usage: Any, open_reserved: int | None, charge: int
    ) -> None:
        start(store)
        store.record_usage("att_1", make_counts(1_000))
        store.stop_attempt(make_stop(usage=usage, open_reserved=open_reserved))
        attempt = read(store).stages[-1]
        assert (attempt.charged_tokens, attempt.charge_basis) == (charge, ChargeBasis.CONSERVATIVE)
        assert attempt.measured_tokens >= 1_000  # known usage never disappears

    def test_an_interrupted_attempt(self, store: RunStore) -> None:
        start(store)
        store.stop_attempt(make_stop(status="interrupted", error_code="interrupted"))
        assert read(store).stages[-1].status is StageStatus.INTERRUPTED

    def test_an_unknown_attempt_is_refused(self, store: RunStore) -> None:
        with pytest.raises(RunNotFoundError):
            store.stop_attempt(make_stop())

    @pytest.mark.parametrize(
        "change", [{"status": "succeeded"}, {"error_code": None}, {"error_code": "Free text"}]
    )
    def test_invalid_input(self, change: dict[str, Any]) -> None:
        with pytest.raises(ValidationError):
            make_stop(**change)


class TestRunAfterStop:
    def test_no_attempt_left(self, store: RunStore) -> None:
        assert spend(store, 1, 1).status is RunStatus.PAUSED
        assert spend(store, 2, 1).status is RunStatus.PAUSED
        run = spend(store, 3, 1)
        assert run.status is RunStatus.FAILED
        assert run.failure_reason is RunFailureReason.ATTEMPTS_EXHAUSTED
        assert run.finished_at == run.updated_at

    @pytest.mark.parametrize(
        ("used", "status"), [(198_000, RunStatus.PAUSED), (198_001, RunStatus.FAILED)]
    )
    def test_the_budget_boundary(self, store: RunStore, used: int, status: RunStatus) -> None:
        run = spend(store, 1, used)
        assert run.status is status
        failed = status is RunStatus.FAILED
        assert run.failure_reason is (RunFailureReason.BUDGET_EXHAUSTED if failed else None)

    @pytest.mark.parametrize(
        ("agent_limit", "status"),
        [(49_999, RunStatus.PAUSED), (50_000, RunStatus.FAILED), (90_000, RunStatus.FAILED)],
    )
    def test_the_token_limit_after_everything_that_was_left(
        self, store: RunStore, agent_limit: int, status: RunStatus
    ) -> None:
        # The attempt stops early, so enough for another one seems to be left. But another one
        # couldn't have more, unless this one was limited by the agent's own setting.
        spend(store, 1, 150_000)
        start(store, 2, agent_token_limit=agent_limit)
        stop = make_stop(2, usage=make_counts(30_000), open_reserved=0, token_limit_reached=True)
        run = store.stop_attempt(stop)
        assert run.status is status
        assert store.stop_attempt(stop) == run  # recognized as the same stop

    def test_the_same_usage_without_reaching_the_limit_only_pauses(self, store: RunStore) -> None:
        spend(store, 1, 150_000)
        assert spend(store, 2, 30_000).status is RunStatus.PAUSED


class TestStopAgain:
    STOP = make_stop(usage=make_counts(1_000), open_reserved=500, model="m")

    @pytest.fixture
    def stopped(self, store: RunStore) -> RunStore:
        start(store)
        store.record_usage("att_1", make_counts(900))
        store.stop_attempt(self.STOP)
        return store

    def test_the_same_input_changes_nothing(self, path: Path, stopped: RunStore) -> None:
        before = content(path)
        assert stopped.stop_attempt(self.STOP) == read(stopped).run
        assert content(path) == before

    def test_it_is_recognized_after_a_later_attempt(self, path: Path, stopped: RunStore) -> None:
        start(stopped, 2)
        before = content(path)
        assert stopped.stop_attempt(self.STOP).status is RunStatus.RUNNING
        assert content(path) == before
        stopped.stop_attempt(make_stop(2, usage=make_counts(200_000), open_reserved=0))
        assert stopped.stop_attempt(self.STOP).status is RunStatus.FAILED

    @pytest.mark.parametrize(
        "change",
        [
            {"status": "interrupted"},
            {"error_code": "other"},
            {"model": None},
            {"usage": make_counts(1_001)},
            {"usage": make_counts(0, 1_000)},  # the same total in another category
            {"usage": None},
            {"open_reserved": 499},
            {"open_reserved": None},
        ],
        ids=str,
    )
    def test_another_end_is_refused(
        self, path: Path, stopped: RunStore, change: dict[str, Any]
    ) -> None:
        before = content(path)
        same: dict[str, Any] = {"usage": make_counts(1_000), "open_reserved": 500, "model": "m"}
        with pytest.raises(StateConflictError, match="another way"):
            stopped.stop_attempt(make_stop(**{**same, **change}))
        assert content(path) == before

    def test_a_different_report_with_the_same_records_is_confirmed(
        self, path: Path, store: RunStore
    ) -> None:
        # Both reports are incomplete, so both are charged the allowance. The store keeps the
        # records, not the report, so it can't and needn't tell them apart.
        start(store)
        store.record_usage("att_1", make_counts(10))
        store.stop_attempt(make_stop(usage=None, open_reserved=None))
        before = content(path)
        store.stop_attempt(make_stop(usage=make_counts(10), open_reserved=None))
        store.stop_attempt(make_stop(usage=make_counts(9), open_reserved=0))
        assert content(path) == before

    @pytest.mark.parametrize("later_attempt", [False, True])
    def test_another_effect_on_the_run_is_refused(
        self, store: RunStore, later_attempt: bool
    ) -> None:
        # The attempt itself would be equal, but this stop would have failed the run.
        everything = {"agent_token_limit": 200_000}
        start(store, **everything)
        store.stop_attempt(make_stop(usage=make_counts(5), open_reserved=0))
        if later_attempt:
            start(store, 2)
        with pytest.raises(StateConflictError, match="doesn't match"):
            store.stop_attempt(
                make_stop(usage=make_counts(5), open_reserved=0, token_limit_reached=True)
            )

    def test_a_run_that_differs_is_refused(self, path: Path, stopped: RunStore) -> None:
        run_sql(path, "UPDATE workflow_runs SET output_tokens = 7")
        with pytest.raises(StateConflictError, match="doesn't match"):
            stopped.stop_attempt(self.STOP)


def test_a_clock_that_was_set_back_never_blocks_a_change(store: RunStore, clock: Clock) -> None:
    clock.now = T0 - timedelta(days=1)
    spend(store, 1, 10)
    start(store, 2)
    detail = read(store)
    times = [time for a in detail.stages for time in (a.started_at, a.finished_at) if time]
    # Later than everything stored, so the order stays clear. Intake starts and ends at once.
    assert times[0] == times[1]
    assert all(later > earlier for earlier, later in zip(times[1:], times[2:], strict=False))
    assert detail.run.updated_at == times[-1]


def test_attempts_with_equal_times_are_all_counted(
    store: RunStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The store never writes equal times itself. If it happened, no charge may be left out.
    same = T0 + timedelta(minutes=1)
    monkeypatch.setattr(run_store, "_next_time", lambda detail, now: same)
    spend(store, 1, 150_000)
    run = spend(store, 2, 48_001)
    assert run.failure_reason is RunFailureReason.BUDGET_EXHAUSTED


def test_two_runs_do_not_affect_each_other(store: RunStore) -> None:
    other = {"run_id": "r2", "feature_request_id": "f2", "intake_attempt_id": "a2"}
    store.create_run(make_new_run(**other))
    spend(store, 1, 199_000)
    result = store.start_attempt(
        make_new_attempt(run_id="r2", attempt_id="b1", workspace_id="f" * 32)
    )
    assert result.attempt is not None
    assert result.attempt.allowance_tokens == 100_000
