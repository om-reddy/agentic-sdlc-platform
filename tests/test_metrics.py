"""Tests for executive overview metrics, using small hand-built data and the seeded demo data."""

from datetime import UTC, date, datetime, timedelta

import pytest

from agentic_sdlc.demo.seed import generate_demo_data
from agentic_sdlc.domain.models import (
    AgentRole,
    ApprovalDecision,
    ApprovalOutcome,
    ExecutionMode,
    RunFailureReason,
    RunStatus,
    Stage,
    StageExecution,
    StageStatus,
    WorkflowRun,
)
from agentic_sdlc.services.metrics import (
    STATUS_DISPLAY_ORDER,
    OverviewMetrics,
    approval_summary,
    average_cost_per_run,
    average_cycle_time,
    compute_overview,
    daily_activity,
    rework_rate,
    status_breakdown,
    success_rate,
    total_cost,
)
from factories import T0, make_live_run

DAY = date(2026, 12, 10)
NOON = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)


def run(
    run_id: str,
    status: RunStatus,
    *,
    started: datetime = NOON,
    hours: float = 1.0,
    cost: float = 0.10,
    mode: ExecutionMode = ExecutionMode.SIMULATED,
) -> WorkflowRun:
    return WorkflowRun(
        id=run_id,
        feature_request_id="fr",
        status=status,
        execution_mode=mode,
        started_at=started,
        finished_at=started + timedelta(hours=hours) if status.is_terminal else None,
        estimated_cost_usd=cost,
    )


def stage(run_id: str, stage_name: Stage, attempt: int = 1, started: bool = True) -> StageExecution:
    return StageExecution(
        id=f"{run_id}_{stage_name}_{attempt}",
        run_id=run_id,
        stage=stage_name,
        status=StageStatus.SUCCEEDED if started else StageStatus.SKIPPED,
        agent_role=AgentRole.REVIEW,
        execution_mode=ExecutionMode.SIMULATED,
        attempt=attempt,
        started_at=NOON if started else None,
        finished_at=NOON + timedelta(minutes=5) if started else None,
    )


def approval(outcome: ApprovalOutcome, n: int) -> ApprovalDecision:
    return ApprovalDecision(
        id=f"apr_{outcome}_{n}",
        run_id="r1",
        stage=Stage.DESIGN,
        outcome=outcome,
        reviewer="Engineering Lead",
        execution_mode=ExecutionMode.SIMULATED,
        decided_at=NOON,
    )


MIXED = [
    run("r1", RunStatus.SUCCEEDED, hours=1, cost=0.10),
    run("r2", RunStatus.SUCCEEDED, hours=3, cost=0.30),
    run("r3", RunStatus.FAILED, hours=10, cost=0.20),
    run("r4", RunStatus.REJECTED, hours=0.5, cost=0.00),
    run("r5", RunStatus.RUNNING, cost=5.00),
]


class TestIndividualMetrics:
    def test_success_rate_uses_finished_runs_only(self) -> None:
        assert success_rate(MIXED) == pytest.approx(2 / 4)

    def test_success_rate_is_none_without_finished_runs(self) -> None:
        assert success_rate([run("r", RunStatus.RUNNING)]) is None
        assert success_rate([]) is None

    def test_average_cycle_time_uses_succeeded_runs_only(self) -> None:
        assert average_cycle_time(MIXED) == timedelta(hours=2)
        assert average_cycle_time([run("r", RunStatus.FAILED)]) is None

    def test_average_cost_excludes_in_progress_runs(self) -> None:
        assert average_cost_per_run(MIXED) == pytest.approx((0.10 + 0.30 + 0.20 + 0.00) / 4)
        assert average_cost_per_run([]) is None

    def test_rework_rate_counts_reviewed_runs_that_repeated_a_stage(self) -> None:
        stages = [
            stage("a", Stage.REVIEW),
            stage("b", Stage.REVIEW),
            stage("b", Stage.CODING, attempt=2),  # rework
            stage("c", Stage.REVIEW),
            stage("d", Stage.REVIEW),
            stage("e", Stage.REVIEW, started=False),  # never reached review: excluded
            stage("e", Stage.CODING, attempt=2),
        ]
        assert rework_rate(stages) == pytest.approx(1 / 4)

    def test_rework_rate_is_none_when_nothing_was_reviewed(self) -> None:
        assert rework_rate([stage("a", Stage.CODING)]) is None

    def test_approval_summary(self) -> None:
        approvals = [approval(ApprovalOutcome.APPROVED, i) for i in range(3)]
        approvals.append(approval(ApprovalOutcome.REJECTED, 0))
        summary = approval_summary(approvals, [run("w", RunStatus.AWAITING_APPROVAL)])
        assert (summary.approved, summary.rejected, summary.pending) == (3, 1, 1)
        assert summary.approval_rate == pytest.approx(0.75)
        assert approval_summary([], []).approval_rate is None

    def test_status_breakdown_order_counts_and_shares(self) -> None:
        breakdown = status_breakdown(MIXED)
        assert [s.status for s in breakdown] == list(STATUS_DISPLAY_ORDER)
        counts = {s.status: s.count for s in breakdown}
        assert counts[RunStatus.SUCCEEDED] == 2
        assert counts[RunStatus.AWAITING_APPROVAL] == 0
        assert sum(s.share for s in breakdown) == pytest.approx(1.0)

    def test_status_breakdown_of_no_runs_is_all_zero(self) -> None:
        assert all(s.count == 0 and s.share == 0 for s in status_breakdown([]))

    def test_daily_activity_buckets_by_start_day(self) -> None:
        runs = [
            run("a", RunStatus.SUCCEEDED, started=NOON),
            run("b", RunStatus.REJECTED, started=NOON),
            run("c", RunStatus.RUNNING, started=NOON - timedelta(days=1)),
            run("old", RunStatus.SUCCEEDED, started=NOON - timedelta(days=30)),  # outside window
            run("new", RunStatus.SUCCEEDED, started=NOON + timedelta(days=1)),  # after last day
        ]
        days = daily_activity(runs, last_day=DAY, days=14)
        assert len(days) == 14
        assert days[0].day == DAY - timedelta(days=13)
        assert days[-1].day == DAY
        assert (days[-1].succeeded, days[-1].failed, days[-1].in_progress) == (1, 1, 0)
        assert days[-2].in_progress == 1
        assert sum(d.total for d in days) == 3


@pytest.fixture(scope="module")
def overview() -> OverviewMetrics:
    """Overview of the default demo data, calculated once for this module."""
    data = generate_demo_data()
    runs = [d.run for d in data.runs]
    stages = [s for d in data.runs for s in d.stages]
    approvals = [a for d in data.runs for a in d.approvals]
    return compute_overview(runs, stages, approvals, last_day=date(2026, 12, 14))


class TestOverviewWithDemoData:
    """Known values for the default seeded demo data (seed 42, 32 runs)."""

    def test_totals(self, overview: OverviewMetrics) -> None:
        assert overview.total_runs == 32
        assert overview.simulated_runs == 32
        assert overview.live_runs == 0
        assert overview.finished_runs == 30
        assert overview.in_progress_runs == 2

    def test_status_breakdown_values(self, overview: OverviewMetrics) -> None:
        counts = {s.status: s.count for s in overview.status_breakdown}
        assert counts == {
            RunStatus.SUCCEEDED: 23,
            RunStatus.FAILED: 4,
            RunStatus.REJECTED: 3,
            RunStatus.RUNNING: 1,
            RunStatus.AWAITING_APPROVAL: 1,
        }

    def test_rates(self, overview: OverviewMetrics) -> None:
        assert overview.success_rate == pytest.approx(23 / 30)
        # 27 runs reached review (23 succeeded + 4 failed at testing); 6 needed rework.
        assert overview.rework_rate == pytest.approx(6 / 27)

    def test_approvals(self, overview: OverviewMetrics) -> None:
        assert (overview.approvals.approved, overview.approvals.rejected) == (51, 3)
        assert overview.approvals.pending == 1

    def test_costs_and_cycle_time_are_positive(self, overview: OverviewMetrics) -> None:
        assert overview.average_cost_per_run is not None
        assert overview.average_cost_per_run > 0
        assert overview.total_cost is not None
        assert overview.total_cost >= overview.average_cost_per_run
        assert overview.average_cycle_time is not None
        assert overview.average_cycle_time > timedelta(0)

    def test_trend_covers_14_days(self, overview: OverviewMetrics) -> None:
        assert len(overview.daily_activity) == 14
        assert overview.daily_activity[-1].day == date(2026, 12, 14)


class TestUnknownCost:
    """Live runs have no known cost until Stage 8. Unknown must never be shown as zero."""

    def test_one_unknown_cost_makes_average_and_total_unknown(self) -> None:
        known = run("a", RunStatus.SUCCEEDED, cost=0.10)
        reason = RunFailureReason.BUDGET_EXHAUSTED
        unknown = make_live_run(status=RunStatus.FAILED, finished_at=T0, failure_reason=reason)
        assert average_cost_per_run([known, unknown]) is None
        assert total_cost([known, unknown]) is None

    def test_no_runs_cost_nothing(self) -> None:
        assert total_cost([]) == 0
        assert average_cost_per_run([]) is None
