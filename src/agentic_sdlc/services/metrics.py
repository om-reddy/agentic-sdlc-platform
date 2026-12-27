"""Executive overview metrics, calculated from stored workflow data.

Every calculation is a pure function: it takes domain records and returns numbers, so it can
be tested with small hand-built examples. ``load_overview`` is the only function here that
reads from the repository.

Metric definitions:
- **Success rate:** succeeded runs / finished runs (succeeded + failed + rejected).
- **Average cycle time:** mean time from start to finish of *succeeded* runs.
- **Rework rate:** runs that repeated any stage / runs that reached code review.
- **Cost per run:** mean estimated cost of finished runs. Simulated runs use illustrative
  token prices, so their costs are illustrative too. A cost can be unknown (None), which
  isn't zero: an average or total that includes an unknown cost is unknown too.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from statistics import fmean

from agentic_sdlc.domain.models import (
    ApprovalDecision,
    ApprovalOutcome,
    ExecutionMode,
    RunStatus,
    Stage,
    StageExecution,
    WorkflowRun,
)
from agentic_sdlc.storage.repository import WorkflowRepository

STATUS_DISPLAY_ORDER: tuple[RunStatus, ...] = (
    RunStatus.SUCCEEDED,
    RunStatus.FAILED,
    RunStatus.REJECTED,
    RunStatus.RUNNING,
    RunStatus.AWAITING_APPROVAL,
)
TREND_DAYS = 14


@dataclass(frozen=True)
class StatusShare:
    """How many runs have one status, and their share of all runs (0 to 1)."""

    status: RunStatus
    count: int
    share: float


@dataclass(frozen=True)
class DailyActivity:
    """Runs started on one day (UTC), grouped by how they ended."""

    day: date
    succeeded: int = 0
    failed: int = 0  # failed or rejected
    in_progress: int = 0  # running or awaiting approval

    @property
    def total(self) -> int:
        return self.succeeded + self.failed + self.in_progress


@dataclass(frozen=True)
class ApprovalSummary:
    """Human approval gate outcomes."""

    approved: int
    rejected: int
    pending: int

    @property
    def decided(self) -> int:
        return self.approved + self.rejected

    @property
    def approval_rate(self) -> float | None:
        return self.approved / self.decided if self.decided else None


@dataclass(frozen=True)
class OverviewMetrics:
    """Everything the executive overview displays."""

    total_runs: int
    simulated_runs: int
    live_runs: int
    finished_runs: int
    in_progress_runs: int
    success_rate: float | None
    average_cycle_time: timedelta | None
    rework_rate: float | None
    average_cost_per_run: float | None
    total_cost: float | None
    approvals: ApprovalSummary
    status_breakdown: tuple[StatusShare, ...]
    daily_activity: tuple[DailyActivity, ...]


def success_rate(runs: Sequence[WorkflowRun]) -> float | None:
    """Share of finished runs that succeeded, or None if no run has finished."""
    finished = [r for r in runs if r.status.is_terminal]
    if not finished:
        return None
    return sum(r.status is RunStatus.SUCCEEDED for r in finished) / len(finished)


def average_cycle_time(runs: Sequence[WorkflowRun]) -> timedelta | None:
    """Mean start-to-finish time of succeeded runs, or None if none succeeded."""
    durations = [
        r.finished_at - r.started_at
        for r in runs
        if r.status is RunStatus.SUCCEEDED and r.finished_at is not None
    ]
    if not durations:
        return None
    return sum(durations, timedelta()) / len(durations)


def rework_rate(stages: Sequence[StageExecution]) -> float | None:
    """Share of runs that reached code review and repeated at least one stage."""
    reviewed = {s.run_id for s in stages if s.stage is Stage.REVIEW and s.started_at is not None}
    if not reviewed:
        return None
    reworked = {s.run_id for s in stages if s.attempt > 1}
    return len(reworked & reviewed) / len(reviewed)


def average_cost_per_run(runs: Sequence[WorkflowRun]) -> float | None:
    """Mean estimated cost of finished runs, or None if none has finished or one is unknown."""
    costs = _known_costs([r for r in runs if r.status.is_terminal])
    return fmean(costs) if costs else None


def total_cost(runs: Sequence[WorkflowRun]) -> float | None:
    """Sum of all estimated costs, or None if any of them is unknown."""
    costs = _known_costs(runs)
    return None if costs is None else sum(costs)


def _known_costs(runs: Sequence[WorkflowRun]) -> list[float] | None:
    costs = [r.estimated_cost_usd for r in runs if r.estimated_cost_usd is not None]
    return costs if len(costs) == len(runs) else None


def approval_summary(
    approvals: Sequence[ApprovalDecision], runs: Sequence[WorkflowRun]
) -> ApprovalSummary:
    """Approved and rejected decisions, plus runs currently waiting for a decision."""
    return ApprovalSummary(
        approved=sum(a.outcome is ApprovalOutcome.APPROVED for a in approvals),
        rejected=sum(a.outcome is ApprovalOutcome.REJECTED for a in approvals),
        pending=sum(r.status is RunStatus.AWAITING_APPROVAL for r in runs),
    )


def status_breakdown(runs: Sequence[WorkflowRun]) -> tuple[StatusShare, ...]:
    """Run counts per status, in a fixed display order, with each status's share."""
    total = len(runs)
    shares = []
    for status in STATUS_DISPLAY_ORDER:
        count = sum(r.status is status for r in runs)
        shares.append(StatusShare(status, count, count / total if total else 0.0))
    return tuple(shares)


def daily_activity(
    runs: Sequence[WorkflowRun], *, last_day: date, days: int = TREND_DAYS
) -> tuple[DailyActivity, ...]:
    """Runs started on each of the ``days`` days ending with ``last_day`` (inclusive)."""
    first_day = last_day - timedelta(days=days - 1)
    counts = {first_day + timedelta(days=i): [0, 0, 0] for i in range(days)}
    for run in runs:
        bucket = counts.get(run.started_at.date())  # timestamps are stored in UTC
        if bucket is None:
            continue
        if run.status is RunStatus.SUCCEEDED:
            bucket[0] += 1
        elif run.status.is_terminal:
            bucket[1] += 1
        else:
            bucket[2] += 1
    return tuple(
        DailyActivity(day, succeeded=s, failed=f, in_progress=p)
        for day, (s, f, p) in counts.items()
    )


def compute_overview(
    runs: Sequence[WorkflowRun],
    stages: Sequence[StageExecution],
    approvals: Sequence[ApprovalDecision],
    *,
    last_day: date,
) -> OverviewMetrics:
    """Calculate every overview metric from the given records."""
    finished = sum(r.status.is_terminal for r in runs)
    return OverviewMetrics(
        total_runs=len(runs),
        simulated_runs=sum(r.execution_mode is ExecutionMode.SIMULATED for r in runs),
        live_runs=sum(r.execution_mode is ExecutionMode.LIVE for r in runs),
        finished_runs=finished,
        in_progress_runs=len(runs) - finished,
        success_rate=success_rate(runs),
        average_cycle_time=average_cycle_time(runs),
        rework_rate=rework_rate(stages),
        average_cost_per_run=average_cost_per_run(runs),
        total_cost=total_cost(runs),
        approvals=approval_summary(approvals, runs),
        status_breakdown=status_breakdown(runs),
        daily_activity=daily_activity(runs, last_day=last_day),
    )


def load_overview(repo: WorkflowRepository, *, last_day: date) -> OverviewMetrics:
    """Read the stored records and calculate the overview metrics."""
    return compute_overview(
        repo.list_runs(), repo.list_stage_executions(), repo.list_approvals(), last_day=last_day
    )
