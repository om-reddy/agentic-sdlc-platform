"""Workflow visualization: how runs move through the seven SDLC stages.

Calculated from stored stage executions. Every stage record counts towards its status
(succeeded, failed, running, pending or skipped); only stages that started count as
executions.

Metric definitions:
- **Runs reached:** distinct runs in which the stage started at least once.
- **Success rate:** succeeded / (succeeded + failed) executions.
- **Average duration:** mean time of finished executions.
- **Rework:** executions that were repeat attempts (attempt 2 or later), and the number of
  runs that repeated the stage.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta

from agentic_sdlc.domain.models import STAGE_ORDER, AgentRole, Stage, StageExecution, StageStatus
from agentic_sdlc.services.executions import execution_duration
from agentic_sdlc.services.listing import ListFilters
from agentic_sdlc.storage.repository import WorkflowRepository

STATUS_ORDER: tuple[StageStatus, ...] = (
    StageStatus.SUCCEEDED,
    StageStatus.FAILED,
    StageStatus.RUNNING,
    StageStatus.PENDING,
    StageStatus.SKIPPED,
)


class WorkflowFilters(ListFilters):
    """The workflow page's optional stage selection."""

    stage: Stage | None = None


@dataclass(frozen=True)
class StageSummary:
    """Aggregated results for one SDLC stage across all runs."""

    stage: Stage
    agents: tuple[AgentRole, ...]
    status_counts: tuple[tuple[StageStatus, int], ...]  # in STATUS_ORDER
    executions: int
    runs_reached: int
    success_rate: float | None
    average_duration: timedelta | None
    rework_executions: int
    runs_with_rework: int

    def count(self, status: StageStatus) -> int:
        return dict(self.status_counts)[status]

    @property
    def records(self) -> int:
        """All stage records, including stages that never started."""
        return sum(count for _, count in self.status_counts)


@dataclass(frozen=True)
class WorkflowSummary:
    """The whole workflow: one summary per stage, in workflow order, plus totals."""

    stages: tuple[StageSummary, ...]
    total_runs: int
    total_executions: int
    rework_executions: int
    runs_with_rework: int

    def stage(self, stage: Stage) -> StageSummary:
        return next(s for s in self.stages if s.stage is stage)

    @property
    def released_runs(self) -> int:
        """Runs whose final stage (release) succeeded."""
        return self.stages[-1].count(StageStatus.SUCCEEDED)


def summarize_stage(stage: Stage, records: Sequence[StageExecution]) -> StageSummary:
    """Summarize one stage from its own records (records of other stages are ignored)."""
    own = [r for r in records if r.stage is stage]
    started = [r for r in own if r.started_at is not None]
    succeeded = sum(r.status is StageStatus.SUCCEEDED for r in own)
    failed = sum(r.status is StageStatus.FAILED for r in own)
    durations = [d for d in map(execution_duration, started) if d is not None]
    rework = [r for r in started if r.attempt > 1]
    return StageSummary(
        stage=stage,
        agents=tuple(role for role in AgentRole if any(r.agent_role is role for r in started)),
        status_counts=tuple((s, sum(r.status is s for r in own)) for s in STATUS_ORDER),
        executions=len(started),
        runs_reached=len({r.run_id for r in started}),
        success_rate=succeeded / (succeeded + failed) if succeeded + failed else None,
        average_duration=sum(durations, timedelta()) / len(durations) if durations else None,
        rework_executions=len(rework),
        runs_with_rework=len({r.run_id for r in rework}),
    )


def summarize_workflow(records: Sequence[StageExecution]) -> WorkflowSummary:
    """Summarize every stage in workflow order."""
    stages = tuple(summarize_stage(stage, records) for stage in STAGE_ORDER)
    rework = [r for r in records if r.started_at is not None and r.attempt > 1]
    return WorkflowSummary(
        stages=stages,
        total_runs=len({r.run_id for r in records}),
        total_executions=sum(s.executions for s in stages),
        rework_executions=len(rework),
        runs_with_rework=len({r.run_id for r in rework}),
    )


def load_workflow(repo: WorkflowRepository) -> WorkflowSummary:
    """Read every stage record and summarize the workflow."""
    return summarize_workflow(repo.list_stage_executions())
