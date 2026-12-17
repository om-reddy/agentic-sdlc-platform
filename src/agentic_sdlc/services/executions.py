"""Stage executions: one agent working on one SDLC stage of one run (one attempt).

Shared by the Agent Activity page (filtered by agent and status) and the Workflow page
(filtered by stage). An execution is a stage that actually started; pending and skipped
stages never ran, so they are not executions.
"""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta

from pydantic import field_validator

from agentic_sdlc.domain.models import AgentEvent, AgentRole, Stage, StageExecution, StageStatus
from agentic_sdlc.services.listing import ListFilters, Page, clamp_page
from agentic_sdlc.storage.repository import WorkflowRepository

EXECUTION_STATUSES: tuple[StageStatus, ...] = (
    StageStatus.SUCCEEDED,
    StageStatus.FAILED,
    StageStatus.RUNNING,
)
"""The statuses an execution can have (it started, so it is not pending or skipped)."""

PAGE_SIZE = 15


class ExecutionFilters(ListFilters):
    """Filters for execution lists, read from the query string."""

    agent: AgentRole | None = None
    status: StageStatus | None = None
    stage: Stage | None = None

    @field_validator("status")
    @classmethod
    def _only_execution_statuses(cls, value: StageStatus | None) -> StageStatus | None:
        if value is not None and value not in EXECUTION_STATUSES:
            raise ValueError("status must be succeeded, failed or running")
        return value


@dataclass(frozen=True)
class ExecutionItem:
    """One row of an executions table."""

    execution: StageExecution
    feature_title: str
    input_tokens: int
    output_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def duration(self) -> timedelta | None:
        """How long the execution took, or None while it is still running."""
        return execution_duration(self.execution)


ExecutionsPage = Page[ExecutionItem, ExecutionFilters]


def execution_duration(execution: StageExecution) -> timedelta | None:
    """Start-to-finish time of a finished execution, otherwise None."""
    if execution.started_at is None or execution.finished_at is None:
        return None
    return execution.finished_at - execution.started_at


def execution_tokens(
    executions: Sequence[StageExecution], events: Sequence[AgentEvent]
) -> dict[str, tuple[int, int]]:
    """Input and output tokens used by each execution, keyed by execution ID.

    Events record their run, stage and agent but not the attempt, so an event belongs to
    the execution of the same run, stage and agent whose time window contains it. A
    running execution's window is open-ended.
    """
    by_key: dict[tuple[str, Stage, AgentRole], list[AgentEvent]] = defaultdict(list)
    for event in events:
        by_key[(event.run_id, event.stage, event.agent_role)].append(event)

    totals: dict[str, tuple[int, int]] = {}
    for execution in executions:
        start, end = execution.started_at, execution.finished_at
        if start is None:  # never started: no events
            totals[execution.id] = (0, 0)
            continue
        candidates = by_key.get((execution.run_id, execution.stage, execution.agent_role), [])
        matching = [
            e
            for e in candidates
            if start <= e.occurred_at and (end is None or e.occurred_at <= end)
        ]
        totals[execution.id] = (
            sum(e.input_tokens for e in matching),
            sum(e.output_tokens for e in matching),
        )
    return totals


def load_executions_page(
    repo: WorkflowRepository, filters: ExecutionFilters, *, page_size: int = PAGE_SIZE
) -> ExecutionsPage:
    """One page of executions (newest first) with feature titles and token usage."""
    agent, status, stage = filters.agent, filters.status, filters.stage
    total = repo.count_executions(agent_role=agent, status=status, stage=stage)
    page = clamp_page(filters.page, total, page_size)
    executions = repo.list_executions(
        agent_role=agent,
        status=status,
        stage=stage,
        limit=page_size,
        offset=(page - 1) * page_size,
    )

    run_ids = sorted({e.run_id for e in executions})
    titles = repo.run_feature_titles(run_ids)
    tokens = execution_tokens(executions, repo.list_agent_events(run_ids=run_ids))
    items = tuple(
        ExecutionItem(
            execution=e,
            feature_title=titles.get(e.run_id, e.run_id),
            input_tokens=tokens[e.id][0],
            output_tokens=tokens[e.id][1],
        )
        for e in executions
    )
    return ExecutionsPage(items, total, page, page_size, filters)
