"""Page data for the workflow runs list and the run details page."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from math import ceil
from typing import Self
from urllib.parse import urlencode

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agentic_sdlc.domain.models import (
    STAGE_ORDER,
    RunDetail,
    RunStatus,
    Stage,
    StageExecution,
    StageStatus,
    WorkflowRun,
)
from agentic_sdlc.storage.repository import WorkflowRepository

PAGE_SIZE = 15
RECENT_RUNS = 5


class RunFilters(BaseModel):
    """Filters for the runs list, read from the page's query string.

    Empty form fields (``status=``) mean "no filter". Invalid values, such as an unknown
    status or a start date after the end date, are rejected with a validation error.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    status: RunStatus | None = None
    date_from: date | None = None
    date_to: date | None = None
    page: int = Field(default=1, ge=1, le=10_000)

    @field_validator("status", "date_from", "date_to", mode="before")
    @classmethod
    def _blank_means_no_filter(cls, value: object) -> object:
        return None if value == "" else value

    @model_validator(mode="after")
    def _check_date_range(self) -> Self:
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from must not be later than date_to")
        return self

    @property
    def is_filtered(self) -> bool:
        return any((self.status, self.date_from, self.date_to))

    def query_string(self, *, page: int | None = None) -> str:
        """Query string reproducing these filters, optionally for a different page."""
        params: dict[str, str] = {}
        if self.status:
            params["status"] = self.status.value
        if self.date_from:
            params["date_from"] = self.date_from.isoformat()
        if self.date_to:
            params["date_to"] = self.date_to.isoformat()
        target_page = self.page if page is None else page
        if target_page > 1:
            params["page"] = str(target_page)
        return urlencode(params)


@dataclass(frozen=True)
class RunListItem:
    """One row of the runs table."""

    run: WorkflowRun
    feature_title: str

    @property
    def duration(self) -> timedelta | None:
        """Start-to-finish time, or None while the run is still in progress."""
        if self.run.finished_at is None:
            return None
        return self.run.finished_at - self.run.started_at


@dataclass(frozen=True)
class RunsPage:
    """One page of the runs list."""

    items: tuple[RunListItem, ...]
    total: int
    page: int
    page_size: int
    filters: RunFilters

    @property
    def pages(self) -> int:
        return max(1, ceil(self.total / self.page_size))

    @property
    def has_previous(self) -> bool:
        return self.page > 1

    @property
    def has_next(self) -> bool:
        return self.page < self.pages

    @property
    def first_index(self) -> int:
        """1-based position of the first row on this page (0 when there are no rows)."""
        return (self.page - 1) * self.page_size + 1 if self.items else 0

    @property
    def last_index(self) -> int:
        return (self.page - 1) * self.page_size + len(self.items)


def _date_bounds(filters: RunFilters) -> tuple[datetime | None, datetime | None]:
    """Convert inclusive calendar dates into a UTC time range [from, before)."""
    started_from = (
        datetime.combine(filters.date_from, time.min, tzinfo=UTC) if filters.date_from else None
    )
    started_before = (
        datetime.combine(filters.date_to + timedelta(days=1), time.min, tzinfo=UTC)
        if filters.date_to
        else None
    )
    return started_from, started_before


def _with_titles(repo: WorkflowRepository, runs: Sequence[WorkflowRun]) -> tuple[RunListItem, ...]:
    titles = {fr.id: fr.title for fr in repo.list_feature_requests()}
    return tuple(
        RunListItem(run, titles.get(run.feature_request_id, run.feature_request_id)) for run in runs
    )


def load_runs_page(
    repo: WorkflowRepository, filters: RunFilters, *, page_size: int = PAGE_SIZE
) -> RunsPage:
    """Return the requested page of runs. A page number past the end shows the last page."""
    started_from, started_before = _date_bounds(filters)
    total = repo.count_runs(
        status=filters.status, started_from=started_from, started_before=started_before
    )
    last_page = max(1, ceil(total / page_size))
    page = min(filters.page, last_page)
    runs = repo.list_runs(
        status=filters.status,
        started_from=started_from,
        started_before=started_before,
        limit=page_size,
        offset=(page - 1) * page_size,
    )
    return RunsPage(_with_titles(repo, runs), total, page, page_size, filters)


def load_recent_runs(
    repo: WorkflowRepository, *, limit: int = RECENT_RUNS
) -> tuple[RunListItem, ...]:
    """The most recently started runs."""
    return _with_titles(repo, repo.list_runs(limit=limit))


@dataclass(frozen=True)
class StageProgress:
    """The current state of one SDLC stage within a run (its latest attempt)."""

    stage: Stage
    status: StageStatus
    attempts: int


@dataclass(frozen=True)
class RunView:
    """Everything the run details page displays."""

    detail: RunDetail
    progress: tuple[StageProgress, ...]

    @property
    def duration(self) -> timedelta | None:
        run = self.detail.run
        return None if run.finished_at is None else run.finished_at - run.started_at

    @property
    def rework_attempts(self) -> int:
        """Number of stage executions that were repeats (attempt 2 or later)."""
        return sum(s.attempt > 1 for s in self.detail.stages)


def stage_progress(stages: Sequence[StageExecution]) -> tuple[StageProgress, ...]:
    """Latest status and attempt count of every stage, in workflow order."""
    latest: dict[Stage, StageExecution] = {}
    for execution in stages:
        current = latest.get(execution.stage)
        if current is None or execution.attempt >= current.attempt:
            latest[execution.stage] = execution
    return tuple(
        StageProgress(stage, latest[stage].status, latest[stage].attempt)
        if stage in latest
        else StageProgress(stage, StageStatus.PENDING, 0)
        for stage in STAGE_ORDER
    )


def build_run_view(detail: RunDetail) -> RunView:
    """Prepare a run's details for display."""
    return RunView(detail=detail, progress=stage_progress(detail.stages))


def load_run_view(repo: WorkflowRepository, run_id: str) -> RunView | None:
    """Load one run's details, or None if the run does not exist."""
    detail = repo.get_run_detail(run_id)
    return None if detail is None else build_run_view(detail)
