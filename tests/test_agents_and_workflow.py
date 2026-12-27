"""Tests for agent activity metrics, execution lists and workflow stage aggregation."""

import sqlite3
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from agentic_sdlc.demo.seed import seed_database
from agentic_sdlc.domain.models import (
    AgentEvent,
    AgentRole,
    EventType,
    ExecutionMode,
    Stage,
    StageExecution,
    StageStatus,
)
from agentic_sdlc.services.agents import (
    AGENT_PROFILES,
    load_agent_summaries,
    summarize_agent,
    summarize_agents,
)
from agentic_sdlc.services.executions import (
    ExecutionFilters,
    execution_tokens,
    load_executions_page,
)
from agentic_sdlc.services.workflow import STATUS_ORDER, load_workflow, summarize_workflow
from agentic_sdlc.storage.repository import WorkflowRepository

T = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)


def execution(
    run_id: str,
    stage: Stage,
    status: StageStatus,
    *,
    role: AgentRole = AgentRole.CODING,
    attempt: int = 1,
    start_min: int = 0,
    minutes: int = 10,
) -> StageExecution:
    never_started = status in (StageStatus.PENDING, StageStatus.SKIPPED)
    finished_status = status in (StageStatus.SUCCEEDED, StageStatus.FAILED)
    started = None if never_started else T + timedelta(minutes=start_min)
    finished = started + timedelta(minutes=minutes) if started and finished_status else None
    return StageExecution(
        id=f"{run_id}_{stage}_{attempt}",
        run_id=run_id,
        stage=stage,
        status=status,
        agent_role=role,
        execution_mode=ExecutionMode.SIMULATED,
        attempt=attempt,
        started_at=started,
        finished_at=finished,
    )


def event(
    run_id: str, stage: Stage, minute: int, tokens: tuple[int, int], role: AgentRole
) -> AgentEvent:
    return AgentEvent(
        id=f"{run_id}_{stage}_{minute}",
        run_id=run_id,
        stage=stage,
        agent_role=role,
        event_type=EventType.TOOL_CALL,
        message="write_file acme_bookstore/wishlist/service.py",
        execution_mode=ExecutionMode.SIMULATED,
        occurred_at=T + timedelta(minutes=minute),
        input_tokens=tokens[0],
        output_tokens=tokens[1],
    )


CODING = AgentRole.CODING
REVIEW = AgentRole.REVIEW


@pytest.fixture
def seeded(conn: sqlite3.Connection, repo: WorkflowRepository) -> WorkflowRepository:
    seed_database(conn)
    return repo


class TestAgentMetrics:
    EXECUTIONS = (
        execution("r1", Stage.CODING, StageStatus.SUCCEEDED, minutes=10),
        execution("r2", Stage.CODING, StageStatus.SUCCEEDED, minutes=30),
        execution("r2", Stage.CODING, StageStatus.SUCCEEDED, attempt=2, start_min=60, minutes=20),
        execution("r3", Stage.CODING, StageStatus.RUNNING),
        execution("r4", Stage.CODING, StageStatus.PENDING),  # never started: not an execution
        execution("r1", Stage.REVIEW, StageStatus.FAILED, role=REVIEW, minutes=5),
    )
    EVENTS = (
        event("r1", Stage.CODING, 1, (100, 10), CODING),
        event("r2", Stage.CODING, 61, (200, 20), CODING),
        event("r1", Stage.REVIEW, 2, (50, 5), REVIEW),
    )

    def test_counts_rates_durations_and_tokens(self) -> None:
        coding = summarize_agent(CODING, self.EXECUTIONS, self.EVENTS)
        assert (coding.executions, coding.succeeded, coding.failed, coding.running) == (4, 3, 0, 1)
        assert coding.success_rate == 1.0
        assert coding.average_duration == timedelta(minutes=20)  # (10 + 30 + 20) / 3
        assert coding.rework_executions == 1
        assert (coding.input_tokens, coding.output_tokens, coding.total_tokens) == (300, 30, 330)
        assert coding.last_active == T + timedelta(minutes=61)
        assert coding.stages == (Stage.CODING,)

    def test_failures_lower_the_success_rate(self) -> None:
        review = summarize_agent(REVIEW, self.EXECUTIONS, self.EVENTS)
        assert (review.executions, review.failed, review.success_rate) == (1, 1, 0.0)

    def test_agent_without_activity(self) -> None:
        idle = summarize_agent(AgentRole.TEST, self.EXECUTIONS, self.EVENTS)
        assert idle.executions == 0
        assert idle.success_rate is None and idle.average_duration is None
        assert idle.last_active is None and idle.stages == ()

    def test_every_agent_is_summarized_with_a_profile(self) -> None:
        summaries = summarize_agents([], [])
        assert [s.role for s in summaries] == list(AgentRole)
        assert all(s.name and s.responsibility for s in summaries)
        assert set(AGENT_PROFILES) == set(AgentRole)


class TestExecutionTokens:
    def test_events_are_attributed_to_the_attempt_whose_window_contains_them(self) -> None:
        first = execution("r", Stage.CODING, StageStatus.SUCCEEDED, minutes=10)
        second = execution("r", Stage.CODING, StageStatus.SUCCEEDED, attempt=2, start_min=30)
        running = execution("x", Stage.CODING, StageStatus.RUNNING)
        events = [
            event("r", Stage.CODING, 5, (100, 1), CODING),  # in attempt 1
            event("r", Stage.CODING, 35, (200, 2), CODING),  # in attempt 2
            event("r", Stage.REVIEW, 6, (999, 9), REVIEW),  # other stage: ignored
            event("x", Stage.CODING, 500, (50, 5), CODING),  # open-ended running window
        ]
        tokens = execution_tokens([first, second, running], events)
        assert tokens[first.id] == (100, 1)
        assert tokens[second.id] == (200, 2)
        assert tokens[running.id] == (50, 5)


class TestExecutionFilters:
    def test_parses_agent_status_and_stage(self) -> None:
        filters = ExecutionFilters.model_validate(
            {"agent": "review_agent", "status": "failed", "stage": "review"}
        )
        assert (filters.agent, filters.status, filters.stage) == (
            REVIEW,
            StageStatus.FAILED,
            Stage.REVIEW,
        )

    @pytest.mark.parametrize(
        "values",
        [{"agent": "intern_agent"}, {"status": "pending"}, {"status": "skipped"}, {"stage": "qa"}],
    )
    def test_rejects_unknown_agents_and_non_execution_statuses(
        self, values: dict[str, str]
    ) -> None:
        with pytest.raises(ValidationError):
            ExecutionFilters.model_validate(values)


class TestAgentsWithDemoData:
    def test_known_agent_values(self, seeded: WorkflowRepository) -> None:
        agents = {a.role: a for a in load_agent_summaries(seeded)}
        assert sum(a.executions for a in agents.values()) == 213
        review = agents[REVIEW]
        assert (review.executions, review.succeeded, review.failed) == (33, 27, 6)
        assert review.success_rate == pytest.approx(27 / 33)
        coding = agents[CODING]
        assert (coding.executions, coding.running, coding.rework_executions) == (34, 1, 6)
        assert agents[AgentRole.TEST].failed == 4
        orchestrator = agents[AgentRole.ORCHESTRATOR]
        assert orchestrator.total_tokens == 0  # coordinates work, makes no model calls
        assert orchestrator.stages == (Stage.INTAKE, Stage.RELEASE)
        assert all(a.total_tokens > 0 for r, a in agents.items() if r is not AgentRole.ORCHESTRATOR)

    def test_agent_tokens_add_up_to_the_runs_tokens(self, seeded: WorkflowRepository) -> None:
        agent_total = sum(a.total_tokens for a in load_agent_summaries(seeded))
        run_total = sum(r.input_tokens + r.output_tokens for r in seeded.list_runs())
        assert agent_total == run_total

    def test_execution_page_filters_and_paginates(self, seeded: WorkflowRepository) -> None:
        page = load_executions_page(seeded, ExecutionFilters(agent=CODING))
        assert (page.total, page.pages, len(page.items)) == (34, 3, 15)
        assert all(i.execution.agent_role is CODING for i in page.items)
        starts = [i.execution.started_at for i in page.items if i.execution.started_at]
        assert len(starts) == 15 and starts == sorted(starts, reverse=True)  # newest first
        assert all(i.feature_title for i in page.items)

        failed = load_executions_page(
            seeded, ExecutionFilters(agent=REVIEW, status=StageStatus.FAILED)
        )
        assert failed.total == 6
        assert all(i.execution.status is StageStatus.FAILED for i in failed.items)

    def test_execution_page_tokens_match_the_agents_events(
        self, seeded: WorkflowRepository
    ) -> None:
        page = load_executions_page(seeded, ExecutionFilters(agent=CODING), page_size=100)
        coding = next(a for a in load_agent_summaries(seeded) if a.role is CODING)
        assert sum(i.total_tokens for i in page.items) == coding.total_tokens

    def test_empty_database(self, repo: WorkflowRepository) -> None:
        assert all(a.executions == 0 for a in load_agent_summaries(repo))
        page = load_executions_page(repo, ExecutionFilters())
        assert page.total == 0 and page.items == ()


class TestWorkflowAggregation:
    RECORDS = (
        execution("a", Stage.CODING, StageStatus.SUCCEEDED, minutes=10),
        execution("a", Stage.REVIEW, StageStatus.FAILED, role=REVIEW, minutes=4),
        execution("a", Stage.CODING, StageStatus.SUCCEEDED, attempt=2, minutes=20),
        execution("a", Stage.REVIEW, StageStatus.SUCCEEDED, role=REVIEW, attempt=2, minutes=6),
        execution("b", Stage.CODING, StageStatus.RUNNING),
        execution("b", Stage.REVIEW, StageStatus.PENDING, role=REVIEW),
        execution("c", Stage.CODING, StageStatus.SKIPPED),
        execution("c", Stage.REVIEW, StageStatus.SKIPPED, role=REVIEW),
    )

    def test_status_counts_cover_every_record_in_fixed_order(self) -> None:
        review = summarize_workflow(self.RECORDS).stage(Stage.REVIEW)
        assert [status for status, _ in review.status_counts] == list(STATUS_ORDER)
        assert dict(review.status_counts) == {
            StageStatus.SUCCEEDED: 1,
            StageStatus.FAILED: 1,
            StageStatus.RUNNING: 0,
            StageStatus.PENDING: 1,
            StageStatus.SKIPPED: 1,
        }
        assert review.records == 4

    def test_stage_metrics(self) -> None:
        summary = summarize_workflow(self.RECORDS)
        coding, review = summary.stage(Stage.CODING), summary.stage(Stage.REVIEW)
        assert (coding.executions, coding.runs_reached) == (3, 2)
        assert coding.success_rate == 1.0  # the running execution is not counted
        assert coding.average_duration == timedelta(minutes=15)
        assert (review.executions, review.runs_reached, review.success_rate) == (2, 1, 0.5)
        assert review.agents == (REVIEW,)

    def test_rework(self) -> None:
        summary = summarize_workflow(self.RECORDS)
        assert summary.stage(Stage.CODING).rework_executions == 1
        assert summary.stage(Stage.REVIEW).runs_with_rework == 1
        assert (summary.rework_executions, summary.runs_with_rework) == (2, 1)

    def test_all_seven_stages_in_workflow_order(self) -> None:
        summary = summarize_workflow(self.RECORDS)
        assert [s.stage for s in summary.stages] == list(Stage)
        assert summary.stage(Stage.INTAKE).executions == 0
        assert summary.stage(Stage.INTAKE).success_rate is None
        assert summary.total_runs == 3
        assert summary.total_executions == 5

    def test_empty_workflow(self) -> None:
        summary = summarize_workflow([])
        assert summary.total_runs == 0 and summary.released_runs == 0
        assert all(s.records == 0 for s in summary.stages)

    def test_known_values_from_demo_data(self, seeded: WorkflowRepository) -> None:
        summary = load_workflow(seeded)
        assert (summary.total_runs, summary.total_executions) == (32, 213)
        assert (summary.rework_executions, summary.runs_with_rework) == (12, 6)
        assert summary.released_runs == 23
        reached = [s.runs_reached for s in summary.stages]
        assert reached == [32, 32, 32, 28, 27, 27, 23]
        review = summary.stage(Stage.REVIEW)
        assert (review.count(StageStatus.FAILED), review.rework_executions) == (6, 6)
        assert summary.stage(Stage.TESTING).count(StageStatus.FAILED) == 4
        coding = summary.stage(Stage.CODING)
        assert coding.count(StageStatus.RUNNING) == 1
        assert all(s.records == 32 + s.rework_executions for s in summary.stages)
