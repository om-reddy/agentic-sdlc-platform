"""Deterministic generator and loader for synthetic (simulated) demo data.

Determinism: the same seed, run count and end time always produce identical records, so
tests are repeatable and the public demo always shows the same data. All randomness comes
from one ``random.Random(seed)`` instance; nothing reads the clock or global random state.

Honesty: every record is marked ``execution_mode = simulated``. Token counts and costs are
plausible but invented; costs use illustrative prices, not published pricing.

Usage:
    uv run python -m agentic_sdlc.demo.seed --db data/demo.sqlite3
"""

import argparse
import random
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Literal

from agentic_sdlc.demo import scenarios
from agentic_sdlc.demo.scenarios import SCENARIOS, Scenario
from agentic_sdlc.domain.models import (
    STAGE_ORDER,
    AgentEvent,
    AgentRole,
    ApprovalDecision,
    ApprovalOutcome,
    Artifact,
    ArtifactType,
    AttemptTrigger,
    EventType,
    ExecutionMode,
    FeatureRequest,
    RunDetail,
    RunStatus,
    Stage,
    StageExecution,
    StageStatus,
    WorkflowRun,
)
from agentic_sdlc.storage.repository import WorkflowRepository
from agentic_sdlc.storage.schema import DatabaseKind, initialize_schema, open_database

DEFAULT_SEED = 42
DEFAULT_RUN_COUNT = 32
DEFAULT_END = datetime(2026, 12, 15, 17, 0, tzinfo=UTC)
WINDOW = timedelta(days=30)
MIN_RUN_COUNT = 10

# Illustrative prices per million tokens, used ONLY to give simulated runs a plausible cost.
# They are not published prices; real cost tracking (roadmap Stage 8) uses dated pricing data.
ILLUSTRATIVE_INPUT_USD_PER_MTOK = 3.0
ILLUSTRATIVE_OUTPUT_USD_PER_MTOK = 15.0

SIMULATED = ExecutionMode.SIMULATED

Plan = Literal["success", "rework", "failed_tests", "rejected_design", "running", "awaiting"]
"""How a generated run unfolds."""


@dataclass(frozen=True)
class StageProfile:
    """Typical behaviour of one stage: who runs it, how long it takes, how many tokens."""

    agent: AgentRole
    duration_s: tuple[int, int]
    input_tokens: tuple[int, int]  # (0, 0) for the orchestrator, which makes no model calls
    output_tokens: tuple[int, int]
    tool_calls: tuple[str, ...]  # message templates; {module} and {title} are filled in


PROFILES: dict[Stage, StageProfile] = {
    Stage.INTAKE: StageProfile(
        AgentRole.ORCHESTRATOR, (5, 30), (0, 0), (0, 0),
        ("validate_request: checked title, summary and priority",),
    ),
    Stage.REQUIREMENTS: StageProfile(
        AgentRole.REQUIREMENTS, (120, 600), (2_000, 6_000), (800, 2_500),
        ("list_files acme_bookstore/", "read_file acme_bookstore/README.md"),
    ),
    Stage.DESIGN: StageProfile(
        AgentRole.ARCHITECTURE, (180, 900), (4_000, 12_000), (1_500, 4_000),
        ("read_file acme_bookstore/catalog/models.py", "read_file acme_bookstore/api/routes.py"),
    ),
    Stage.CODING: StageProfile(
        AgentRole.CODING, (300, 1_500), (8_000, 25_000), (3_000, 9_000),
        (
            "write_file acme_bookstore/{module}/models.py",
            "write_file acme_bookstore/{module}/service.py",
            "write_file tests/{module}/test_service.py",
        ),
    ),
    Stage.REVIEW: StageProfile(
        AgentRole.REVIEW, (120, 600), (6_000, 15_000), (800, 2_500),
        ("read_file acme_bookstore/{module}/service.py",),
    ),
    Stage.TESTING: StageProfile(
        AgentRole.TEST, (60, 400), (2_000, 5_000), (500, 1_500),
        ("run_tests tests/{module}",),
    ),
    Stage.RELEASE: StageProfile(
        AgentRole.ORCHESTRATOR, (10, 60), (0, 0), (0, 0),
        ("prepare_release_notes: {title}",),
    ),
}  # fmt: skip


@dataclass(frozen=True)
class DemoData:
    """Everything the generator produces, ready to store."""

    feature_requests: tuple[FeatureRequest, ...]
    runs: tuple[RunDetail, ...]


@dataclass(frozen=True)
class SeedSummary:
    """How many records of each kind were stored."""

    feature_requests: int
    runs: int
    stages: int
    events: int
    approvals: int
    artifacts: int


class _RunBuilder:
    """Builds one simulated run step by step, advancing a simulated clock."""

    def __init__(
        self,
        rng: random.Random,
        run_number: int,
        scenario: Scenario,
        feature_request: FeatureRequest,
        start: datetime,
    ) -> None:
        self.rng = rng
        self.run_id = f"run_sim_{run_number:04d}"
        self.scenario = scenario
        self.feature_request = feature_request
        self.start = start
        self.now = start
        self.stages: list[StageExecution] = []
        self.events: list[AgentEvent] = []
        self.approvals: list[ApprovalDecision] = []
        self.artifacts: list[Artifact] = []

    # ----- Building blocks ----------------------------------------------------------------

    def _advance(self, low_s: int, high_s: int) -> None:
        self.now += timedelta(seconds=self.rng.randint(low_s, high_s))

    def _tokens(self, bounds: tuple[int, int], parts: int) -> int:
        low, high = bounds
        return 0 if high == 0 else self.rng.randint(low, high) // parts

    def _event(
        self,
        stage: Stage,
        event_type: EventType,
        message: str,
        *,
        agent: AgentRole | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        duration_ms: int | None = None,
    ) -> None:
        self.events.append(
            AgentEvent(
                id=f"{self.run_id}_evt_{len(self.events) + 1:03d}",
                run_id=self.run_id,
                stage=stage,
                agent_role=agent or PROFILES[stage].agent,
                event_type=event_type,
                message=message,
                execution_mode=SIMULATED,
                occurred_at=self.now,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                duration_ms=duration_ms,
            )
        )

    def run_stage(
        self,
        stage: Stage,
        *,
        outcome: StageStatus = StageStatus.SUCCEEDED,
        attempt: int = 1,
        result_message: str | None = None,
        artifact: tuple[ArtifactType, str, str] | None = None,
    ) -> None:
        """Simulate one stage execution ending in ``outcome`` (succeeded, failed or running)."""
        profile = PROFILES[stage]
        label = profile.agent.value.replace("_", " ")
        started = self.now
        parts = len(profile.tool_calls) + 1  # tokens are spread over tool calls + completion
        self._event(stage, EventType.STARTED, f"{label} started {stage} (attempt {attempt})")

        for template in profile.tool_calls:
            self._advance(5, 90)
            message = template.format(module=self.scenario.module, title=self.scenario.title)
            self._event(
                stage,
                EventType.TOOL_CALL,
                message,
                input_tokens=self._tokens(profile.input_tokens, parts),
                output_tokens=self._tokens(profile.output_tokens, parts),
                duration_ms=self.rng.randint(200, 4_000),
            )

        if outcome is StageStatus.RUNNING:
            self.stages.append(self._stage_record(stage, outcome, attempt, started, None))
            return

        self._advance(*profile.duration_s)
        succeeded = outcome is StageStatus.SUCCEEDED
        self._event(
            stage,
            EventType.COMPLETED if succeeded else EventType.FAILED,
            result_message or f"{stage} {'completed' if succeeded else 'failed'}",
            input_tokens=self._tokens(profile.input_tokens, parts),
            output_tokens=self._tokens(profile.output_tokens, parts),
            duration_ms=int((self.now - started).total_seconds() * 1000),
        )
        self.stages.append(self._stage_record(stage, outcome, attempt, started, self.now))
        if artifact is not None:
            artifact_type, title, content = artifact
            self.artifacts.append(
                Artifact(
                    id=f"{self.run_id}_art_{len(self.artifacts) + 1:02d}",
                    run_id=self.run_id,
                    stage=stage,
                    artifact_type=artifact_type,
                    title=title,
                    content=content,
                    execution_mode=SIMULATED,
                    created_at=self.now,
                )
            )

    def _stage_record(
        self,
        stage: Stage,
        status: StageStatus,
        attempt: int,
        started: datetime | None,
        finished: datetime | None,
    ) -> StageExecution:
        return StageExecution(
            id=f"{self.run_id}_stg_{len(self.stages) + 1:02d}",
            run_id=self.run_id,
            stage=stage,
            status=status,
            agent_role=PROFILES[stage].agent,
            execution_mode=SIMULATED,
            attempt=attempt,
            started_at=started,
            finished_at=finished,
            # Every repeated stage in the demo is rework: simulated runs never crash.
            trigger_kind=AttemptTrigger.FIRST if attempt == 1 else AttemptTrigger.REWORK,
        )

    def approval(self, stage: Stage, outcome: ApprovalOutcome, reviewer: str, comment: str) -> None:
        """Request a human approval, wait a plausible time, and record the decision."""
        self._event(
            stage,
            EventType.APPROVAL_REQUESTED,
            f"{stage} approval requested from {reviewer}",
            agent=AgentRole.ORCHESTRATOR,
        )
        self._advance(600, 14_400)  # humans respond in 10 minutes to 4 hours
        self.approvals.append(
            ApprovalDecision(
                id=f"{self.run_id}_apr_{len(self.approvals) + 1:02d}",
                run_id=self.run_id,
                stage=stage,
                outcome=outcome,
                reviewer=reviewer,
                comment=comment,
                execution_mode=SIMULATED,
                decided_at=self.now,
            )
        )

    def finish(self, status: RunStatus, remaining: StageStatus) -> RunDetail:
        """Mark stages that never started, total the tokens, and assemble the run."""
        started_stages = {s.stage for s in self.stages}
        for stage in STAGE_ORDER:
            if stage not in started_stages:
                self.stages.append(self._stage_record(stage, remaining, 1, None, None))

        input_tokens = sum(e.input_tokens for e in self.events)
        output_tokens = sum(e.output_tokens for e in self.events)
        cost = (
            input_tokens / 1_000_000 * ILLUSTRATIVE_INPUT_USD_PER_MTOK
            + output_tokens / 1_000_000 * ILLUSTRATIVE_OUTPUT_USD_PER_MTOK
        )
        run = WorkflowRun(
            id=self.run_id,
            feature_request_id=self.feature_request.id,
            status=status,
            execution_mode=SIMULATED,
            started_at=self.start,
            finished_at=self.now if status.is_terminal else None,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=round(cost, 4),
        )
        return RunDetail(
            run=run,
            feature_request=self.feature_request,
            stages=tuple(self.stages),
            events=tuple(self.events),
            approvals=tuple(self.approvals),
            artifacts=tuple(self.artifacts),
        )

    # ----- The workflow -------------------------------------------------------------------

    def build(self, plan: Plan) -> RunDetail:
        """Walk through the SDLC workflow, branching according to ``plan``."""
        s = self.scenario
        self.run_stage(Stage.INTAKE)
        self.run_stage(
            Stage.REQUIREMENTS,
            artifact=(
                ArtifactType.REQUIREMENTS,
                f"Requirements: {s.title}",
                scenarios.requirements_doc(s),
            ),
        )
        self.run_stage(
            Stage.DESIGN,
            artifact=(ArtifactType.DESIGN, f"Design note: {s.title}", scenarios.design_note(s)),
        )

        if plan == "awaiting":
            self._event(
                Stage.DESIGN,
                EventType.APPROVAL_REQUESTED,
                "design approval requested from Engineering Lead",
                agent=AgentRole.ORCHESTRATOR,
            )
            return self.finish(RunStatus.AWAITING_APPROVAL, remaining=StageStatus.PENDING)
        if plan == "rejected_design":
            comment = self.rng.choice(scenarios.REJECTION_COMMENTS)
            self.approval(Stage.DESIGN, ApprovalOutcome.REJECTED, "Engineering Lead", comment)
            return self.finish(RunStatus.REJECTED, remaining=StageStatus.SKIPPED)
        self.approval(Stage.DESIGN, ApprovalOutcome.APPROVED, "Engineering Lead", "Approved.")

        if plan == "running":
            self.run_stage(Stage.CODING, outcome=StageStatus.RUNNING)
            return self.finish(RunStatus.RUNNING, remaining=StageStatus.PENDING)

        self.run_stage(
            Stage.CODING,
            artifact=(ArtifactType.CODE_DIFF, f"Code change: {s.title}", scenarios.code_diff(s)),
        )
        if plan == "rework":
            self.run_stage(
                Stage.REVIEW,
                outcome=StageStatus.FAILED,
                result_message="review requested changes",
                artifact=(
                    ArtifactType.REVIEW_REPORT,
                    f"Code review: {s.title} (attempt 1)",
                    scenarios.review_report(s, changes_requested=True, attempt=1),
                ),
            )
            self._event(
                Stage.REVIEW,
                EventType.REWORK_REQUESTED,
                "changes requested; returning the task to the coding agent",
            )
            self.run_stage(
                Stage.CODING,
                attempt=2,
                artifact=(
                    ArtifactType.CODE_DIFF,
                    f"Code change: {s.title} (revision 2)",
                    scenarios.code_diff(s, revision=2),
                ),
            )
            review_attempt = 2
        else:
            review_attempt = 1
        self.run_stage(
            Stage.REVIEW,
            attempt=review_attempt,
            artifact=(
                ArtifactType.REVIEW_REPORT,
                f"Code review: {s.title} (attempt {review_attempt})",
                scenarios.review_report(s, changes_requested=False, attempt=review_attempt),
            ),
        )

        total_tests = self.rng.randint(10, 24)
        failed_tests = self.rng.randint(1, 3) if plan == "failed_tests" else 0
        self.run_stage(
            Stage.TESTING,
            outcome=StageStatus.FAILED if failed_tests else StageStatus.SUCCEEDED,
            result_message=f"{total_tests - failed_tests} of {total_tests} tests passed",
            artifact=(
                ArtifactType.TEST_REPORT,
                f"Test report: {s.title}",
                scenarios.testing_report(s, passed=total_tests - failed_tests, failed=failed_tests),
            ),
        )
        if failed_tests:
            return self.finish(RunStatus.FAILED, remaining=StageStatus.SKIPPED)

        self.approval(
            Stage.RELEASE, ApprovalOutcome.APPROVED, "Release Manager", "Approved for release."
        )
        self.run_stage(
            Stage.RELEASE,
            artifact=(
                ArtifactType.RELEASE_NOTES,
                f"Release notes: {s.title}",
                scenarios.release_notes(s),
            ),
        )
        return self.finish(RunStatus.SUCCEEDED, remaining=StageStatus.SKIPPED)


def _plan_outcomes(rng: random.Random, run_count: int) -> list[Plan]:
    """Fixed proportions (so every outcome type always appears), in shuffled order.

    The two most recent runs are always in progress, so the dashboard shows live states.
    """
    finished = run_count - 2
    rework = round(finished * 0.20)
    failed = round(finished * 0.15)
    rejected = round(finished * 0.10)
    success = finished - rework - failed - rejected
    counts: dict[Plan, int] = {
        "success": success,
        "rework": rework,
        "failed_tests": failed,
        "rejected_design": rejected,
    }
    plans: list[Plan] = [plan for plan, count in counts.items() for _ in range(count)]
    rng.shuffle(plans)
    return [*plans, "running", "awaiting"]


def generate_demo_data(
    *, seed: int = DEFAULT_SEED, run_count: int = DEFAULT_RUN_COUNT, end: datetime = DEFAULT_END
) -> DemoData:
    """Generate simulated feature requests and runs spread over the 30 days before ``end``."""
    if run_count < MIN_RUN_COUNT:
        raise ValueError(f"run_count must be at least {MIN_RUN_COUNT}")
    if end.tzinfo is None:
        raise ValueError("end must be timezone-aware")

    rng = random.Random(seed)
    window_start = end - WINDOW

    feature_requests = {
        s.slug: FeatureRequest(
            id=f"fr_sim_{s.slug}",
            title=s.title,
            summary=s.summary,
            requested_by=s.requested_by,
            priority=s.priority,
            execution_mode=SIMULATED,
            created_at=window_start - timedelta(days=rng.randint(2, 14)),
        )
        for s in SCENARIOS
    }

    plans = _plan_outcomes(rng, run_count)

    # Finished runs start across the window, leaving the final day for them to complete.
    latest_offset_s = (WINDOW - timedelta(days=1)).total_seconds()
    offsets = sorted(rng.uniform(0, latest_offset_s) for _ in range(run_count - 2))
    starts = [window_start + timedelta(seconds=round(offset)) for offset in offsets]
    # The two in-progress runs started a few hours before ``end``.
    starts += [end - timedelta(hours=6), end - timedelta(hours=3)]

    order = list(SCENARIOS)
    rng.shuffle(order)
    runs: list[RunDetail] = []
    for index, (start, plan) in enumerate(zip(starts, plans, strict=True)):
        # The running example, the wishlist feature, is always the run currently in progress.
        scenario = SCENARIOS[0] if plan == "running" else order[index % len(order)]
        builder = _RunBuilder(rng, index + 1, scenario, feature_requests[scenario.slug], start)
        runs.append(builder.build(plan))

    return DemoData(feature_requests=tuple(feature_requests.values()), runs=tuple(runs))


def summarize(data: DemoData) -> SeedSummary:
    """Count the records in generated demo data."""
    return SeedSummary(
        feature_requests=len(data.feature_requests),
        runs=len(data.runs),
        stages=sum(len(d.stages) for d in data.runs),
        events=sum(len(d.events) for d in data.runs),
        approvals=sum(len(d.approvals) for d in data.runs),
        artifacts=sum(len(d.artifacts) for d in data.runs),
    )


def seed_database(
    conn: sqlite3.Connection,
    *,
    seed: int = DEFAULT_SEED,
    run_count: int = DEFAULT_RUN_COUNT,
    end: datetime = DEFAULT_END,
) -> SeedSummary:
    """Create the schema if needed and replace all simulated data. Safe to run repeatedly.

    Accepts only a demo database: a live one is refused, whatever its path.
    """
    initialize_schema(conn, DatabaseKind.DEMO, recreate_old_demo=True)
    data = generate_demo_data(seed=seed, run_count=run_count, end=end)
    WorkflowRepository(conn).replace_simulated_data(data.feature_requests, data.runs)
    return summarize(data)


def reference_end(reference_date: date) -> datetime:
    """The demo data's end time for a reference date: midnight UTC at the start of that day.

    Using the start of the day keeps every generated timestamp in the past, and gives the
    same data for every application start on the same date.
    """
    return datetime.combine(reference_date, time.min, tzinfo=UTC)


def prepare_database(
    path: str | Path, *, seed_demo: bool, reference_date: date
) -> SeedSummary | None:
    """Create the schema and, if ``seed_demo`` is set, refresh the simulated demo data.

    Used at application startup. Accepts only a demo database, and refuses anything else
    without changing it. A recognized demo with the old schema is recreated, but only when
    seeding is enabled. Returns the seed summary, or None when seeding is disabled.
    """
    conn = open_database(path, DatabaseKind.DEMO, recreate_old_demo=seed_demo)
    try:
        if not seed_demo:
            return None
        return seed_database(conn, end=reference_end(reference_date))
    finally:
        conn.close()


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: seed a SQLite database file with simulated demo data."""
    parser = argparse.ArgumentParser(description="Seed the database with simulated demo data.")
    parser.add_argument("--db", default="data/demo.sqlite3", help="SQLite database file path")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUN_COUNT, help="number of runs")
    args = parser.parse_args(argv)

    conn = open_database(args.db, DatabaseKind.DEMO, recreate_old_demo=True)
    try:
        summary = seed_database(conn, seed=args.seed, run_count=args.runs)
    finally:
        conn.close()

    print(f"Seeded {args.db} with SIMULATED demo data (seed={args.seed}):")
    for name, count in vars(summary).items():
        print(f"  {name:<17} {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
