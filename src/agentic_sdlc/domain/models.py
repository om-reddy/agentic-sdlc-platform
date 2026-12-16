"""Domain models for workflow runs and their related records.

These models are shared by simulated (demo) runs and live (real agent) runs. There is one
schema for both: ``execution_mode`` is the only difference, and it is stored on every record,
so any single row can be identified as simulated or live on its own.

Conventions:
- Models are immutable (``frozen``) and reject unknown fields (``extra="forbid"``), so data
  cannot be changed or polluted silently after it has been validated.
- Timestamps must be timezone-aware; the platform uses UTC.
- Identifiers are opaque strings. Simulated records use readable, deterministic IDs
  (for example ``run_sim_0001``); live records will use generated unique IDs.
"""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

NonEmptyStr = Annotated[str, Field(min_length=1)]


class ExecutionMode(StrEnum):
    """Whether a record comes from synthetic demo data or a real agent execution."""

    SIMULATED = "simulated"
    LIVE = "live"


class Priority(StrEnum):
    """Business priority of a feature request."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class RunStatus(StrEnum):
    """Overall state of a workflow run."""

    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    REJECTED = "rejected"

    @property
    def is_terminal(self) -> bool:
        """True when the run has finished and will not change again."""
        return self in (RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.REJECTED)


class Stage(StrEnum):
    """SDLC stages, declared in workflow order."""

    INTAKE = "intake"
    REQUIREMENTS = "requirements"
    DESIGN = "design"
    CODING = "coding"
    REVIEW = "review"
    TESTING = "testing"
    RELEASE = "release"


STAGE_ORDER: tuple[Stage, ...] = tuple(Stage)
"""Stages in the order a run moves through them."""


class StageStatus(StrEnum):
    """State of one stage execution within a run."""

    PENDING = "pending"  # not reached yet; the run is still in progress
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"  # includes "changes requested" by review, which triggers rework
    SKIPPED = "skipped"  # never executed because the run ended earlier


class AgentRole(StrEnum):
    """Who performed an action: the orchestrator or one of the specialized agents."""

    ORCHESTRATOR = "orchestrator"
    REQUIREMENTS = "requirements_agent"
    ARCHITECTURE = "architecture_agent"
    CODING = "coding_agent"
    REVIEW = "review_agent"
    TEST = "test_agent"


class EventType(StrEnum):
    """Kinds of entries in a run's activity log."""

    STARTED = "started"
    TOOL_CALL = "tool_call"
    COMPLETED = "completed"
    FAILED = "failed"
    REWORK_REQUESTED = "rework_requested"
    APPROVAL_REQUESTED = "approval_requested"


class ApprovalOutcome(StrEnum):
    """Result of a human approval gate."""

    APPROVED = "approved"
    REJECTED = "rejected"


class ArtifactType(StrEnum):
    """Kinds of documents and outputs produced during a run."""

    REQUIREMENTS = "requirements"
    DESIGN = "design"
    CODE_DIFF = "code_diff"
    REVIEW_REPORT = "review_report"
    TEST_REPORT = "test_report"
    RELEASE_NOTES = "release_notes"


def _ensure_ordered(start: datetime | None, end: datetime | None, what: str) -> None:
    if start is not None and end is not None and end < start:
        raise ValueError(f"{what}: finished_at must not be earlier than started_at")


class DomainModel(BaseModel):
    """Base class for all domain models: immutable and strict about unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    @field_validator("*", mode="after")
    @classmethod
    def _normalize_to_utc(cls, value: object) -> object:
        # Store every timestamp in UTC. Timestamps are saved as ISO 8601 text, and text only
        # sorts and compares correctly (for date filters) when all values share one time zone.
        if isinstance(value, datetime) and value.tzinfo is not None:
            return value.astimezone(UTC)
        return value


class FeatureRequest(DomainModel):
    """A request for a new capability: the input to a workflow run."""

    id: NonEmptyStr
    title: Annotated[str, Field(min_length=1, max_length=200)]
    summary: NonEmptyStr
    requested_by: NonEmptyStr
    priority: Priority
    execution_mode: ExecutionMode
    created_at: AwareDatetime


class WorkflowRun(DomainModel):
    """One execution of the SDLC workflow for a feature request."""

    id: NonEmptyStr
    feature_request_id: NonEmptyStr
    status: RunStatus
    execution_mode: ExecutionMode
    started_at: AwareDatetime
    finished_at: AwareDatetime | None = None
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def _check_timing(self) -> Self:
        # A finished run must say when it finished; an unfinished run must not.
        if self.status.is_terminal and self.finished_at is None:
            raise ValueError(f"a {self.status} run must have finished_at")
        if not self.status.is_terminal and self.finished_at is not None:
            raise ValueError(f"a {self.status} run must not have finished_at")
        _ensure_ordered(self.started_at, self.finished_at, "run")
        return self


# Which timestamps each stage status requires: (has started_at, has finished_at).
_STAGE_TIMING_RULES: dict[StageStatus, tuple[bool, bool]] = {
    StageStatus.PENDING: (False, False),
    StageStatus.SKIPPED: (False, False),
    StageStatus.RUNNING: (True, False),
    StageStatus.SUCCEEDED: (True, True),
    StageStatus.FAILED: (True, True),
}


class StageExecution(DomainModel):
    """One attempt at one stage of a run. Rework creates a new attempt of the same stage."""

    id: NonEmptyStr
    run_id: NonEmptyStr
    stage: Stage
    status: StageStatus
    agent_role: AgentRole
    execution_mode: ExecutionMode
    attempt: int = Field(default=1, ge=1)
    started_at: AwareDatetime | None = None
    finished_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def _check_timing(self) -> Self:
        needs_start, needs_finish = _STAGE_TIMING_RULES[self.status]
        if (self.started_at is not None) != needs_start:
            rule = "must" if needs_start else "must not"
            raise ValueError(f"a {self.status} stage {rule} have started_at")
        if (self.finished_at is not None) != needs_finish:
            rule = "must" if needs_finish else "must not"
            raise ValueError(f"a {self.status} stage {rule} have finished_at")
        _ensure_ordered(self.started_at, self.finished_at, "stage")
        return self


class AgentEvent(DomainModel):
    """One entry in a run's activity log, such as a tool call or a stage completing."""

    id: NonEmptyStr
    run_id: NonEmptyStr
    stage: Stage
    agent_role: AgentRole
    event_type: EventType
    message: NonEmptyStr
    execution_mode: ExecutionMode
    occurred_at: AwareDatetime
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    duration_ms: int | None = Field(default=None, ge=0)


class ApprovalDecision(DomainModel):
    """A human decision at an approval gate."""

    id: NonEmptyStr
    run_id: NonEmptyStr
    stage: Stage
    outcome: ApprovalOutcome
    reviewer: NonEmptyStr
    comment: str = ""
    execution_mode: ExecutionMode
    decided_at: AwareDatetime


class Artifact(DomainModel):
    """A document or output produced by a stage, such as requirements or a code diff."""

    id: NonEmptyStr
    run_id: NonEmptyStr
    stage: Stage
    artifact_type: ArtifactType
    title: NonEmptyStr
    content: NonEmptyStr
    execution_mode: ExecutionMode
    created_at: AwareDatetime


ChildRecord = StageExecution | AgentEvent | ApprovalDecision | Artifact
"""Records that belong to exactly one run."""


class RunDetail(DomainModel):
    """A run with all of its related records: the unit the dashboard displays.

    Validation guarantees the records belong together: the same run, the matching feature
    request, and the same execution mode throughout, so simulated and live data can never
    be mixed inside one run.
    """

    run: WorkflowRun
    feature_request: FeatureRequest
    stages: tuple[StageExecution, ...] = ()
    events: tuple[AgentEvent, ...] = ()
    approvals: tuple[ApprovalDecision, ...] = ()
    artifacts: tuple[Artifact, ...] = ()

    @property
    def children(self) -> tuple[ChildRecord, ...]:
        """All records that belong to this run, in one sequence."""
        return (*self.stages, *self.events, *self.approvals, *self.artifacts)

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        run = self.run
        if self.feature_request.id != run.feature_request_id:
            raise ValueError(
                f"run {run.id} refers to feature request {run.feature_request_id}, "
                f"not {self.feature_request.id}"
            )
        records: list[FeatureRequest | ChildRecord] = [self.feature_request, *self.children]
        for record in records:
            if record.execution_mode != run.execution_mode:
                raise ValueError(
                    f"record {record.id} is {record.execution_mode}, "
                    f"but run {run.id} is {run.execution_mode}"
                )
        for child in self.children:
            if child.run_id != run.id:
                raise ValueError(f"record {child.id} belongs to run {child.run_id}, not {run.id}")
        return self
