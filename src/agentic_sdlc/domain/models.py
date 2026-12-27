"""Domain models for workflow runs and their related records.

These models are shared by simulated (demo) runs and live (real agent) runs. There is one
schema for both: ``execution_mode`` is the only difference, and it is stored on every record,
so any single row can be identified as simulated or live on its own.

Conventions:
- Models are immutable (``frozen``) and reject unknown fields (``extra="forbid"``), so data
  cannot be changed or polluted silently after it has been validated.
- Timestamps must be timezone-aware; the platform uses UTC.
- Identifiers are opaque strings. Simulated records use readable, deterministic IDs
  (for example ``run_sim_0001``); live records use generated unique IDs.
- Fields that only live records need may be empty in Python, so simulated records stay simple.
  A validator requires them when ``execution_mode`` is live, and the database does the same.

What these models check: one record on its own. Rules that need other records (an attempt's run
is still running) or earlier states (a finished run never changes) can't be checked here. The
database and, from Step 4.4, the run store enforce those.
"""

import hashlib
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

NonEmptyStr = Annotated[str, Field(min_length=1)]
# Token counts and limits decide what may be spent, so these fields accept only real integers.
# Without strict=True, Pydantic would turn True into 1 and "5" into 5. Strictness is set for
# each field, not for the whole model: dates and enums must still be read from text.
Count = Annotated[int, Field(strict=True, ge=0)]
PositiveCount = Annotated[int, Field(strict=True, ge=1)]
Cost = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]
Sha256Hex = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
# A workspace ID becomes a folder name, so only 32 hexadecimal digits are accepted.
WorkspaceId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
# A short fixed code such as "timeout". The pattern keeps exception texts and paths out.
ErrorCode = Annotated[str, Field(pattern=r"^[a-z0-9_]{1,64}$")]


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
    PAUSED = "paused"  # stopped, and a person may resume it (live runs only)
    AWAITING_APPROVAL = "awaiting_approval"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    REJECTED = "rejected"

    @property
    def is_terminal(self) -> bool:
        """True when the run has finished and will not change again."""
        return self in (RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.REJECTED)


class RunFailureReason(StrEnum):
    """Why a live run ended as failed."""

    ATTEMPTS_EXHAUSTED = "attempts_exhausted"
    BUDGET_EXHAUSTED = "budget_exhausted"
    DAMAGED_DATA = "damaged_data"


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
    INTERRUPTED = "interrupted"  # stopped by Ctrl+C or a crash (live runs only)
    SKIPPED = "skipped"  # never executed because the run ended earlier


class AttemptTrigger(StrEnum):
    """Why an attempt was started."""

    FIRST = "first"
    RECOVERY = "recovery"  # repeats an attempt that failed or was interrupted
    REWORK = "rework"  # repeats a stage because its result was not good enough


class ChargeBasis(StrEnum):
    """How an attempt's charge was determined (ADR-0011, section 7)."""

    MEASURED = "measured"  # the provider reported the usage of every request
    CONSERVATIVE = "conservative"  # some usage is unknown, so a careful estimate is charged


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


def _require_live_fields(record: BaseModel, *names: str) -> None:
    missing = [name for name in names if getattr(record, name) is None]
    if missing:
        raise ValueError(f"a live record must have {', '.join(missing)}")


class DomainModel(BaseModel):
    """Base class for all domain models: immutable and strict about unknown fields.

    ``hide_input_in_errors`` keeps rejected values, such as an idea or model output, out of a
    validation error's text and traceback. ``ValidationError.errors()`` and ``.json()`` still
    contain them, so neither may be logged.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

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
    """One execution of the SDLC workflow for a feature request.

    ``estimated_cost_usd`` is None when the cost is unknown, which isn't the same as zero.
    ``max_attempts_per_step``, ``token_budget`` and ``min_output_tokens`` are the run's limits,
    fixed when it is created. The budget left is always calculated from the attempts and never
    stored, so it can't become outdated. The attempts are authoritative: ``input_tokens`` and
    ``output_tokens`` of a run are only a summary for display, never a basis for a decision.
    """

    id: NonEmptyStr
    feature_request_id: NonEmptyStr
    status: RunStatus
    execution_mode: ExecutionMode
    started_at: AwareDatetime
    finished_at: AwareDatetime | None = None
    input_tokens: Count = 0
    output_tokens: Count = 0
    estimated_cost_usd: Cost | None = None
    updated_at: AwareDatetime | None = None
    workflow_version: NonEmptyStr | None = None
    max_attempts_per_step: PositiveCount | None = None
    token_budget: PositiveCount | None = None
    min_output_tokens: PositiveCount | None = None
    failure_reason: RunFailureReason | None = None

    @model_validator(mode="after")
    def _check_timing(self) -> Self:
        # A finished run must say when it finished; an unfinished run must not.
        if self.status.is_terminal and self.finished_at is None:
            raise ValueError(f"a {self.status} run must have finished_at")
        if not self.status.is_terminal and self.finished_at is not None:
            raise ValueError(f"a {self.status} run must not have finished_at")
        _ensure_ordered(self.started_at, self.finished_at, "run")
        return self

    @model_validator(mode="after")
    def _check_limits_and_outcome(self) -> Self:
        if (
            self.token_budget is not None
            and self.min_output_tokens is not None
            and self.token_budget < self.min_output_tokens
        ):
            raise ValueError("token_budget must not be below min_output_tokens")
        if self.failure_reason is not None and self.status is not RunStatus.FAILED:
            raise ValueError(f"a {self.status} run must not have failure_reason")
        if self.execution_mode is ExecutionMode.SIMULATED:
            if self.estimated_cost_usd is None:
                raise ValueError("a simulated run must have estimated_cost_usd")
            return self
        _require_live_fields(
            self,
            "updated_at",
            "workflow_version",
            "max_attempts_per_step",
            "token_budget",
            "min_output_tokens",
        )
        if self.status is RunStatus.FAILED:
            _require_live_fields(self, "failure_reason")
        return self


# Which timestamps each stage status requires: (has started_at, has finished_at).
_STAGE_TIMING_RULES: dict[StageStatus, tuple[bool, bool]] = {
    StageStatus.PENDING: (False, False),
    StageStatus.SKIPPED: (False, False),
    StageStatus.RUNNING: (True, False),
    StageStatus.SUCCEEDED: (True, True),
    StageStatus.FAILED: (True, True),
    StageStatus.INTERRUPTED: (True, True),
}


class StageExecution(DomainModel):
    """One attempt at one stage of a run. A repeated stage is a new attempt, never a restart.

    Token fields keep three amounts apart (ADR-0011, section 7):

    - ``allowance_tokens``: the most the attempt was given, saved before any paid request.
    - The four usage fields: what the provider reported. This may be incomplete.
    - ``charged_tokens`` with ``charge_basis``: what counts against the run's budget, set once
      when the attempt ends. ``open_reserved_tokens`` holds reservations whose usage was never
      reported; None on a finished attempt means that the totals themselves were lost.
    """

    id: NonEmptyStr
    run_id: NonEmptyStr
    stage: Stage
    status: StageStatus
    agent_role: AgentRole
    execution_mode: ExecutionMode
    attempt: PositiveCount = 1
    started_at: AwareDatetime | None = None
    finished_at: AwareDatetime | None = None
    trigger_kind: AttemptTrigger | None = None
    workspace_id: WorkspaceId | None = None
    prompt_version: NonEmptyStr | None = None
    model: NonEmptyStr | None = None
    error_code: ErrorCode | None = None
    allowance_tokens: Count | None = None
    input_tokens: Count | None = None
    output_tokens: Count | None = None
    cache_read_input_tokens: Count | None = None
    cache_creation_input_tokens: Count | None = None
    open_reserved_tokens: Count | None = None
    charged_tokens: Count | None = None
    charge_basis: ChargeBasis | None = None

    @property
    def measured_tokens(self) -> int:
        """All tokens that the provider reported for this attempt."""
        return (
            (self.input_tokens or 0)
            + (self.output_tokens or 0)
            + (self.cache_read_input_tokens or 0)
            + (self.cache_creation_input_tokens or 0)
        )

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

    @model_validator(mode="after")
    def _check_trigger(self) -> Self:
        if self.trigger_kind is None:
            return self
        if (self.trigger_kind is AttemptTrigger.FIRST) != (self.attempt == 1):
            raise ValueError("trigger_kind must be first for attempt 1, and only for attempt 1")
        return self

    @model_validator(mode="after")
    def _check_charge(self) -> Self:
        if (self.charged_tokens is None) != (self.charge_basis is None):
            raise ValueError("charged_tokens and charge_basis must be set together")
        if self.charged_tokens is None:
            if self.open_reserved_tokens is not None:
                raise ValueError("open_reserved_tokens is set only together with the charge")
            return self
        if self.charge_basis is ChargeBasis.MEASURED:
            if self.open_reserved_tokens != 0:
                raise ValueError("a measured charge needs open_reserved_tokens to be 0")
            if self.charged_tokens != self.measured_tokens:
                raise ValueError("a measured charge must equal the measured usage")
            return self
        # A conservative charge may be too high, but never below what is already known.
        if self.charged_tokens < self.measured_tokens + (self.open_reserved_tokens or 0):
            raise ValueError("a conservative charge must cover usage and open reservations")
        if self.open_reserved_tokens is None and self.charged_tokens < (self.allowance_tokens or 0):
            raise ValueError("a conservative charge without totals must cover the allowance")
        return self

    @model_validator(mode="after")
    def _check_live_attempt(self) -> Self:
        stopped = self.status in (StageStatus.FAILED, StageStatus.INTERRUPTED)
        if self.error_code is not None and not stopped:
            raise ValueError(f"a {self.status} stage must not have error_code")
        if self.execution_mode is ExecutionMode.SIMULATED:
            return self
        if self.status in (StageStatus.PENDING, StageStatus.SKIPPED):
            raise ValueError(f"a live attempt cannot be {self.status}")
        _require_live_fields(
            self,
            "trigger_kind",
            "allowance_tokens",
            "input_tokens",
            "output_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        )
        if (self.status is StageStatus.RUNNING) != (self.charged_tokens is None):
            raise ValueError("a live attempt is charged when it ends, and not before")
        if stopped:
            _require_live_fields(self, "error_code")
        if self.agent_role is not AgentRole.ORCHESTRATOR:
            _require_live_fields(self, "workspace_id", "prompt_version")
            if self.allowance_tokens == 0:
                raise ValueError("a live agent attempt needs an allowance above 0")
            if self.status is StageStatus.SUCCEEDED:
                _require_live_fields(self, "model")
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
    input_tokens: Count = 0
    output_tokens: Count = 0
    duration_ms: Count | None = None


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


def hash_content(content: str) -> str:
    """The SHA-256 of an artifact's text (UTF-8), as 64 lowercase hexadecimal digits."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


class Artifact(DomainModel):
    """A document or output produced by a stage, such as requirements or a code diff.

    A live artifact's ID names exactly one version, which never changes; a correction is a new
    artifact with the next ``content_version``. ``execution_id`` is the attempt that produced it.

    The model doesn't compare ``content_sha256`` with the content: a damaged artifact must still
    load, so that the damage can be reported. The orchestrator checks it with ``hash_content``.
    """

    id: NonEmptyStr
    run_id: NonEmptyStr
    stage: Stage
    artifact_type: ArtifactType
    title: NonEmptyStr
    content: NonEmptyStr
    execution_mode: ExecutionMode
    created_at: AwareDatetime
    feature_request_id: NonEmptyStr | None = None
    execution_id: NonEmptyStr | None = None
    content_version: PositiveCount | None = None
    schema_version: NonEmptyStr | None = None  # the format of the content, as "requirements/1"
    content_sha256: Sha256Hex | None = None

    @model_validator(mode="after")
    def _check_live_artifact(self) -> Self:
        if self.execution_mode is ExecutionMode.LIVE:
            _require_live_fields(
                self,
                "feature_request_id",
                "execution_id",
                "content_version",
                "schema_version",
                "content_sha256",
            )
        return self


class LinkRelation(StrEnum):
    """How an artifact relates to its parent."""

    DERIVED_FROM = "derived_from"  # for example, a design made from requirements
    SUPERSEDES = "supersedes"  # a new version of the same artifact


class ArtifactLink(DomainModel):
    """One parent of an artifact. Both ends belong to ``feature_request_id``."""

    child_id: NonEmptyStr
    parent_id: NonEmptyStr
    feature_request_id: NonEmptyStr
    relation: LinkRelation

    @model_validator(mode="after")
    def _check_not_own_parent(self) -> Self:
        if self.child_id == self.parent_id:
            raise ValueError("an artifact cannot be its own parent")
        return self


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
