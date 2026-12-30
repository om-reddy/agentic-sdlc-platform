"""Helpers that build small, valid domain records for tests (fictional Acme Bookstore data)."""

from datetime import UTC, date, datetime, timedelta
from typing import Any

from agentic_sdlc.domain.budget import TokenCounts, UsageReport
from agentic_sdlc.domain.models import (
    AgentEvent,
    AgentRole,
    ApprovalDecision,
    ApprovalOutcome,
    Artifact,
    ArtifactType,
    AttemptTrigger,
    ChargeBasis,
    EventType,
    ExecutionMode,
    FeatureRequest,
    Priority,
    RunDetail,
    RunStatus,
    Stage,
    StageExecution,
    StageStatus,
    WorkflowRun,
    hash_content,
)
from agentic_sdlc.storage.run_store import (
    CompletedAttempt,
    NewArtifact,
    NewAttempt,
    NewRun,
    StoppedAttempt,
)

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
FIXED_DATE = date(2026, 12, 15)  # web tests never depend on the real current date


def make_feature_request(**overrides: Any) -> FeatureRequest:
    data: dict[str, Any] = {
        "id": "fr_test",
        "title": "Customer wishlist",
        "summary": "Let customers save books to a wishlist.",
        "requested_by": "Storefront Product",
        "priority": Priority.HIGH,
        "execution_mode": ExecutionMode.SIMULATED,
        "created_at": T0,
    }
    data.update(overrides)
    return FeatureRequest(**data)


def make_run_detail(
    run_id: str = "run_test",
    *,
    feature_request: FeatureRequest | None = None,
    started_at: datetime = T0,
) -> RunDetail:
    """A small succeeded simulated run: two stages, three events, one approval and one artifact."""
    fr = feature_request or make_feature_request()
    mode = ExecutionMode.SIMULATED
    t1 = started_at + timedelta(minutes=5)
    t2 = started_at + timedelta(minutes=20)
    return RunDetail(
        run=WorkflowRun(
            id=run_id,
            feature_request_id=fr.id,
            status=RunStatus.SUCCEEDED,
            execution_mode=mode,
            started_at=started_at,
            finished_at=t2,
            input_tokens=1200,
            output_tokens=300,
            estimated_cost_usd=0.0081,
        ),
        feature_request=fr,
        stages=(
            StageExecution(
                id=f"{run_id}_stg_01",
                run_id=run_id,
                stage=Stage.INTAKE,
                status=StageStatus.SUCCEEDED,
                agent_role=AgentRole.ORCHESTRATOR,
                execution_mode=mode,
                started_at=started_at,
                finished_at=t1,
            ),
            StageExecution(
                id=f"{run_id}_stg_02",
                run_id=run_id,
                stage=Stage.REQUIREMENTS,
                status=StageStatus.SUCCEEDED,
                agent_role=AgentRole.REQUIREMENTS,
                execution_mode=mode,
                started_at=t1,
                finished_at=t2,
            ),
        ),
        events=(
            AgentEvent(
                id=f"{run_id}_evt_001",
                run_id=run_id,
                stage=Stage.REQUIREMENTS,
                agent_role=AgentRole.REQUIREMENTS,
                event_type=EventType.STARTED,
                message="requirements agent started requirements",
                execution_mode=mode,
                occurred_at=t1,
            ),
            AgentEvent(
                id=f"{run_id}_evt_002",
                run_id=run_id,
                stage=Stage.REQUIREMENTS,
                agent_role=AgentRole.REQUIREMENTS,
                event_type=EventType.TOOL_CALL,
                message="read_file acme_bookstore/README.md",
                execution_mode=mode,
                occurred_at=t1 + timedelta(seconds=30),
                input_tokens=1200,
                output_tokens=300,
                duration_ms=850,
            ),
            AgentEvent(
                id=f"{run_id}_evt_003",
                run_id=run_id,
                stage=Stage.REQUIREMENTS,
                agent_role=AgentRole.REQUIREMENTS,
                event_type=EventType.COMPLETED,
                message="requirements completed",
                execution_mode=mode,
                occurred_at=t2,
            ),
        ),
        approvals=(
            ApprovalDecision(
                id=f"{run_id}_apr_01",
                run_id=run_id,
                stage=Stage.REQUIREMENTS,
                outcome=ApprovalOutcome.APPROVED,
                reviewer="Engineering Lead",
                comment="Approved.",
                execution_mode=mode,
                decided_at=t2,
            ),
        ),
        artifacts=(
            Artifact(
                id=f"{run_id}_art_01",
                run_id=run_id,
                stage=Stage.REQUIREMENTS,
                artifact_type=ArtifactType.REQUIREMENTS,
                title="Requirements: Customer wishlist",
                content="# Requirements\n- US-1: save a book to a wishlist",
                execution_mode=mode,
                created_at=t2,
            ),
        ),
    )


# ----- Live records (Step 4.3) ------------------------------------------------------------
# The defaults describe a run whose requirements attempt has just started.


def make_live_feature_request(**overrides: Any) -> FeatureRequest:
    return make_feature_request(**{"execution_mode": ExecutionMode.LIVE, **overrides})


def make_live_run(**overrides: Any) -> WorkflowRun:
    data: dict[str, Any] = {
        "id": "run_live",
        "feature_request_id": "fr_test",
        "status": RunStatus.RUNNING,
        "execution_mode": ExecutionMode.LIVE,
        "started_at": T0,
        "updated_at": T0,
        "workflow_version": "1",
        "max_attempts_per_step": 3,
        "token_budget": 200_000,
        "min_output_tokens": 2_000,
    }
    return WorkflowRun(**{**data, **overrides})


NO_USAGE: dict[str, Any] = {
    "input_tokens": 0,
    "output_tokens": 0,
    "cache_read_input_tokens": 0,
    "cache_creation_input_tokens": 0,
}

SUCCEEDED: dict[str, Any] = {
    "status": StageStatus.SUCCEEDED,
    "finished_at": T0 + timedelta(minutes=2),
    "model": "test-model",
    "input_tokens": 1_000,
    "output_tokens": 500,
    "open_reserved_tokens": 0,
    "charged_tokens": 1_500,
    "charge_basis": ChargeBasis.MEASURED,
}
"""Changes that complete the default live attempt."""

TIMED_OUT: dict[str, Any] = {
    "status": StageStatus.FAILED,
    "finished_at": T0 + timedelta(minutes=2),
    "error_code": "timeout",
    "input_tokens": 1_000,
    "output_tokens": 500,
    "open_reserved_tokens": 9_000,
    "charged_tokens": 10_500,
    "charge_basis": ChargeBasis.CONSERVATIVE,
}
"""Changes that end the default live attempt with one request of unknown usage."""

KILLED: dict[str, Any] = {
    "status": StageStatus.INTERRUPTED,
    "finished_at": T0 + timedelta(minutes=2),
    "error_code": "interrupted",
    "charged_tokens": 100_000,
    "charge_basis": ChargeBasis.CONSERVATIVE,
}
"""Changes that end the default live attempt after a crash: no totals, so the allowance."""


def make_live_attempt(**overrides: Any) -> StageExecution:
    data: dict[str, Any] = {
        "id": "att_1",
        "run_id": "run_live",
        "stage": Stage.REQUIREMENTS,
        "status": StageStatus.RUNNING,
        "agent_role": AgentRole.REQUIREMENTS,
        "execution_mode": ExecutionMode.LIVE,
        "attempt": 1,
        "started_at": T0 + timedelta(minutes=1),
        "trigger_kind": AttemptTrigger.FIRST,
        "workspace_id": "1" * 32,
        "prompt_version": "requirements-test",
        "allowance_tokens": 100_000,
        **NO_USAGE,
    }
    return StageExecution(**{**data, **overrides})


def make_live_artifact(**overrides: Any) -> Artifact:
    content = overrides.get("content", '{"summary": "wishlist"}')
    data: dict[str, Any] = {
        "id": "art_1",
        "run_id": "run_live",
        "stage": Stage.REQUIREMENTS,
        "artifact_type": ArtifactType.REQUIREMENTS,
        "title": "Requirements: Customer wishlist",
        "content": content,
        "execution_mode": ExecutionMode.LIVE,
        "created_at": T0 + timedelta(minutes=2),
        "feature_request_id": "fr_test",
        "execution_id": "att_1",
        "content_version": 1,
        "schema_version": "requirements/1",
        "content_sha256": hash_content(content),
    }
    return Artifact(**{**data, **overrides})


# ----- Run store input (Step 4.4) ---------------------------------------------------------


def make_new_run(**overrides: Any) -> NewRun:
    data: dict[str, Any] = {
        "run_id": "run_live",
        "feature_request_id": "fr_test",
        "intake_attempt_id": "att_intake",
        "title": "Customer wishlist",
        "summary": "Let customers save books to a wishlist.",
        "requested_by": "Storefront Product",
        "priority": Priority.HIGH,
        "workflow_version": "1",
        "max_attempts_per_step": 3,
        "token_budget": 200_000,
        "min_output_tokens": 2_000,
    }
    return NewRun(**{**data, **overrides})


def make_new_attempt(number: int = 1, **overrides: Any) -> NewAttempt:
    """The given attempt at the requirements step. Its IDs differ for each number."""
    data: dict[str, Any] = {
        "attempt_id": f"att_{number}",
        "run_id": "run_live",
        "stage": Stage.REQUIREMENTS,
        "attempt": number,
        "agent_role": AgentRole.REQUIREMENTS,
        "workspace_id": f"{number:032x}",
        "prompt_version": "requirements-test",
        "agent_token_limit": 100_000,
    }
    return NewAttempt(**{**data, **overrides})


def make_counts(
    input_tokens: int = 0, output_tokens: int = 0, cache_read: int = 0, cache_creation: int = 0
) -> TokenCounts:
    return TokenCounts(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=cache_creation,
    )


def make_stop(
    number: int = 1,
    *,
    usage: TokenCounts | None = None,
    open_reserved: int | None = None,
    **overrides: Any,
) -> StoppedAttempt:
    """The end of the given attempt. By default nothing is known about its usage."""
    data: dict[str, Any] = {
        "attempt_id": f"att_{number}",
        "status": StageStatus.FAILED,
        "error_code": "timeout",
        "report": UsageReport(usage=usage, open_reserved_tokens=open_reserved),
    }
    return StoppedAttempt(**{**data, **overrides})


def make_new_artifact(**overrides: Any) -> NewArtifact:
    data: dict[str, Any] = {
        "artifact_id": "art_1",
        "artifact_type": ArtifactType.REQUIREMENTS,
        "title": "Requirements: Customer wishlist",
        "content": '{"summary": "wishlist"}',
        "schema_version": "requirements/1",
    }
    return NewArtifact(**{**data, **overrides})


DESIGN: dict[str, Any] = {
    "artifact_id": "art_2",
    "artifact_type": ArtifactType.DESIGN,
    "title": "Design: Customer wishlist",
    "schema_version": "design/1",
}
"""Changes that turn the default new artifact into that of a second step."""


def make_complete(
    number: int = 1,
    *,
    usage: TokenCounts | None = None,
    open_reserved: int | None = 0,
    artifact: dict[str, Any] | None = None,
    **overrides: Any,
) -> CompletedAttempt:
    """The success of the given attempt, by default at the last step."""
    data: dict[str, Any] = {
        "attempt_id": f"att_{number}",
        "model": "test-model",
        "report": UsageReport(
            usage=usage or make_counts(1_000, 500), open_reserved_tokens=open_reserved
        ),
        "artifact": make_new_artifact(**(artifact or {})),
        "last_step": True,
    }
    return CompletedAttempt(**{**data, **overrides})
