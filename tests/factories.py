"""Helpers that build small, valid domain records for tests (fictional Acme Bookstore data)."""

from datetime import UTC, date, datetime, timedelta
from typing import Any

from agentic_sdlc.domain.models import (
    AgentEvent,
    AgentRole,
    ApprovalDecision,
    ApprovalOutcome,
    Artifact,
    ArtifactType,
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
        "execution_mode": ExecutionMode.LIVE,
        "created_at": T0,
    }
    data.update(overrides)
    return FeatureRequest(**data)


def make_run_detail(
    run_id: str = "run_test",
    *,
    feature_request: FeatureRequest | None = None,
    mode: ExecutionMode = ExecutionMode.LIVE,
    started_at: datetime = T0,
) -> RunDetail:
    """A small succeeded run: two stages, three events, one approval and one artifact."""
    fr = feature_request or make_feature_request(execution_mode=mode)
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
