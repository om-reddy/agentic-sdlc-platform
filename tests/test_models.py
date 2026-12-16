"""Tests for domain model validation rules and the relationships between records."""

from datetime import datetime, timedelta
from typing import Any

import pytest
from pydantic import ValidationError

from agentic_sdlc.domain.models import (
    STAGE_ORDER,
    AgentRole,
    ExecutionMode,
    FeatureRequest,
    RunDetail,
    RunStatus,
    Stage,
    StageExecution,
    StageStatus,
    WorkflowRun,
)
from factories import T0, make_feature_request, make_run_detail


def run_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": "run_x",
        "feature_request_id": "fr_test",
        "status": RunStatus.SUCCEEDED,
        "execution_mode": ExecutionMode.LIVE,
        "started_at": T0,
        "finished_at": T0 + timedelta(hours=1),
    }
    data.update(overrides)
    return data


def stage_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": "stg_x",
        "run_id": "run_x",
        "stage": Stage.CODING,
        "agent_role": AgentRole.CODING,
        "execution_mode": ExecutionMode.LIVE,
    }
    data.update(overrides)
    return data


class TestEnumsAndBasics:
    def test_execution_mode_supports_simulated_and_live(self) -> None:
        assert {m.value for m in ExecutionMode} == {"simulated", "live"}

    def test_stage_order_follows_the_sdlc(self) -> None:
        assert STAGE_ORDER[0] is Stage.INTAKE
        assert STAGE_ORDER[-1] is Stage.RELEASE
        assert len(STAGE_ORDER) == 7

    def test_terminal_statuses(self) -> None:
        terminal = {s for s in RunStatus if s.is_terminal}
        assert terminal == {RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.REJECTED}

    def test_text_values_are_parsed_into_enums(self) -> None:
        run = WorkflowRun.model_validate(run_data(status="failed", execution_mode="simulated"))
        assert run.status is RunStatus.FAILED
        assert run.execution_mode is ExecutionMode.SIMULATED

    def test_unknown_execution_mode_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            WorkflowRun.model_validate(run_data(execution_mode="pretend"))

    def test_naive_timestamps_are_rejected(self) -> None:
        with pytest.raises(ValidationError, match="timezone"):
            make_feature_request(created_at=datetime(2026, 12, 1, 9, 0))

    def test_unknown_fields_are_rejected(self) -> None:
        with pytest.raises(ValidationError, match="Extra inputs"):
            make_feature_request(colour="blue")

    def test_records_are_immutable(self) -> None:
        feature_request = make_feature_request()
        with pytest.raises(ValidationError, match="frozen"):
            feature_request.title = "Changed"  # type: ignore[misc]

    def test_empty_text_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            make_feature_request(title="")


class TestWorkflowRunRules:
    def test_finished_run_requires_finished_at(self) -> None:
        with pytest.raises(ValidationError, match="must have finished_at"):
            WorkflowRun.model_validate(run_data(finished_at=None))

    def test_running_run_must_not_have_finished_at(self) -> None:
        with pytest.raises(ValidationError, match="must not have finished_at"):
            WorkflowRun.model_validate(run_data(status=RunStatus.RUNNING))

    def test_finish_before_start_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="earlier than started_at"):
            WorkflowRun.model_validate(run_data(finished_at=T0 - timedelta(minutes=1)))

    def test_negative_tokens_are_rejected(self) -> None:
        with pytest.raises(ValidationError):
            WorkflowRun.model_validate(run_data(input_tokens=-1))


class TestStageExecutionRules:
    @pytest.mark.parametrize("status", [StageStatus.PENDING, StageStatus.SKIPPED])
    def test_unstarted_stages_have_no_timestamps(self, status: StageStatus) -> None:
        StageExecution.model_validate(stage_data(status=status))  # valid
        with pytest.raises(ValidationError, match="must not have started_at"):
            StageExecution.model_validate(stage_data(status=status, started_at=T0))

    def test_running_stage_has_start_but_no_finish(self) -> None:
        StageExecution.model_validate(stage_data(status=StageStatus.RUNNING, started_at=T0))
        with pytest.raises(ValidationError, match="must have started_at"):
            StageExecution.model_validate(stage_data(status=StageStatus.RUNNING))

    def test_completed_stage_needs_both_timestamps(self) -> None:
        with pytest.raises(ValidationError, match="must have finished_at"):
            StageExecution.model_validate(stage_data(status=StageStatus.SUCCEEDED, started_at=T0))

    def test_attempt_starts_at_one(self) -> None:
        with pytest.raises(ValidationError):
            StageExecution.model_validate(stage_data(status=StageStatus.PENDING, attempt=0))


class TestRunDetailRelationships:
    def test_valid_detail_groups_all_children(self) -> None:
        detail = make_run_detail()
        assert len(detail.children) == 2 + 3 + 1 + 1

    def test_feature_request_must_match_the_run(self) -> None:
        detail = make_run_detail()
        other = make_feature_request(id="fr_other")
        with pytest.raises(ValidationError, match="refers to feature request"):
            RunDetail(run=detail.run, feature_request=other)

    def test_child_records_must_belong_to_the_run(self) -> None:
        detail = make_run_detail()
        stray = detail.stages[0].model_copy(update={"run_id": "run_other"})
        with pytest.raises(ValidationError, match="belongs to run run_other"):
            RunDetail(run=detail.run, feature_request=detail.feature_request, stages=(stray,))

    def test_simulated_and_live_records_cannot_mix(self) -> None:
        live = make_run_detail(mode=ExecutionMode.LIVE)
        simulated_event = live.events[0].model_copy(
            update={"execution_mode": ExecutionMode.SIMULATED}
        )
        with pytest.raises(ValidationError, match="is simulated, but run run_test is live"):
            RunDetail(run=live.run, feature_request=live.feature_request, events=(simulated_event,))

    def test_feature_request_mode_must_match_the_run(self) -> None:
        live = make_run_detail(mode=ExecutionMode.LIVE)
        simulated_fr: FeatureRequest = live.feature_request.model_copy(
            update={"execution_mode": ExecutionMode.SIMULATED}
        )
        with pytest.raises(ValidationError, match="is simulated"):
            RunDetail(run=live.run, feature_request=simulated_fr)
