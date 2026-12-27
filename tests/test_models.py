"""Tests for domain model validation rules and the relationships between records."""

from datetime import datetime, timedelta
from typing import Any

import pytest
from pydantic import ValidationError

from agentic_sdlc.domain.models import (
    STAGE_ORDER,
    AgentRole,
    Artifact,
    ArtifactLink,
    AttemptTrigger,
    DomainModel,
    ExecutionMode,
    LinkRelation,
    RunDetail,
    RunFailureReason,
    RunStatus,
    Stage,
    StageExecution,
    StageStatus,
    WorkflowRun,
    hash_content,
)
from factories import (
    KILLED,
    SUCCEEDED,
    T0,
    TIMED_OUT,
    make_feature_request,
    make_live_artifact,
    make_live_attempt,
    make_live_feature_request,
    make_live_run,
    make_run_detail,
)


def run_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": "run_x",
        "feature_request_id": "fr_test",
        "status": RunStatus.SUCCEEDED,
        "execution_mode": ExecutionMode.SIMULATED,
        "started_at": T0,
        "finished_at": T0 + timedelta(hours=1),
        "estimated_cost_usd": 0.05,
    }
    data.update(overrides)
    return data


def stage_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": "stg_x",
        "run_id": "run_x",
        "stage": Stage.CODING,
        "agent_role": AgentRole.CODING,
        "execution_mode": ExecutionMode.SIMULATED,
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
        detail = make_run_detail()
        live_event = detail.events[0].model_copy(update={"execution_mode": ExecutionMode.LIVE})
        with pytest.raises(ValidationError, match="is live, but run run_test is simulated"):
            RunDetail(run=detail.run, feature_request=detail.feature_request, events=(live_event,))

    def test_feature_request_mode_must_match_the_run(self) -> None:
        detail = make_run_detail()
        with pytest.raises(ValidationError, match="is live"):
            RunDetail(run=detail.run, feature_request=make_live_feature_request())


def without(record: DomainModel, *names: str) -> dict[str, Any]:
    return {k: v for k, v in record.model_dump().items() if k not in names}


class TestLiveRunRules:
    @pytest.mark.parametrize(
        "field",
        [
            "updated_at",
            "workflow_version",
            "max_attempts_per_step",
            "token_budget",
            "min_output_tokens",
        ],
    )
    def test_live_run_needs_its_limits_and_origin(self, field: str) -> None:
        with pytest.raises(ValidationError, match=f"must have {field}"):
            WorkflowRun.model_validate(without(make_live_run(), field))

    def test_live_cost_is_unknown_rather_than_zero(self) -> None:
        assert make_live_run().estimated_cost_usd is None

    def test_simulated_run_needs_a_cost(self) -> None:
        with pytest.raises(ValidationError, match="must have estimated_cost_usd"):
            WorkflowRun.model_validate(run_data(estimated_cost_usd=None))

    def test_budget_below_the_minimum_is_rejected(self) -> None:
        make_live_run(token_budget=2_000)  # equal is valid
        with pytest.raises(ValidationError, match="must not be below"):
            make_live_run(token_budget=1_999)

    def test_only_a_failed_run_has_a_reason(self) -> None:
        reason = RunFailureReason.BUDGET_EXHAUSTED
        make_live_run(status=RunStatus.FAILED, finished_at=T0, failure_reason=reason)
        with pytest.raises(ValidationError, match="must have failure_reason"):
            make_live_run(status=RunStatus.FAILED, finished_at=T0)
        with pytest.raises(ValidationError, match="must not have failure_reason"):
            make_live_run(status=RunStatus.PAUSED, failure_reason=reason)


class TestLiveAttemptRules:
    @pytest.mark.parametrize("changes", [{}, SUCCEEDED, TIMED_OUT, KILLED])
    def test_every_normal_state_is_valid(self, changes: dict[str, Any]) -> None:
        make_live_attempt(**changes)

    def test_intake_needs_no_workspace_prompt_or_tokens(self) -> None:
        make_live_attempt(
            stage=Stage.INTAKE,
            agent_role=AgentRole.ORCHESTRATOR,
            workspace_id=None,
            prompt_version=None,
            allowance_tokens=0,
        )

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"trigger_kind": None}, "must have trigger_kind"),
            ({"allowance_tokens": None}, "must have allowance_tokens"),
            ({"input_tokens": None}, "must have input_tokens"),
            ({"workspace_id": None}, "must have workspace_id"),
            ({"prompt_version": None}, "must have prompt_version"),
            ({"allowance_tokens": 0}, "allowance above 0"),
            ({"workspace_id": "../outside"}, "workspace_id"),
            ({"trigger_kind": AttemptTrigger.RECOVERY}, "only for attempt 1"),
            ({"attempt": 2}, "only for attempt 1"),
            ({"error_code": "timeout"}, "must not have error_code"),
            ({"open_reserved_tokens": 5}, "only together with the charge"),
            ({"status": StageStatus.PENDING, "started_at": None}, "cannot be pending"),
            ({"status": StageStatus.SKIPPED, "started_at": None}, "cannot be skipped"),
            ({**SUCCEEDED, "model": None}, "must have model"),
            ({**SUCCEEDED, "charged_tokens": None, "charge_basis": None,
              "open_reserved_tokens": None}, "charged when it ends"),
            ({**SUCCEEDED, "charge_basis": None}, "set together"),
            ({**TIMED_OUT, "error_code": None}, "must have error_code"),
            ({**TIMED_OUT, "error_code": "Timeout after 60 s"}, "error_code"),
        ],
    )  # fmt: skip
    def test_incomplete_or_contradictory_attempts_are_rejected(
        self, changes: dict[str, Any], message: str
    ) -> None:
        with pytest.raises(ValidationError, match=message):
            make_live_attempt(**changes)


class TestCharge:
    def test_measured_tokens_count_all_four_kinds(self) -> None:
        attempt = make_live_attempt(
            input_tokens=1, output_tokens=20, cache_read_input_tokens=300,
            cache_creation_input_tokens=4_000,
        )  # fmt: skip
        assert attempt.measured_tokens == 4_321

    def test_usage_above_the_allowance_is_charged_in_full(self) -> None:
        make_live_attempt(**{**SUCCEEDED, "output_tokens": 150_000, "charged_tokens": 151_000})

    @pytest.mark.parametrize("charged", [1_499, 1_501])
    def test_measured_charge_equals_the_usage(self, charged: int) -> None:
        with pytest.raises(ValidationError, match="must equal the measured usage"):
            make_live_attempt(**{**SUCCEEDED, "charged_tokens": charged})

    @pytest.mark.parametrize("still_open", [1, None])
    def test_measured_charge_needs_every_reservation_settled(self, still_open: int | None) -> None:
        with pytest.raises(ValidationError, match="open_reserved_tokens to be 0"):
            make_live_attempt(**{**SUCCEEDED, "open_reserved_tokens": still_open})

    def test_conservative_charge_covers_usage_and_open_reservations(self) -> None:
        make_live_attempt(**{**TIMED_OUT, "charged_tokens": 10_501})  # higher is allowed
        with pytest.raises(ValidationError, match="must cover usage and open reservations"):
            make_live_attempt(**{**TIMED_OUT, "charged_tokens": 10_499})

    def test_without_totals_the_charge_covers_the_allowance(self) -> None:
        with pytest.raises(ValidationError, match="must cover the allowance"):
            make_live_attempt(**{**KILLED, "charged_tokens": 99_999})

    def test_without_totals_recorded_usage_above_the_allowance_counts(self) -> None:
        usage = {"output_tokens": 120_000}
        make_live_attempt(**{**KILLED, **usage, "charged_tokens": 120_000})
        with pytest.raises(ValidationError, match="must cover usage"):
            make_live_attempt(**{**KILLED, **usage, "charged_tokens": 100_000})


class TestArtifactIdentity:
    @pytest.mark.parametrize(
        "field",
        [
            "feature_request_id",
            "execution_id",
            "content_version",
            "schema_version",
            "content_sha256",
        ],
    )
    def test_live_artifact_needs_its_origin_and_version(self, field: str) -> None:
        with pytest.raises(ValidationError, match=f"must have {field}"):
            Artifact.model_validate(without(make_live_artifact(), field))

    @pytest.mark.parametrize("digest", ["A" * 64, "a" * 63, "a" * 64 + "\n", "g" * 64])
    def test_malformed_hash_is_rejected(self, digest: str) -> None:
        with pytest.raises(ValidationError, match="content_sha256"):
            make_live_artifact(content_sha256=digest)

    def test_damaged_artifact_still_loads_and_is_detectable(self) -> None:
        damaged = make_live_artifact(content="changed", content_sha256=hash_content("original"))
        assert hash_content(damaged.content) != damaged.content_sha256

    def test_hash_matches_a_known_value(self) -> None:
        # Published SHA-256 test vector for the text "abc".
        expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        assert hash_content("abc") == expected

    def test_artifact_cannot_be_its_own_parent(self) -> None:
        with pytest.raises(ValidationError, match="own parent"):
            ArtifactLink(
                child_id="a",
                parent_id="a",
                feature_request_id="f",
                relation=LinkRelation.SUPERSEDES,
            )
