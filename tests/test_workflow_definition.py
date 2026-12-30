"""Tests for workflow definitions and their fingerprints (ADR-0013)."""

import os
import subprocess
import sys
from typing import Any

import pytest
from pydantic import BaseModel, Field, ValidationError, create_model

from agentic_sdlc.domain.models import AgentRole, ArtifactType, Stage
from agentic_sdlc.orchestration.definition import (
    REQUIREMENTS_WORKFLOW,
    StepDefinition,
    WorkflowDefinition,
)
from workflow_helpers import STAGES, WORKFLOW, Design, Notes, make_step

# One version must always mean one definition. Never edit an entry: add a new version instead.
PINNED = {
    "requirements-workflow/1": "ca0838955da664ac55b415149272bc051b2016e345c33eba3106a68aa388b9f2",
}


def test_every_version_still_means_the_same_workflow() -> None:
    workflow = REQUIREMENTS_WORKFLOW
    assert workflow.fingerprint() == PINNED[workflow.version]


class TestFingerprint:
    @pytest.mark.parametrize(
        "change",
        [
            {"stage": Stage.DESIGN},
            {"agent_role": AgentRole.TEST},
            {"artifact_type": ArtifactType.TEST_REPORT},
            {"schema_version": "notes/2"},
            {"output_model": Design},
        ],
        ids=lambda change: next(iter(change)),
    )
    def test_every_field_of_a_step_counts(self, change: dict[str, Any]) -> None:
        before = WorkflowDefinition(version="v", steps=(make_step(),))
        after = WorkflowDefinition(version="v", steps=(make_step(**change),))
        assert before.fingerprint() != after.fingerprint()

    def test_the_inputs_the_steps_and_the_version_count(self) -> None:
        steps = WORKFLOW.steps
        others = [
            WorkflowDefinition(version="test/2", steps=steps),
            WorkflowDefinition(version="test/1", steps=steps[:2]),
            WorkflowDefinition(
                version="test/1", steps=(*steps[:2], make_step(Stage.CODING, inputs=()))
            ),
            WorkflowDefinition(
                version="test/1",
                steps=(*steps[:2], make_step(Stage.CODING, inputs=(Stage.DESIGN, STAGES[0]))),
            ),
        ]
        assert len({w.fingerprint() for w in (WORKFLOW, *others)}) == 5

    def test_no_field_can_be_forgotten(self) -> None:
        # A new field needs a new test above. Then add it here.
        assert set(StepDefinition.model_fields) == {
            "stage",
            "agent_role",
            "artifact_type",
            "schema_version",
            "output_model",
            "inputs",
        }
        assert set(WorkflowDefinition.model_fields) == {"version", "steps"}

    @pytest.mark.parametrize(
        "field",
        [
            (int, ...),
            (str, "default"),
            (str, Field(max_length=5)),
            (str, Field(description="what the model reads")),
            (str, Field(serialization_alias="other")),
        ],
        ids=["type", "default", "limit", "description", "written name"],
    )
    def test_every_part_of_the_output_schema_counts(self, field: Any) -> None:
        def fingerprint(definition: Any) -> str:
            model: type[BaseModel] = create_model("Output", text=definition)
            return WorkflowDefinition(
                version="v", steps=(make_step(output_model=model),)
            ).fingerprint()

        assert fingerprint((str, ...)) != fingerprint(field)

    def test_it_is_the_same_in_every_process(self) -> None:
        code = (
            "from agentic_sdlc.orchestration.definition import REQUIREMENTS_WORKFLOW as w\n"
            "print(w.fingerprint())"
        )
        for seed in ("0", "1", "2"):  # Python orders sets differently with each seed
            result = subprocess.run(
                [sys.executable, "-c", code],
                env={**os.environ, "PYTHONHASHSEED": seed},
                capture_output=True,
                text=True,
                check=True,
            )
            assert result.stdout.strip() == REQUIREMENTS_WORKFLOW.fingerprint()


class TestRefusedDefinitions:
    @pytest.mark.parametrize(
        ("steps", "message"),
        [
            ((), "at least one step"),
            ((make_step(Stage.REQUIREMENTS), make_step(Stage.REQUIREMENTS)), "order of the stages"),
            ((make_step(Stage.DESIGN, inputs=()), make_step()), "order of the stages"),
            (
                (make_step(), make_step(Stage.DESIGN, artifact_type=ArtifactType.REQUIREMENTS)),
                "same type of artifact",
            ),
            ((make_step(Stage.REQUIREMENTS, stage=Stage.INTAKE),), "intake"),
            ((make_step(agent_role=AgentRole.ORCHESTRATOR),), "intake"),
            ((make_step(Stage.DESIGN),), "earlier steps"),  # its input is missing
            ((make_step(inputs=(Stage.REQUIREMENTS,)),), "earlier steps"),  # its own output
            ((make_step(), make_step(Stage.DESIGN, inputs=(STAGES[0],) * 2)), "earlier steps"),
        ],
    )
    def test_steps_that_can_not_work(self, steps: tuple[StepDefinition, ...], message: str) -> None:
        with pytest.raises(ValidationError, match=message):
            WorkflowDefinition(version="v", steps=steps)

    def test_a_definition_can_not_be_changed(self) -> None:
        with pytest.raises(ValidationError):
            WORKFLOW.steps[0].output_model = Notes  # type: ignore[misc]
