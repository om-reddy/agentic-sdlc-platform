"""What a workflow consists of: its ordered steps, fixed in code (ADR-0011, section 2).

**Any change to a workflow needs a new version.** A run saves only the version, and an unfinished
run is continued only with the same one. So one version must always mean one definition. Each
version's fingerprint is pinned in ``tests/test_workflow_definition.py``. If the test fails, give
the workflow a new version and add a new entry. Never edit an existing one.
"""

import hashlib
import json
from typing import Any, Self

from pydantic import BaseModel, model_validator

from agentic_sdlc.domain.models import (
    STAGE_ORDER,
    AgentRole,
    ArtifactType,
    DomainModel,
    NonEmptyStr,
    Stage,
)
from agentic_sdlc.domain.requirements import Requirements


class StepDefinition(DomainModel):
    """One step that runs an agent and produces exactly one artifact."""

    stage: Stage
    agent_role: AgentRole
    artifact_type: ArtifactType
    schema_version: NonEmptyStr  # the format of the artifact's content, as "requirements/1"
    output_model: type[BaseModel]
    inputs: tuple[Stage, ...] = ()  # the earlier steps whose artifacts this one uses


class WorkflowDefinition(DomainModel):
    """The steps after intake, in the order in which they run.

    Intake isn't listed. Every workflow starts with it, and it is complete when the run is created.
    """

    version: NonEmptyStr
    steps: tuple[StepDefinition, ...]

    @model_validator(mode="after")
    def _check_steps(self) -> Self:
        if not self.steps:
            raise ValueError("a workflow needs at least one step")
        positions = [STAGE_ORDER.index(step.stage) for step in self.steps]
        if positions != sorted(set(positions)):
            raise ValueError("steps must follow the order of the stages, each at most once")
        if len({step.artifact_type for step in self.steps}) != len(self.steps):
            raise ValueError("two steps must not produce the same type of artifact")
        earlier: set[Stage] = set()
        for step in self.steps:
            if step.stage is Stage.INTAKE or step.agent_role is AgentRole.ORCHESTRATOR:
                raise ValueError("intake is part of every workflow and must not be listed")
            if len(set(step.inputs)) != len(step.inputs) or not set(step.inputs) <= earlier:
                raise ValueError("inputs must be different, earlier steps")
            earlier.add(step.stage)
        return self

    def fingerprint(self) -> str:
        """A hash of everything here that decides how a run proceeds or what its artifacts mean.

        It is the same on every computer and in every process. For each output model, it includes
        the complete JSON schema for reading and for writing, with the descriptions, because an
        agent's model sees them too.

        A schema doesn't show the code of a model's own validators. A change there needs a new
        version as well, and only a review can notice it. A new Pydantic release can write schemas
        differently, which changes the hash too.
        """
        content = {"version": self.version, "steps": [_described(step) for step in self.steps]}
        text = json.dumps(content, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()


def _described(step: StepDefinition) -> dict[str, Any]:
    # model_dump includes every field, so a field that is added later is never forgotten here.
    described = step.model_dump(mode="json", exclude={"output_model"})
    described["output_model"] = {
        "reading": step.output_model.model_json_schema(mode="validation"),
        "writing": step.output_model.model_json_schema(mode="serialization"),
    }
    return described


REQUIREMENTS_WORKFLOW = WorkflowDefinition(
    version="requirements-workflow/1",
    steps=(
        StepDefinition(
            stage=Stage.REQUIREMENTS,
            agent_role=AgentRole.REQUIREMENTS,
            artifact_type=ArtifactType.REQUIREMENTS,
            schema_version="requirements/1",
            output_model=Requirements,
        ),
    ),
)
"""The workflow of Stage 4: intake, then requirements."""
