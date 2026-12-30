"""A fictional workflow with three agent steps, for tests of order, parents and recovery."""

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from agentic_sdlc.domain.models import AgentRole, ArtifactType, Stage
from agentic_sdlc.orchestration.definition import StepDefinition, WorkflowDefinition
from agentic_sdlc.storage.schema import DatabaseKind, open_database


class Notes(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    notes: tuple[str, ...]


class Design(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    decision: str


class Code(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    diff: str


OUTPUTS: dict[Stage, BaseModel] = {
    Stage.REQUIREMENTS: Notes(notes=("Save a book to the wishlist",)),
    Stage.DESIGN: Design(decision="One table for each wishlist"),
    Stage.CODING: Code(diff="+ wishlist"),
}


def make_step(like: Stage = Stage.REQUIREMENTS, /, **overrides: Any) -> StepDefinition:
    data: dict[Stage, dict[str, Any]] = {
        Stage.REQUIREMENTS: {
            "agent_role": AgentRole.REQUIREMENTS,
            "artifact_type": ArtifactType.REQUIREMENTS,
            "schema_version": "notes/1",
            "output_model": Notes,
        },
        Stage.DESIGN: {
            "agent_role": AgentRole.ARCHITECTURE,
            "artifact_type": ArtifactType.DESIGN,
            "schema_version": "design/1",
            "output_model": Design,
            "inputs": (Stage.REQUIREMENTS,),
        },
        Stage.CODING: {
            "agent_role": AgentRole.CODING,
            "artifact_type": ArtifactType.CODE_DIFF,
            "schema_version": "code/1",
            "output_model": Code,
            "inputs": (Stage.REQUIREMENTS, Stage.DESIGN),
        },
    }
    return StepDefinition(**{"stage": like, **data[like], **overrides})


STAGES = (Stage.REQUIREMENTS, Stage.DESIGN, Stage.CODING)
WORKFLOW = WorkflowDefinition(version="test/1", steps=tuple(make_step(stage) for stage in STAGES))


def create_live_database(folder: Path) -> Path:
    """A live database in a private folder, as Step 4.7 will create it."""
    folder.mkdir(mode=0o700, exist_ok=True)
    file = folder / "live.sqlite3"
    open_database(file, DatabaseKind.LIVE).close()
    return file
