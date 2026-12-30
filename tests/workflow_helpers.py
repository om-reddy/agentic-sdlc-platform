"""A fictional workflow with three agent steps, for tests of order, parents and recovery."""

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from agentic_sdlc.domain.budget import UsageReport
from agentic_sdlc.domain.models import AgentRole, ArtifactType, Stage
from agentic_sdlc.orchestration.definition import StepDefinition, WorkflowDefinition
from agentic_sdlc.orchestration.engine import WorkflowRequest
from agentic_sdlc.orchestration.step import StepContext, StepOutput, StepRun
from agentic_sdlc.storage.schema import DatabaseKind, open_database
from factories import make_counts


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


class FakeStep:
    """An offline step. It counts what the engine does with it, and can fail in any way."""

    def __init__(self, stage: Stage) -> None:
        self.stage = stage
        self.prompt_version = f"{stage}-test"
        self.agent_token_limit = 20_000
        self.contexts: list[StepContext] = []
        self.prepared = self.executed = self.reported = 0
        self.cleaned: list[str] = []
        self.output: Any = StepOutput(OUTPUTS[stage], f"Result of {stage}", "test-model")
        self.report: Any = UsageReport(usage=make_counts(1_000, 500), open_reserved_tokens=0)
        self.fail: dict[str, BaseException] = {}  # by method: raised each time until removed

    def _maybe_fail(self, method: str) -> None:
        if method in self.fail:
            raise self.fail[method]

    def prepare(self, context: StepContext) -> StepRun:
        self.prepared += 1
        self.contexts.append(context)
        self._maybe_fail("prepare")
        return self

    def execute(self) -> StepOutput:
        self.executed += 1
        self._maybe_fail("execute")
        output: StepOutput = self.output
        return output

    def usage(self) -> UsageReport:
        self.reported += 1
        self._maybe_fail("usage")
        report: UsageReport = self.report
        return report

    def clean_up(self, workspace_id: str) -> None:
        self.cleaned.append(workspace_id)
        self._maybe_fail("clean_up")


def make_steps() -> dict[Stage, FakeStep]:
    return {stage: FakeStep(stage) for stage in STAGES}


def make_request(**overrides: Any) -> WorkflowRequest:
    data: dict[str, Any] = {
        "title": "Customer wishlist",
        "summary": "Let customers save books to a wishlist.",
        "requested_by": "Storefront Product",
    }
    return WorkflowRequest(**{**data, **overrides})
