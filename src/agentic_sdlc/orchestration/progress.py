"""Compares a stored run with its workflow, and finds the next step. Only reads, never writes.

There are two very different kinds of problems (ADR-0013):

- **Damaged:** the stored data contradicts itself, whatever our code says. An artifact doesn't match
  its hash, or a step has succeeded without an artifact.
- **Incompatible:** the data doesn't fit the workflow in this version of the code, for example
  because of another version, order, format or parent. The mistake can be in our code. So this must
  never end or change a run.

Everything that can be incompatible is checked first, and before any recovery is saved. An attempt
that is still marked as running is allowed here, because a crash leaves one behind.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field

from pydantic import BaseModel, ValidationError

from agentic_sdlc.domain.models import (
    AgentRole,
    Artifact,
    ArtifactLink,
    ExecutionMode,
    LinkRelation,
    RunDetail,
    RunStatus,
    Stage,
    StageExecution,
    StageStatus,
    hash_content,
)
from agentic_sdlc.orchestration.definition import StepDefinition, WorkflowDefinition


class IncompatibleRunError(Exception):
    """The stored run doesn't fit this workflow. Nothing was changed. The message is fixed text."""


@dataclass(frozen=True)
class StepArtifact:
    """The checked artifact of a completed step."""

    stage: Stage
    artifact_id: str
    output: BaseModel = field(repr=False)  # model output must not get into logs by accident


@dataclass(frozen=True)
class Progress:
    """What a stored run has achieved. Every artifact in it has been checked just now."""

    detail: RunDetail = field(repr=False)
    artifacts: tuple[StepArtifact, ...] = field(repr=False)
    damaged: bool
    running: StageExecution | None
    next_step: StepDefinition | None

    @property
    def inputs(self) -> tuple[StepArtifact, ...]:
        """The artifacts that the next step uses, in the order of its definition."""
        wanted = self.next_step.inputs if self.next_step else ()
        found = {artifact.stage: artifact for artifact in self.artifacts}
        return tuple(found[stage] for stage in wanted)

    @property
    def next_attempt(self) -> int:
        """The number of the next step's next attempt."""
        stage = self.next_step.stage if self.next_step else None
        return 1 + sum(attempt.stage is stage for attempt in self.detail.stages)


def check_progress(
    workflow: WorkflowDefinition, detail: RunDetail, links: Iterable[ArtifactLink]
) -> Progress:
    """Compare a run, with all the links between its artifacts, with its workflow.

    Raises:
        IncompatibleRunError: the run doesn't fit. A run that is damaged as well also ends here,
            because an uncertain case must not be changed.
    """
    run = detail.run
    if run.execution_mode is not ExecutionMode.LIVE:
        raise IncompatibleRunError("this is not a live run")
    if run.workflow_version != workflow.version:
        raise IncompatibleRunError("the run was started with another version of the workflow")
    completed, next_step = _check_attempts(workflow, detail)
    damaged, artifacts = _check_artifacts(completed, detail, set(links))
    return Progress(
        detail=detail,
        artifacts=artifacts,
        damaged=damaged,
        running=next((a for a in detail.stages if a.status is StageStatus.RUNNING), None),
        next_step=next_step,
    )


def is_last_step(workflow: WorkflowDefinition, progress: Progress) -> bool:
    """Whether the run is complete once its next step has succeeded.

    Calculated from the definition and the stored attempts, never from what a step says.
    """
    step = progress.next_step
    done = {a.stage for a in progress.detail.stages if a.status is StageStatus.SUCCEEDED}
    return step is not None and {s.stage for s in workflow.steps} - done == {step.stage}


def _check_attempts(
    workflow: WorkflowDefinition, detail: RunDetail
) -> tuple[list[tuple[StepDefinition, StageExecution]], StepDefinition | None]:
    """The completed steps, each with the attempt that succeeded, and the next step."""
    of_stage: dict[Stage, list[StageExecution]] = {}
    for attempt in sorted(detail.stages, key=lambda a: a.attempt):
        of_stage.setdefault(attempt.stage, []).append(attempt)

    intake = of_stage.pop(Stage.INTAKE, [])
    if [(a.attempt, a.status) for a in intake] != [(1, StageStatus.SUCCEEDED)] or intake[
        0
    ].agent_role is not AgentRole.ORCHESTRATOR:
        raise IncompatibleRunError("the run has no completed intake")

    completed: list[tuple[StepDefinition, StageExecution]] = []
    next_step: StepDefinition | None = None
    for step in workflow.steps:
        attempts = of_stage.pop(step.stage, [])
        if attempts and next_step is not None:
            raise IncompatibleRunError("a step was started before an earlier one had succeeded")
        if any(a.agent_role is not step.agent_role for a in attempts):
            raise IncompatibleRunError("a step was carried out by another agent")
        if [a.attempt for a in attempts] != list(range(1, len(attempts) + 1)):
            raise IncompatibleRunError("the attempts of a step are not numbered without gaps")
        if any(a.status in (StageStatus.SUCCEEDED, StageStatus.RUNNING) for a in attempts[:-1]):
            raise IncompatibleRunError("a step was started again without a reason")
        if attempts and attempts[-1].status is StageStatus.SUCCEEDED:
            completed.append((step, attempts[-1]))
        elif next_step is None:
            next_step = step
    if of_stage:
        raise IncompatibleRunError("the run has a step that the workflow doesn't have")

    status = detail.run.status
    if status is RunStatus.SUCCEEDED and next_step is not None:
        raise IncompatibleRunError("the run is stored as succeeded, but a step is missing")
    if status in (RunStatus.RUNNING, RunStatus.PAUSED) and next_step is None:
        raise IncompatibleRunError("all steps have succeeded, but the run isn't finished")
    if status not in (RunStatus.RUNNING, RunStatus.PAUSED) and not status.is_terminal:
        raise IncompatibleRunError("the run is in a state that this workflow doesn't have")
    return completed, next_step


def _check_artifacts(
    completed: list[tuple[StepDefinition, StageExecution]],
    detail: RunDetail,
    links: set[ArtifactLink],
) -> tuple[bool, tuple[StepArtifact, ...]]:
    """Whether something is damaged, and the artifacts that aren't."""
    of_attempt: dict[str | None, list[Artifact]] = {}
    for artifact in detail.artifacts:
        of_attempt.setdefault(artifact.execution_id, []).append(artifact)

    produced: dict[Stage, Artifact] = {}
    missing = False
    for step, attempt in completed:
        found = of_attempt.pop(attempt.id, [])
        if not found:
            missing = True
            continue
        actual = [(a.stage, a.artifact_type, a.schema_version, a.content_version) for a in found]
        if actual != [(step.stage, step.artifact_type, step.schema_version, 1)]:
            raise IncompatibleRunError("a step has artifacts that don't fit the workflow")
        produced[step.stage] = found[0]
    if of_attempt:
        raise IncompatibleRunError("an artifact belongs to an attempt that didn't succeed")
    _check_links(completed, produced, links)

    checked: list[StepArtifact] = []
    for step, _ in completed:
        stored = produced.get(step.stage)
        # The hash first: changed text also may not fit its model, but that is damage.
        if stored is None or hash_content(stored.content) != stored.content_sha256:
            continue
        output = _parsed(step, stored.content)
        if output is None:
            raise IncompatibleRunError("an artifact's content doesn't fit the workflow's model")
        checked.append(StepArtifact(step.stage, stored.id, output))
    return missing or len(checked) < len(completed), tuple(checked)


def _check_links(
    completed: list[tuple[StepDefinition, StageExecution]],
    produced: dict[Stage, Artifact],
    links: set[ArtifactLink],
) -> None:
    """Every artifact must have exactly the parents that its step uses."""
    stored = {(link.child_id, link.parent_id, link.relation) for link in links}
    for step, _ in completed:
        child = produced.get(step.stage)
        # With a missing artifact, the run is damaged, and its links can't be compared.
        if child is None or any(stage not in produced for stage in step.inputs):
            stored = {link for link in stored if child is None or link[0] != child.id}
            continue
        for stage in step.inputs:
            expected = (child.id, produced[stage].id, LinkRelation.DERIVED_FROM)
            if expected not in stored:
                raise IncompatibleRunError("an artifact lacks a parent that its step uses")
            stored.discard(expected)
    if stored:
        raise IncompatibleRunError("an artifact has a parent that its step doesn't use")


def _parsed(step: StepDefinition, content: str) -> BaseModel | None:
    try:
        return step.output_model.model_validate_json(content)
    except ValidationError:
        return None  # not raised from here, because the error's details can contain the content
