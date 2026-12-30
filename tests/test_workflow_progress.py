"""Tests for comparing a stored run with its workflow (ADR-0013). Nothing here writes."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from agentic_sdlc.domain.models import (
    AgentRole,
    ArtifactLink,
    ArtifactType,
    LinkRelation,
    RunDetail,
    RunFailureReason,
    RunStatus,
    Stage,
    StageStatus,
    hash_content,
)
from agentic_sdlc.orchestration.progress import (
    IncompatibleRunError,
    Progress,
    check_progress,
    is_last_step,
)
from agentic_sdlc.storage.run_store import RunStore
from factories import make_complete, make_new_attempt, make_new_run, make_run_detail, make_stop
from workflow_helpers import OUTPUTS, STAGES, WORKFLOW, create_live_database

type Stored = tuple[RunDetail, frozenset[ArtifactLink]]


def start(store: RunStore, index: int, *, attempt: int = 1) -> None:
    step = WORKFLOW.steps[index]
    number = 10 * index + attempt
    new = make_new_attempt(
        number,
        stage=step.stage,
        agent_role=step.agent_role,
        attempt=attempt,
        agent_token_limit=20_000,
    )
    assert store.start_attempt(new).attempt is not None


def complete(store: RunStore, index: int, *, attempt: int = 1) -> None:
    step = WORKFLOW.steps[index]
    artifact = {
        "artifact_id": f"art_{step.stage}",
        "artifact_type": step.artifact_type,
        "schema_version": step.schema_version,
        "content": OUTPUTS[step.stage].model_dump_json(),
        "derived_from": tuple(f"art_{stage}" for stage in step.inputs),
    }
    last = index == len(WORKFLOW.steps) - 1
    store.complete_attempt(make_complete(10 * index + attempt, artifact=artifact, last_step=last))


def load(store: RunStore) -> Stored:
    stored = store.get_run_with_links("run_live")
    assert stored is not None
    return stored


@pytest.fixture
def store(tmp_path: Path) -> RunStore:
    created = RunStore(create_live_database(tmp_path / "data"))
    created.create_run(make_new_run(workflow_version=WORKFLOW.version))
    return created


@pytest.fixture
def stored(store: RunStore) -> Stored:
    """A run with all three steps completed."""
    for index in range(3):
        start(store, index)
        complete(store, index)
    return load(store)


def check(stored: Stored) -> Progress:
    return check_progress(WORKFLOW, *stored)


class TestNextStep:
    def test_the_steps_follow_the_definition(self, store: RunStore) -> None:
        for index, stage in enumerate(STAGES):
            progress = check(load(store))
            assert progress.next_step is WORKFLOW.steps[index]
            assert progress.next_attempt == 1
            assert is_last_step(WORKFLOW, progress) is (index == 2)
            assert [a.stage for a in progress.artifacts] == list(STAGES[:index])
            expected = [(s, f"art_{s}", OUTPUTS[s]) for s in WORKFLOW.steps[index].inputs]
            assert [(a.stage, a.artifact_id, a.output) for a in progress.inputs] == expected

            start(store, index)
            running = check(load(store))  # what a crash leaves behind
            assert running.running is not None
            assert (running.running.stage, running.next_step) == (stage, WORKFLOW.steps[index])
            assert running.next_attempt == 2
            complete(store, index)
        progress = check(load(store))
        assert (progress.next_step, progress.running, progress.inputs) == (None, None, ())
        assert not is_last_step(WORKFLOW, progress)
        assert not progress.damaged

    def test_a_stopped_step_comes_again(self, store: RunStore) -> None:
        start(store, 0)
        store.stop_attempt(make_stop())
        progress = check(load(store))
        assert (progress.next_step, progress.next_attempt) == (WORKFLOW.steps[0], 2)
        assert progress.running is None

    def test_model_output_is_not_in_its_text_form(self, stored: Stored) -> None:
        progress = check(stored)
        assert "wishlist" not in f"{progress!r}{progress.artifacts!r}".lower()


def with_stages(change: Callable[[list[Any]], None]) -> Callable[[Stored], Stored]:
    def apply(stored: Stored) -> Stored:
        stages = list(stored[0].stages)
        change(stages)
        return stored[0].model_copy(update={"stages": tuple(stages)}), stored[1]

    return apply


def with_attempt(index: int, **changes: Any) -> Callable[[Stored], Stored]:
    def change(stages: list[Any]) -> None:
        stages[index] = stages[index].model_copy(update=changes)

    return with_stages(change)


def with_run(**changes: Any) -> Callable[[Stored], Stored]:
    def apply(stored: Stored) -> Stored:
        run = stored[0].run.model_copy(update=changes)
        return stored[0].model_copy(update={"run": run}), stored[1]

    return apply


def with_artifact(index: int, **changes: Any) -> Callable[[Stored], Stored]:
    def apply(stored: Stored) -> Stored:
        artifacts = list(stored[0].artifacts)
        artifacts[index] = artifacts[index].model_copy(update=changes)
        return stored[0].model_copy(update={"artifacts": tuple(artifacts)}), stored[1]

    return apply


def with_text(text: str) -> Callable[[Stored], Stored]:
    return with_artifact(0, content=text, content_sha256=hash_content(text))


def without_link(stored: Stored) -> Stored:
    return stored[0], frozenset(sorted(stored[1], key=str)[1:])


def with_link(child: str, parent: str, relation: LinkRelation) -> Callable[[Stored], Stored]:
    link = ArtifactLink(
        child_id=child, parent_id=parent, feature_request_id="fr_test", relation=relation
    )
    return lambda stored: (stored[0], stored[1] | {link})


def with_only_superseding(stored: Stored) -> Stored:
    links = (link.model_copy(update={"relation": LinkRelation.SUPERSEDES}) for link in stored[1])
    return stored[0], frozenset(links)


INCOMPATIBLE: dict[str, tuple[Callable[[Stored], Stored], str]] = {
    "another version": (with_run(workflow_version="test/2"), "another version"),
    "no intake": (with_stages(lambda s: s.pop(0)), "no completed intake"),
    "intake by an agent": (with_attempt(0, agent_role=AgentRole.TEST), "no completed intake"),
    "unfinished intake": (with_attempt(0, status=StageStatus.FAILED), "no completed intake"),
    "skipped step": (with_stages(lambda s: s.pop(1)), "before an earlier one"),
    "failed earlier step": (with_attempt(1, status=StageStatus.FAILED), "before an earlier one"),
    "missing last step": (with_stages(lambda s: s.pop(3)), "a step is missing"),
    "other agent": (with_attempt(2, agent_role=AgentRole.TEST), "another agent"),
    "gap in the numbers": (with_attempt(2, attempt=2), "without gaps"),
    "repeated success": (
        with_stages(lambda s: s.append(s[3].model_copy(update={"id": "again", "attempt": 2}))),
        "without a reason",
    ),
    "unknown step": (with_attempt(3, stage=Stage.RELEASE), "doesn't have"),
    "not finished": (with_run(status=RunStatus.RUNNING), "isn't finished"),
    "paused at the end": (with_run(status=RunStatus.PAUSED), "isn't finished"),
    "other state": (with_run(status=RunStatus.AWAITING_APPROVAL), "in a state"),
    "artifact type": (with_artifact(1, artifact_type=ArtifactType.TEST_REPORT), "don't fit"),
    "artifact format": (with_artifact(1, schema_version="design/2"), "don't fit"),
    "artifact version": (with_artifact(1, content_version=2), "don't fit"),
    "artifact stage": (with_artifact(1, stage=Stage.CODING), "don't fit"),
    "two artifacts": (with_artifact(1, execution_id="att_1"), "don't fit"),
    "artifact of a stranger": (with_artifact(1, execution_id="other"), "didn't succeed"),
    "content of another model": (with_text('{"decision": "secret"}'), "doesn't fit the workflow"),
    "content that is no JSON": (with_text("secret"), "doesn't fit the workflow"),
    "missing parent": (without_link, "lacks a parent"),
    "wrong relation": (with_only_superseding, "lacks a parent"),
    "extra parent": (
        with_link("art_requirements", "art_design", LinkRelation.DERIVED_FROM),
        "doesn't use",
    ),
    "extra relation": (
        with_link("art_design", "art_requirements", LinkRelation.SUPERSEDES),
        "doesn't use",
    ),
}


class TestIncompatible:
    @pytest.mark.parametrize("name", INCOMPATIBLE)
    def test_it_is_refused_with_a_fixed_text(self, stored: Stored, name: str) -> None:
        change, message = INCOMPATIBLE[name]
        with pytest.raises(IncompatibleRunError, match=message) as caught:
            check(change(stored))
        assert "secret" not in str(caught.value)
        assert caught.value.__context__ is None  # no other error with details behind it

    def test_a_simulated_run_is_refused(self) -> None:
        with pytest.raises(IncompatibleRunError, match="not a live run"):
            check_progress(WORKFLOW, make_run_detail(), ())

    def test_it_comes_before_damage(self, stored: Stored) -> None:
        # Only a clear case may end a run, so an unclear one must not be reported as damaged.
        damaged = with_artifact(0, content="changed")(stored)
        with pytest.raises(IncompatibleRunError):
            check(with_artifact(2, schema_version="code/2")(damaged))

    def test_a_running_attempt_does_not_hide_it(self, store: RunStore) -> None:
        start(store, 0)
        with pytest.raises(IncompatibleRunError, match="another agent"):
            check(with_attempt(1, agent_role=AgentRole.TEST)(load(store)))


class TestDamaged:
    @pytest.mark.parametrize("index", range(3))
    def test_changed_content(self, stored: Stored, index: int) -> None:
        progress = check(with_artifact(index, content='{"changed": 1}')(stored))
        assert progress.damaged
        expected = [stage for number, stage in enumerate(STAGES) if number != index]
        assert [a.stage for a in progress.artifacts] == expected  # never the damaged one

    def test_changed_content_that_still_fits_its_model(self, stored: Stored) -> None:
        assert check(with_artifact(0, content='{"notes": []}')(stored)).damaged

    @pytest.mark.parametrize("index", range(3))
    def test_a_missing_artifact(self, stored: Stored, index: int) -> None:
        artifacts = list(stored[0].artifacts)
        gone = artifacts.pop(index).id
        detail = stored[0].model_copy(update={"artifacts": tuple(artifacts)})
        links = frozenset(link for link in stored[1] if link.child_id != gone)
        assert check((detail, links)).damaged

    def test_a_run_that_was_marked_as_damaged_can_still_be_read(self, store: RunStore) -> None:
        start(store, 0)
        complete(store, 0)
        store.mark_run_damaged("run_live", expected=RunStatus.RUNNING)
        progress = check(load(store))
        assert progress.detail.run.failure_reason is RunFailureReason.DAMAGED_DATA
