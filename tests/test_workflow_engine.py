"""Tests for the workflow engine with fake steps: no network, no model, no cost (ADR-0013)."""

import logging
import os
import sqlite3
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

import pytest

from agentic_sdlc.domain.budget import UsageReport
from agentic_sdlc.domain.models import (
    AttemptTrigger,
    ChargeBasis,
    LinkRelation,
    RunDetail,
    RunFailureReason,
    RunStatus,
    Stage,
    StageExecution,
    StageStatus,
    WorkflowRun,
)
from agentic_sdlc.orchestration.definition import WorkflowDefinition
from agentic_sdlc.orchestration.engine import (
    OutputNotSavedError,
    RunOutcome,
    WorkflowEngine,
)
from agentic_sdlc.orchestration.progress import IncompatibleRunError
from agentic_sdlc.orchestration.run_lock import (
    RunLockedError,
    UnsafeLocationError,
    hold_run_lock,
)
from agentic_sdlc.orchestration.step import StepFailure, StepOutput
from agentic_sdlc.storage.run_store import (
    DatabaseReplacedError,
    NotSavedError,
    RunNotFoundError,
    RunStore,
    RunStoreError,
    SaveUncertainError,
    StartResult,
)
from factories import make_counts
from test_run_store import content
from workflow_helpers import (
    OUTPUTS,
    STAGES,
    WORKFLOW,
    Design,
    FakeStep,
    Notes,
    create_live_database,
    make_request,
    make_step,
    make_steps,
)

REQUIREMENTS, DESIGN, CODING = STAGES
UNKNOWN = UsageReport(usage=None, open_reserved_tokens=None)


class FailingStore(RunStore):
    """A real store in which chosen calls fail, before or after they have really saved."""

    def __init__(self, path: Path) -> None:
        super().__init__(path)
        self.calls: list[tuple[str, Any]] = []
        self.plan: dict[tuple[str, int], tuple[str, BaseException]] = {}
        """(method, how many times it was called) -> ("before" or "after", error)"""

    def _call(self, name: str, real: Callable[[], Any], argument: Any) -> Any:
        self.calls.append((name, argument))
        number = sum(called == name for called, _ in self.calls)
        moment, error = self.plan.get((name, number), ("", ValueError()))
        if moment == "before":
            raise error
        result = real()
        if moment == "after":
            raise error
        return result

    def create_run(self, new: Any) -> Any:
        return self._call("create", lambda: super(FailingStore, self).create_run(new), new)

    def start_attempt(self, new: Any) -> Any:
        return self._call("start", lambda: super(FailingStore, self).start_attempt(new), new)

    def stop_attempt(self, stop: Any) -> Any:
        return self._call("stop", lambda: super(FailingStore, self).stop_attempt(stop), stop)

    def complete_attempt(self, done: Any) -> Any:
        return self._call(
            "complete", lambda: super(FailingStore, self).complete_attempt(done), done
        )

    def mark_run_damaged(self, run_id: str, *, expected: Any) -> Any:
        def real() -> WorkflowRun:
            return super(FailingStore, self).mark_run_damaged(run_id, expected=expected)

        return self._call("mark", real, expected)


class World:
    """A database, fake steps and an engine. ``run_id`` is known even after an interruption."""

    def __init__(self, folder: Path) -> None:
        self.path = create_live_database(folder)
        self.store = FailingStore(self.path)
        self.steps = make_steps()
        self.run_id = ""

    def engine(self, workflow: WorkflowDefinition = WORKFLOW) -> WorkflowEngine:
        return WorkflowEngine(self.store, workflow, self.steps)

    def start(self, **request: Any) -> RunOutcome:
        def announce(run_id: str) -> None:
            self.run_id = run_id

        return self.engine().start(make_request(**request), announce=announce)

    def resume(self, workflow: WorkflowDefinition = WORKFLOW) -> RunOutcome:
        """What a later command does: a new store and a new engine."""
        self.store = FailingStore(self.path)
        return self.engine(workflow).resume(self.run_id)

    def detail(self) -> RunDetail:
        detail = RunStore(self.path).get_run(self.run_id)
        assert detail is not None
        return detail

    def attempts(self, stage: Stage = REQUIREMENTS) -> list[StageExecution]:
        return [a for a in self.detail().stages if a.stage is stage]

    def executed(self) -> list[int]:
        return [self.steps[stage].executed for stage in STAGES]


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path / "data")


class TestCompleteRun:
    def test_every_step_runs_once_in_order_with_its_inputs(self, world: World) -> None:
        outcome = world.start()
        assert outcome == RunOutcome(world.detail().run)
        assert outcome.run.status is RunStatus.SUCCEEDED
        assert world.executed() == [1, 1, 1]
        assert [dict(world.steps[stage].contexts[0].inputs) for stage in STAGES] == [
            {},
            {REQUIREMENTS: OUTPUTS[REQUIREMENTS]},
            {REQUIREMENTS: OUTPUTS[REQUIREMENTS], DESIGN: OUTPUTS[DESIGN]},
        ]
        detail = world.detail()
        assert [a.stage for a in detail.stages] == [Stage.INTAKE, *STAGES]
        assert all(a.status is StageStatus.SUCCEEDED for a in detail.stages)
        for stage, artifact, step in zip(STAGES, detail.artifacts, WORKFLOW.steps, strict=True):
            assert artifact.content == OUTPUTS[stage].model_dump_json()
            assert artifact.schema_version == step.schema_version
            assert artifact.title == f"Result of {stage}"

    def test_the_stored_parents_are_exactly_the_inputs(self, world: World) -> None:
        world.start()
        stored = world.store.get_run_with_links(world.run_id)
        assert stored is not None
        detail, links = stored
        ids = {a.stage: a.id for a in detail.artifacts}
        assert {(link.child_id, link.parent_id, link.relation) for link in links} == {
            (ids[DESIGN], ids[REQUIREMENTS], LinkRelation.DERIVED_FROM),
            (ids[CODING], ids[REQUIREMENTS], LinkRelation.DERIVED_FROM),
            (ids[CODING], ids[DESIGN], LinkRelation.DERIVED_FROM),
        }

    def test_the_context_matches_the_saved_attempt(self, world: World) -> None:
        world.start(token_budget=30_000)
        for stage in STAGES:
            (context,), (attempt,) = world.steps[stage].contexts, world.attempts(stage)
            assert context.workspace_id == attempt.workspace_id
            assert context.allowance_tokens == attempt.allowance_tokens
            assert context.feature_request == world.detail().feature_request
            assert world.steps[stage].cleaned == [attempt.workspace_id]
            assert attempt.prompt_version == f"{stage}-test"

    def test_every_run_and_attempt_gets_new_random_ids(self, world: World) -> None:
        seen: set[str | None] = set()
        for _ in range(3):
            world.steps[REQUIREMENTS].fail = {"execute": StepFailure("timeout")}
            world.start()
            world.steps[REQUIREMENTS].fail = {}
            world.resume()
            detail = world.detail()
            seen |= {detail.run.id, detail.feature_request.id}
            seen |= {a.id for a in detail.stages} | {a.id for a in detail.artifacts}
            seen |= {a.workspace_id for a in detail.stages if a.workspace_id}
        assert len(seen) == 3 * (2 + 5 + 3 + 4)

    def test_only_the_last_complete_claims_to_be_the_last_step(self, world: World) -> None:
        world.start()
        claims = [argument.last_step for name, argument in world.store.calls if name == "complete"]
        assert claims == [False, False, True]

    def test_a_step_starts_only_with_the_lock_and_a_saved_attempt(self, world: World) -> None:
        seen = []

        class Checking(FakeStep):
            def prepare(self, context: Any) -> Any:
                with pytest.raises(RunLockedError), hold_run_lock(world.path, world.run_id):
                    pass
                seen.append(world.attempts(self.stage)[-1].status)
                return super().prepare(context)

        world.steps = {stage: Checking(stage) for stage in STAGES}
        world.start()
        assert seen == [StageStatus.RUNNING] * 3
        with hold_run_lock(world.path, world.run_id):  # and it is free afterwards
            pass

    def test_a_finished_run_is_only_returned(self, world: World) -> None:
        finished = world.start()
        before = world.path.read_bytes()
        assert world.resume() == finished
        assert world.executed() == [1, 1, 1]
        assert world.path.read_bytes() == before

    def test_the_steps_must_match_the_workflow(self, world: World) -> None:
        del world.steps[DESIGN]
        with pytest.raises(ValueError, match="exactly one step object"):
            world.start()


class TestStoppedStep:
    def test_a_failure_pauses_the_run_and_is_not_repeated(self, world: World) -> None:
        world.steps[DESIGN].fail = {"execute": StepFailure("rate_limit", model="test-model")}
        outcome = world.start()
        assert (outcome.run.status, outcome.error_code) == (RunStatus.PAUSED, "rate_limit")
        assert outcome.error_type is None
        assert world.executed() == [1, 1, 0]
        (attempt,) = world.attempts(DESIGN)
        assert (attempt.status, attempt.error_code) == (StageStatus.FAILED, "rate_limit")
        assert (attempt.charged_tokens, attempt.model) == (1_500, "test-model")

    def test_resume_continues_after_the_completed_steps(self, world: World) -> None:
        world.steps[DESIGN].fail = {"execute": StepFailure("timeout")}
        world.start()
        world.steps[DESIGN].fail = {}
        assert world.resume().run.status is RunStatus.SUCCEEDED
        assert world.executed() == [1, 2, 1]
        first, second = world.attempts(DESIGN)
        assert (second.attempt, second.trigger_kind) == (2, AttemptTrigger.RECOVERY)
        assert first.workspace_id != second.workspace_id

    def test_the_attempt_limit_ends_the_run(self, world: World) -> None:
        world.steps[REQUIREMENTS].fail = {"execute": StepFailure("timeout")}
        world.start(max_attempts_per_step=2)
        outcome = world.resume()
        assert outcome.run.failure_reason is RunFailureReason.ATTEMPTS_EXHAUSTED
        assert world.resume().run == outcome.run
        assert world.executed() == [2, 0, 0]

    def test_a_used_up_budget_ends_the_run_and_keeps_the_result(self, world: World) -> None:
        world.steps[REQUIREMENTS].report = UsageReport(
            usage=make_counts(9_000), open_reserved_tokens=0
        )
        outcome = world.start(token_budget=10_000)
        assert outcome.run.failure_reason is RunFailureReason.BUDGET_EXHAUSTED
        assert world.executed() == [1, 0, 0]
        assert len(world.detail().artifacts) == 1

    def test_reaching_the_token_limit_with_the_whole_budget_ends_the_run(
        self, world: World
    ) -> None:
        world.steps[REQUIREMENTS].fail = {
            "execute": StepFailure("token_limit", token_limit_reached=True)
        }
        outcome = world.start(token_budget=20_000)
        assert outcome.run.failure_reason is RunFailureReason.BUDGET_EXHAUSTED

    def test_an_unexpected_error_shows_only_its_type(self, world: World) -> None:
        world.steps[REQUIREMENTS].fail = {"execute": KeyError("secret")}
        outcome = world.start()
        assert (outcome.error_code, outcome.error_type) == ("internal_error", "KeyError")
        assert world.attempts()[0].charged_tokens == 1_500

    @pytest.mark.parametrize(
        "output",
        [
            None,
            StepOutput(OUTPUTS[DESIGN], "t", "m"),
            StepOutput(Notes.model_construct(notes=5), "t", "m"),  # type: ignore[arg-type]
            StepOutput(OUTPUTS[REQUIREMENTS], "", "m"),
            StepOutput(OUTPUTS[REQUIREMENTS], "t", ""),
        ],
        ids=["nothing", "another model", "unchecked model", "no title", "no model name"],
    )
    def test_an_invalid_result_is_never_saved(self, world: World, output: Any) -> None:
        world.steps[REQUIREMENTS].output = output
        outcome = world.start()
        assert (outcome.run.status, outcome.error_code) == (RunStatus.PAUSED, "invalid_output")
        assert world.detail().artifacts == ()
        assert world.attempts()[0].charged_tokens == 1_500

    def test_a_wrong_setting_saves_no_attempt(self, world: World) -> None:
        world.steps[REQUIREMENTS].agent_token_limit = 100
        with pytest.raises(ValueError, match="agent_token_limit"):
            world.start()
        assert (world.attempts(), world.steps[REQUIREMENTS].prepared) == ([], 0)


class TestUsage:
    """What an attempt is charged. A problem must never make it cheaper."""

    @pytest.mark.parametrize("ending", ["timeout", "interrupt", "unexpected", "success"])
    @pytest.mark.parametrize(
        ("report", "charge"),
        [
            (UsageReport(usage=make_counts(100), open_reserved_tokens=0), 100),
            (UsageReport(usage=make_counts(100), open_reserved_tokens=7), 107),
            (UsageReport(usage=make_counts(100), open_reserved_tokens=None), 20_000),
            (UsageReport(usage=None, open_reserved_tokens=0), 20_000),
            (UNKNOWN, 20_000),
            (None, 20_000),
            (0, 20_000),
            ({"usage": None, "open_reserved_tokens": 0}, 20_000),
            (UsageReport.model_construct(usage=0, open_reserved_tokens=0), 20_000),  # type: ignore[arg-type]
            (RuntimeError("secret"), 20_000),
            (KeyboardInterrupt(), 20_000),
        ],
        ids=lambda value: str(value)[:40],
    )
    def test_reports(self, world: World, ending: str, report: Any, charge: int) -> None:
        step = world.steps[REQUIREMENTS]
        world.steps[DESIGN].fail = {"prepare": StepFailure("stop_here")}
        errors: dict[str, BaseException] = {
            "timeout": StepFailure("timeout"),
            "interrupt": KeyboardInterrupt(),
            "unexpected": RuntimeError("secret"),
        }
        if ending in errors:
            step.fail["execute"] = errors[ending]
        if isinstance(report, BaseException):
            step.fail["usage"] = report
        else:
            step.report = report
        if ending == "interrupt" or isinstance(report, KeyboardInterrupt):
            with pytest.raises(KeyboardInterrupt):
                world.start()
            assert world.steps[DESIGN].prepared == 0  # Ctrl+C is never forgotten
        else:
            world.start()
        (attempt,) = world.attempts()
        assert attempt.charged_tokens == charge
        assert (
            attempt.status
            is {
                "timeout": StageStatus.FAILED,
                "interrupt": StageStatus.INTERRUPTED,
                "unexpected": StageStatus.FAILED,
                "success": StageStatus.SUCCEEDED,  # a paid result is saved in any case
            }[ending]
        )

    @pytest.mark.parametrize(
        "error", [StepFailure("setup"), RuntimeError("secret"), KeyboardInterrupt()]
    )
    def test_a_failed_preparation_costs_nothing_and_is_cleaned_up(
        self, world: World, error: BaseException
    ) -> None:
        step = world.steps[REQUIREMENTS]
        step.fail = {"prepare": error}
        if isinstance(error, KeyboardInterrupt):
            with pytest.raises(KeyboardInterrupt):
                world.start()
        else:
            assert world.start().run.status is RunStatus.PAUSED
        (attempt,) = world.attempts()
        assert (attempt.charged_tokens, attempt.charge_basis) == (0, ChargeBasis.MEASURED)
        assert (step.executed, step.reported) == (0, 0)
        assert step.cleaned == [attempt.workspace_id]


class TestCleanup:
    def test_a_failure_is_reported_and_blocks_nothing(self, world: World) -> None:
        world.steps[REQUIREMENTS].fail = {"clean_up": OSError("secret path")}
        outcome = world.start()
        assert outcome.run.status is RunStatus.SUCCEEDED
        assert outcome.cleanup_failed

    def test_ctrl_c_during_it_ends_the_command_after_the_result_is_saved(
        self, world: World
    ) -> None:
        world.steps[REQUIREMENTS].fail = {"clean_up": KeyboardInterrupt()}
        with pytest.raises(KeyboardInterrupt):
            world.start()
        assert world.attempts()[0].status is StageStatus.SUCCEEDED
        assert world.executed() == [1, 0, 0]
        world.steps[REQUIREMENTS].fail = {}
        world.resume()
        assert world.executed() == [1, 1, 1]


def abandon(world: World, stage: Stage = REQUIREMENTS) -> None:
    """Leave the state of a killed process: the attempt is started, and nothing else happened."""

    class Killed(BaseException):
        pass

    world.steps[stage].fail = {"execute": Killed()}
    index = STAGES.index(stage) + 1
    world.store.plan = {("stop", number): ("before", Killed()) for number in (1, 2)}
    with pytest.raises(Killed):
        world.start()
    world.steps[stage].fail = {}
    world.steps[stage].cleaned.clear()
    assert world.attempts(stage)[-1].status is StageStatus.RUNNING
    assert len(world.detail().stages) == index + 1


class TestAbandonedAttempt:
    def test_it_is_charged_its_allowance_and_the_step_comes_again(self, world: World) -> None:
        abandon(world, DESIGN)
        assert world.resume().run.status is RunStatus.SUCCEEDED
        first, second = world.attempts(DESIGN)
        assert (first.status, first.error_code) == (StageStatus.INTERRUPTED, "process_ended")
        assert (first.charged_tokens, first.charge_basis) == (20_000, ChargeBasis.CONSERVATIVE)
        assert world.steps[DESIGN].cleaned == [first.workspace_id, second.workspace_id]
        assert world.executed() == [1, 2, 1]

    def test_its_charge_can_end_the_run(self, world: World) -> None:
        # The first run gets everything, so nothing is left for another attempt.
        world.steps[REQUIREMENTS].agent_token_limit = 200_000
        abandon(world)
        outcome = world.resume()
        assert outcome.run.failure_reason is RunFailureReason.BUDGET_EXHAUSTED
        assert world.executed() == [1, 0, 0]

    @pytest.mark.parametrize("moment", ["before", "after"])
    @pytest.mark.parametrize("error", [KeyboardInterrupt(), SaveUncertainError("?")])
    def test_a_problem_while_it_is_stopped(
        self, world: World, moment: str, error: BaseException
    ) -> None:
        abandon(world)
        world.store = FailingStore(world.path)
        world.store.plan = {("stop", 1): (moment, error)}
        if isinstance(error, KeyboardInterrupt):
            with pytest.raises(KeyboardInterrupt):
                world.engine().resume(world.run_id)
            assert world.executed() == [1, 0, 0]
        else:
            world.engine().resume(world.run_id)
            assert world.executed() == [2, 1, 1]
        assert world.attempts()[0].charged_tokens == 20_000


class TestRefusedRuns:
    """A refused run stays unchanged, byte for byte, even with an abandoned attempt."""

    def refuse(self, world: World, error: type[Exception], **resume: Any) -> None:
        before = world.path.read_bytes()
        executed = world.executed()
        with pytest.raises(error):
            world.resume(**resume)
        assert world.path.read_bytes() == before
        assert world.executed() == executed

    @pytest.mark.parametrize("abandoned", [False, True])
    @pytest.mark.parametrize(
        "workflow",
        [
            WorkflowDefinition(version="test/2", steps=WORKFLOW.steps),
            WorkflowDefinition(
                version="test/1",
                steps=(make_step(schema_version="notes/2"), *WORKFLOW.steps[1:]),
            ),
            WorkflowDefinition(
                version="test/1", steps=(make_step(output_model=Design), *WORKFLOW.steps[1:])
            ),
        ],
        ids=["version", "format", "model"],
    )
    def test_another_workflow(
        self, world: World, workflow: WorkflowDefinition, abandoned: bool
    ) -> None:
        if abandoned:
            abandon(world, DESIGN)
        else:
            world.steps[DESIGN].fail = {"execute": StepFailure("timeout")}
            world.start()
        self.refuse(world, IncompatibleRunError, workflow=workflow)
        # With the right workflow, it still continues.
        world.steps[DESIGN].fail = {}
        assert world.resume().run.status is RunStatus.SUCCEEDED

    def test_damage_does_not_make_an_incompatible_run_fail(self, world: World) -> None:
        abandon(world, DESIGN)
        damage(world)
        workflow = WorkflowDefinition(version="test/2", steps=WORKFLOW.steps)
        self.refuse(world, IncompatibleRunError, workflow=workflow)

    def test_a_locked_run(self, world: World) -> None:
        abandon(world)
        with hold_run_lock(world.path, world.run_id):
            self.refuse(world, RunLockedError)

    def test_an_unknown_run_leaves_no_lock_file(self, world: World) -> None:
        for run_id in ("run_unknown", "../secret"):
            world.run_id = run_id
            self.refuse(world, RunNotFoundError)
        assert not (world.path.parent / "locks").exists()

    def test_an_open_folder(self, world: World) -> None:
        abandon(world)
        world.path.parent.chmod(0o755)
        self.refuse(world, UnsafeLocationError)
        with pytest.raises(UnsafeLocationError):
            world.start()


def damage(world: World, *, stage: Stage = REQUIREMENTS) -> None:
    """Change an artifact's text in the file, as a faulty disk could."""
    conn = sqlite3.connect(world.path)
    (rule,) = conn.execute(
        "SELECT sql FROM sqlite_master WHERE name = 'artifacts_no_update'"
    ).fetchone()
    conn.execute("DROP TRIGGER artifacts_no_update")
    conn.execute("UPDATE artifacts SET content = 'secret damage' WHERE stage = ?", (stage,))
    conn.execute(rule)  # the same rule again, so that the store still accepts the file
    conn.commit()
    conn.close()


class TestDamage:
    def test_a_paused_run_is_marked_and_the_artifact_never_passed_on(self, world: World) -> None:
        world.steps[DESIGN].fail = {"execute": StepFailure("timeout")}
        world.start()
        damage(world)
        outcome = world.resume()
        assert outcome.damaged
        assert outcome.run.failure_reason is RunFailureReason.DAMAGED_DATA
        assert world.executed() == [1, 1, 0]

    def test_an_abandoned_attempt_is_charged_first(self, world: World) -> None:
        abandon(world, DESIGN)
        damage(world)
        outcome = world.resume()
        assert outcome.run.failure_reason is RunFailureReason.DAMAGED_DATA
        assert world.attempts(DESIGN)[0].charged_tokens == 20_000
        assert world.executed() == [1, 1, 0]

    def test_a_finished_run_is_reported_and_not_changed(self, world: World) -> None:
        world.start()
        damage(world, stage=CODING)
        before = world.path.read_bytes()
        outcome = world.resume()
        assert outcome.damaged
        assert outcome.run.status is RunStatus.SUCCEEDED
        assert world.path.read_bytes() == before

    def test_damage_between_two_steps_is_noticed(self, world: World) -> None:
        class Damaging(FakeStep):
            def clean_up(self, workspace_id: str) -> None:
                damage(world)

        world.steps[REQUIREMENTS] = Damaging(REQUIREMENTS)
        assert world.start().run.failure_reason is RunFailureReason.DAMAGED_DATA
        assert world.executed() == [1, 0, 0]


class TestSavingTheResult:
    """Only saving is repeated, with the same data. The step never runs again by itself."""

    @pytest.mark.parametrize("moment", ["before", "after"])
    @pytest.mark.parametrize("error", [KeyboardInterrupt(), SaveUncertainError("?")])
    def test_an_unknown_outcome_is_cleared_up_with_the_same_data(
        self, world: World, moment: str, error: BaseException
    ) -> None:
        world.store.plan = {("complete", 1): (moment, error)}
        if isinstance(error, KeyboardInterrupt):
            with pytest.raises(KeyboardInterrupt):
                world.start()
            assert world.executed() == [1, 0, 0]
        else:
            assert world.start().run.status is RunStatus.SUCCEEDED
            assert world.executed() == [1, 1, 1]
        first, second = [arg for name, arg in world.store.calls if name == "complete"][:2]
        assert first is second  # the same object, so the same text, IDs and usage
        assert world.steps[REQUIREMENTS].reported == 1
        (attempt,) = world.attempts()
        assert (attempt.status, attempt.charged_tokens) == (StageStatus.SUCCEEDED, 1_500)

    @pytest.mark.parametrize("moment", ["before", "after"])
    @pytest.mark.parametrize(
        "second", [SaveUncertainError("?"), NotSavedError("?"), KeyboardInterrupt()]
    )
    def test_if_it_stays_unknown_the_result_is_handed_over(
        self, world: World, moment: str, second: BaseException
    ) -> None:
        world.store.plan = {
            ("complete", 1): (moment, SaveUncertainError("?")),
            ("complete", 2): ("before", second),
        }
        with pytest.raises(OutputNotSavedError) as caught:
            world.start()
        assert not caught.value.certain  # a later "not saved" says nothing about the first try
        assert caught.value.artifact.content == OUTPUTS[REQUIREMENTS].model_dump_json()
        assert "wishlist" not in f"{caught.value}{caught.value!r}"
        assert caught.value.__context__ is None
        assert [name for name, _ in world.store.calls].count("stop") == 0
        assert world.steps[REQUIREMENTS].cleaned
        # Resuming finds out what is true. The step runs again only if nothing was saved.
        assert world.resume().run.status is RunStatus.SUCCEEDED
        assert world.executed() == ([1, 1, 1] if moment == "after" else [2, 1, 1])

    def test_if_it_is_certainly_not_saved_the_known_usage_is_charged(self, world: World) -> None:
        world.store.plan = {("complete", 1): ("before", NotSavedError("disk full"))}
        with pytest.raises(OutputNotSavedError) as caught:
            world.start()
        assert caught.value.certain
        (attempt,) = world.attempts()
        assert (attempt.error_code, attempt.charged_tokens) == ("save_failed", 1_500)
        assert world.executed() == [1, 0, 0]

    def test_a_failed_stop_does_not_hide_the_result(self, world: World) -> None:
        world.store.plan = {
            ("complete", 1): ("before", NotSavedError("disk full")),
            ("stop", 1): ("before", NotSavedError("disk full")),
        }
        with pytest.raises(OutputNotSavedError) as caught:
            world.start()
        assert caught.value.certain
        assert world.resume().run.status is RunStatus.SUCCEEDED
        assert world.attempts()[0].charged_tokens == 20_000


class TestRefusedStart:
    def test_without_an_attempt_no_step_is_prepared(self, world: World) -> None:
        class Refusing(FailingStore):
            def start_attempt(self, new: Any) -> Any:
                run = super().mark_run_damaged(new.run_id, expected=RunStatus.RUNNING)
                return StartResult(run=run, attempt=None)

        world.store = Refusing(world.path)
        outcome = world.start()
        assert (outcome.run.status, outcome.error_code) == (RunStatus.FAILED, None)
        step = world.steps[REQUIREMENTS]
        assert (step.prepared, step.executed, step.cleaned) == (0, 0, [])


class TestInterruptedCreate:
    @pytest.mark.parametrize("moment", ["before", "after"])
    @pytest.mark.parametrize("error", [KeyboardInterrupt(), SaveUncertainError("?")])
    def test_the_user_knows_the_id_and_can_find_out(
        self, world: World, moment: str, error: BaseException
    ) -> None:
        world.store.plan = {("create", 1): (moment, error)}
        with pytest.raises(type(error)):
            world.start()
        assert world.run_id
        assert world.executed() == [0, 0, 0]
        if moment == "before":
            with pytest.raises(RunNotFoundError):
                world.resume()
        else:
            assert world.resume().run.status is RunStatus.SUCCEEDED


class TestUncertainStart:
    @pytest.mark.parametrize("moment", ["before", "after"])
    @pytest.mark.parametrize("error", [KeyboardInterrupt(), SaveUncertainError("?")])
    def test_no_step_runs_and_nothing_is_charged(
        self, world: World, moment: str, error: BaseException
    ) -> None:
        world.store.plan = {("start", 1): (moment, error)}
        with pytest.raises(type(error)):
            world.start()
        step = world.steps[REQUIREMENTS]
        assert (step.prepared, step.executed, step.cleaned) == (0, 0, [])
        attempts = world.attempts()
        if moment == "before":
            assert attempts == []
        else:
            (attempt,) = attempts
            assert (attempt.status, attempt.charged_tokens) == (StageStatus.INTERRUPTED, 0)
        assert world.resume().run.status is RunStatus.SUCCEEDED
        assert world.executed() == [1, 1, 1]

    def test_a_certain_failure_is_not_followed_by_a_stop(self, world: World) -> None:
        world.store.plan = {("start", 1): ("before", NotSavedError("busy"))}
        with pytest.raises(NotSavedError):
            world.start()
        assert [name for name, _ in world.store.calls] == ["create", "start"]

    def test_if_it_can_not_be_stopped_either_the_allowance_stays_reserved(
        self, world: World
    ) -> None:
        world.store.plan = {
            ("start", 1): ("after", SaveUncertainError("?")),
            ("stop", 1): ("before", NotSavedError("busy")),
        }
        with pytest.raises(SaveUncertainError):
            world.start()
        assert world.resume().run.status is RunStatus.SUCCEEDED
        assert world.attempts()[0].charged_tokens == 20_000  # the new process can't prove zero


class TestReplacedDatabase:
    @pytest.mark.parametrize("method", ["prepare", "execute", "usage", "clean_up"])
    def test_the_work_stops_and_the_other_file_is_not_changed(
        self, world: World, tmp_path: Path, method: str
    ) -> None:
        other = create_live_database(tmp_path / "other")
        before = content(other)

        class Replacing(FakeStep):
            def _maybe_fail(self, name: str) -> None:
                if name == method:
                    os.replace(other, world.path)

        world.steps[REQUIREMENTS] = Replacing(REQUIREMENTS)
        expected = DatabaseReplacedError if method == "clean_up" else OutputNotSavedError
        with pytest.raises(expected):
            world.start()
        assert world.executed() == [1, 0, 0]
        assert content(world.path) == before

    def test_after_an_interrupted_start_it_is_never_taken_as_not_saved(
        self, world: World, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        other = create_live_database(tmp_path / "other")

        class Replacing(FailingStore):
            def start_attempt(self, new: Any) -> Any:
                super().start_attempt(new)
                os.replace(other, world.path)
                raise KeyboardInterrupt

        world.store = Replacing(world.path)
        with pytest.raises(KeyboardInterrupt):
            world.start()
        assert "attempt not stopped" in caplog.text
        assert "DatabaseReplacedError" in caplog.text


POINTS = [
    (name, number, moment, kind)
    for name, times in (("start", 3), ("stop", 1), ("complete", 3))
    for number in range(1, times + 1)
    for moment in ("before", "after")
    for kind in ("interrupt", "uncertain", "not saved")
    if (moment, kind) != ("after", "not saved")  # the store never says so after saving
]


class TestEveryPoint:
    @pytest.mark.parametrize(("name", "number", "moment", "kind"), POINTS)
    def test_a_problem_at_any_save_is_recovered_without_repeating_finished_steps(
        self, world: World, name: str, number: int, moment: str, kind: str
    ) -> None:
        errors: dict[str, BaseException] = {
            "interrupt": KeyboardInterrupt(),
            "uncertain": SaveUncertainError("?"),
            "not saved": NotSavedError("?"),
        }
        world.store.plan = {(name, number): (moment, errors[kind])}
        if name == "stop":
            world.steps[DESIGN].fail = {"execute": StepFailure("timeout")}
        with suppress(KeyboardInterrupt, RunStoreError, OutputNotSavedError):
            world.start()
        world.steps[DESIGN].fail = {}
        done_before = {a.stage for a in world.detail().stages if a.status is StageStatus.SUCCEEDED}
        executed_before = dict(zip(STAGES, world.executed(), strict=True))

        assert world.resume().run.status is RunStatus.SUCCEEDED
        for stage in STAGES:
            attempts = world.attempts(stage)
            assert [a.attempt for a in attempts] == list(range(1, len(attempts) + 1))
            assert [a.status for a in attempts].count(StageStatus.SUCCEEDED) == 1
            again = world.steps[stage].executed - executed_before[stage]
            assert again == (0 if stage in done_before else 1)
            for attempt in attempts:  # an execution is never charged less than it reported
                assert attempt.charged_tokens in (0, 1_500, 20_000)
            charged = sum(a.charged_tokens or 0 for a in attempts)
            assert charged >= 1_500 * world.steps[stage].executed
        assert len(world.detail().artifacts) == 3


class TestPrivacy:
    def test_no_content_gets_into_logs_or_messages(
        self, world: World, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)
        secret = "s3cret-marker"
        notes = Notes(notes=(secret,))
        world.steps[REQUIREMENTS].output = StepOutput(notes, secret, "test-model")
        texts: list[str] = []
        plans: list[dict[tuple[str, int], tuple[str, BaseException]]] = [
            {},
            {("complete", 1): ("before", NotSavedError(secret))},
            {("complete", 1): ("after", SaveUncertainError(secret)),
             ("complete", 2): ("before", NotSavedError(secret))},
            {("stop", 1): ("before", NotSavedError(secret))},
        ]  # fmt: skip
        for plan in plans:
            for method in ("prepare", "execute", "usage", "clean_up"):
                world.store = FailingStore(world.path)
                world.store.plan = plan
                world.steps[DESIGN].fail = {method: RuntimeError(secret)}
                try:
                    texts.append(repr(world.start(title=secret, summary=secret)))
                except OutputNotSavedError as error:
                    texts += [str(error), repr(error)]
                except RunStoreError:
                    pass  # the store's own error, whose text the test above has chosen
        texts += [repr(context) for context in world.steps[DESIGN].contexts]
        texts += [repr(world.steps[REQUIREMENTS].output)]
        assert len(texts) > 16
        assert secret not in "".join(texts)
        assert "RuntimeError" in caplog.text  # the type is there
        assert secret not in caplog.text

    def test_pydantic_prints_no_warning_with_an_invalid_result(
        self, world: World, recwarn: pytest.WarningsRecorder
    ) -> None:
        # Such a warning would contain the value and go to the terminal.
        step = world.steps[REQUIREMENTS]
        invalid: Any = "s3cret-marker"
        step.output = StepOutput(Notes.model_construct(notes=invalid), "t", "m")
        step.report = UsageReport.model_construct(usage=invalid, open_reserved_tokens=0)
        assert world.start().error_code == "invalid_output"
        assert [str(warning.message) for warning in recwarn] == []

    @pytest.mark.parametrize("code", ["", "Rate limit", "x" * 65, "a\n", "it's"])
    def test_an_error_code_can_not_be_a_message(self, code: str) -> None:
        with pytest.raises(ValueError, match="fixed code"):
            StepFailure(code)
