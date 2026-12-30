"""Runs a workflow: starts a run, or continues one that stopped (ADR-0011, ADR-0013).

The order of the steps is fixed and follows from the stored state alone. The rules that matter most:

- **One process.** Everything after choosing the IDs happens while the run's lock is held.
- **Permission first.** A step is prepared and executed only after ``RunStore`` has returned its
  attempt.
- **Never twice on its own.** A step that stopped is executed again only if a person resumes the
  run. Only saving is ever repeated, with exactly the same data.
- **Refuse before writing.** A run that doesn't fit the workflow is refused before recovery saves
  anything.
- **Usage is never guessed too low.** Zero is reported only for an attempt of this process that was
  never executed. Everything else comes from the step's own report, or is unknown.

Ideas, model output and the texts of unexpected errors never get into messages or the log.
"""

import logging
import secrets
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

from pydantic import ValidationError

from agentic_sdlc.domain.budget import TokenCounts, UsageReport
from agentic_sdlc.domain.models import (
    DomainModel,
    NonEmptyStr,
    PositiveCount,
    Priority,
    RunStatus,
    Stage,
    StageExecution,
    StageStatus,
    WorkflowRun,
)
from agentic_sdlc.orchestration.definition import StepDefinition, WorkflowDefinition
from agentic_sdlc.orchestration.progress import Progress, check_progress, is_last_step
from agentic_sdlc.orchestration.run_lock import hold_run_lock
from agentic_sdlc.orchestration.step import Step, StepContext, StepFailure, StepOutput, StepRun
from agentic_sdlc.storage.run_store import (
    CompletedAttempt,
    NewArtifact,
    NewAttempt,
    NewRun,
    RunNotFoundError,
    RunStore,
    SaveUncertainError,
    StoppedAttempt,
)

logger = logging.getLogger(__name__)

UNKNOWN_USAGE = UsageReport(usage=None, open_reserved_tokens=None)
NOTHING_USED = UsageReport(
    usage=TokenCounts(
        input_tokens=0,
        output_tokens=0,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
    ),
    open_reserved_tokens=0,
)


class WorkflowRequest(DomainModel):
    """A feature request and the limits of its run. The limits can't be changed later."""

    title: NonEmptyStr
    summary: NonEmptyStr
    requested_by: NonEmptyStr
    priority: Priority = Priority.MEDIUM
    max_attempts_per_step: PositiveCount = 3
    token_budget: PositiveCount = 200_000
    min_output_tokens: PositiveCount = 2_000


@dataclass(frozen=True)
class RunOutcome:
    """How far a run got. ``run`` is its stored state: succeeded, paused or failed."""

    run: WorkflowRun
    damaged: bool = False  # stored data contradicts itself; a finished run isn't changed by this
    error_code: str | None = None  # why the last step stopped
    error_type: str | None = None  # the type of an unexpected error, never its text
    cleanup_failed: bool = False  # an attempt's workspace may still exist


class OutputNotSavedError(Exception):
    """A step gave a valid result, but it isn't confirmed as saved. The run has stopped.

    ``artifact`` holds the result, so that it can be shown to the user. Never log it. If ``certain``
    is true, it was not saved. Otherwise nobody knows, and resuming the run will show it.
    """

    def __init__(self, artifact: NewArtifact, *, certain: bool) -> None:
        super().__init__("the result was not saved" if certain else "it is unknown if it was saved")
        self.artifact = artifact
        self.certain = certain


class WorkflowEngine:
    """Runs one workflow in one live database.

    Besides the errors named below, the errors of ``RunStore`` pass through. After any of them,
    nothing is working on the run any more, and it can be resumed.
    """

    def __init__(
        self, store: RunStore, workflow: WorkflowDefinition, steps: Mapping[Stage, Step]
    ) -> None:
        if set(steps) != {step.stage for step in workflow.steps}:
            raise ValueError("there must be exactly one step object for each step of the workflow")
        self._store = store
        self._workflow = workflow
        self._steps = dict(steps)

    def start(
        self, request: WorkflowRequest, *, announce: Callable[[str], None] | None = None
    ) -> RunOutcome:
        """Create a run and work on it until it is finished or a step stops.

        ``announce`` gets the run's ID before anything is saved, so that the user knows it even if
        this is interrupted.

        Raises:
            OutputNotSavedError: a result couldn't be saved. It is in the error.
            UnsafeLocationError: the database isn't in a private folder. Nothing was saved.
        """
        run_id = _new_id("run")
        new = NewRun(
            run_id=run_id,
            feature_request_id=_new_id("fr"),
            intake_attempt_id=_new_id("att"),
            workflow_version=self._workflow.version,
            **request.model_dump(),
        )
        with hold_run_lock(self._store.path, run_id):
            if announce is not None:
                announce(run_id)
            self._store.create_run(new)
            return self._work_on(run_id)

    def resume(self, run_id: str) -> RunOutcome:
        """Continue a run that was paused or whose process ended. Completed steps never run again.

        A finished run is only checked and returned.

        Raises:
            RunNotFoundError: there is no such run.
            RunLockedError: another process is working on it. Nothing was changed.
            IncompatibleRunError: it doesn't fit this workflow. Nothing was changed.
            OutputNotSavedError, UnsafeLocationError: as for ``start``.
        """
        if self._store.get_run(run_id) is None:  # before a lock file is created for it
            raise RunNotFoundError("there is no such run")
        with hold_run_lock(self._store.path, run_id):
            return self._work_on(run_id)

    def _work_on(self, run_id: str) -> RunOutcome:
        return _Execution(self._store, self._workflow, self._steps, run_id).work()


class _Execution:
    """The work on one run, from taking its lock to releasing it."""

    def __init__(
        self,
        store: RunStore,
        workflow: WorkflowDefinition,
        steps: Mapping[Stage, Step],
        run_id: str,
    ) -> None:
        self._store = store
        self._workflow = workflow
        self._steps = steps
        self._run_id = run_id
        self._cleanup_failed = False
        # A Ctrl+C that arrived while something had to be finished first. It is raised afterwards.
        self._interrupt: BaseException | None = None

    def work(self) -> RunOutcome:
        progress = self._check()  # refuses a run that doesn't fit, before anything is saved
        if progress.running is not None:
            self._stop_abandoned(progress.running)
            progress = self._check()
        while True:
            outcome = self._finished(progress) or self._run_next_step(progress)
            if outcome is not None:
                return replace(outcome, cleanup_failed=self._cleanup_failed)
            # Read and checked again, so every step gets artifacts whose hashes were just compared.
            progress = self._check()

    def _check(self) -> Progress:
        stored = self._store.get_run_with_links(self._run_id)
        if stored is None:
            raise RunNotFoundError("there is no such run")
        return check_progress(self._workflow, *stored)

    def _finished(self, progress: Progress) -> RunOutcome | None:
        """The outcome if no step may follow. Marks an unfinished run that is damaged."""
        run = progress.detail.run
        if progress.damaged and not run.status.is_terminal:
            paused = run.status is RunStatus.PAUSED
            run = self._save(
                lambda: self._store.mark_run_damaged(
                    self._run_id, expected=RunStatus.PAUSED if paused else RunStatus.RUNNING
                )
            )
            self._raise_interrupt()
        return RunOutcome(run, damaged=progress.damaged) if run.status.is_terminal else None

    def _stop_abandoned(self, attempt: StageExecution) -> None:
        """End an attempt whose process is gone. The lock proves that nobody works on it.

        What that process used is unknown, so the attempt is charged at least its allowance.
        """
        stop = StoppedAttempt(
            attempt_id=attempt.id,
            status=StageStatus.INTERRUPTED,
            error_code="process_ended",
            report=UNKNOWN_USAGE,
        )
        self._save(lambda: self._store.stop_attempt(stop))
        self._log("abandoned attempt stopped", attempt.stage, attempt.attempt)
        if attempt.workspace_id is not None:
            self._clean_up(attempt.stage, attempt.workspace_id)
        self._raise_interrupt()

    # ----- One attempt ----------------------------------------------------------------------

    def _run_next_step(self, progress: Progress) -> RunOutcome | None:
        """Make one attempt at the next step. None means that another step follows."""
        definition = progress.next_step
        if definition is None:
            raise AssertionError("unreachable: such a run is finished or doesn't fit")
        step = self._steps[definition.stage]
        new = NewAttempt(
            attempt_id=_new_id("att"),
            run_id=self._run_id,
            stage=definition.stage,
            attempt=progress.next_attempt,
            agent_role=definition.agent_role,
            workspace_id=secrets.token_hex(16),
            prompt_version=step.prompt_version,
            agent_token_limit=step.agent_token_limit,
        )
        confirmed = prepared = False
        step_run: StepRun | None = None  # set just before it is executed
        done: CompletedAttempt | None = None
        problem: BaseException | None = None
        try:
            started = self._store.start_attempt(new)
            confirmed = True
            if started.attempt is None:  # a limit is reached, and the run is saved as failed
                return RunOutcome(started.run)
            self._log("attempt started", new.stage, new.attempt)
            prepared = True
            step_run = step.prepare(_context(progress, started.attempt))
            output = step_run.execute()
            done = self._completed(definition, progress, new, output, step_run)
        except BaseException as error:
            if isinstance(error, Exception) and not (
                confirmed or isinstance(error, SaveUncertainError)
            ):
                raise  # Start was certainly not saved
            problem = error
        # Outside of the handler, so that errors from here on don't carry the step's own error,
        # whose text can contain anything.
        if _is_interrupt(problem):
            self._interrupt = problem
        try:
            if done is not None:
                outcome = self._save_result(done)
            else:
                problem = problem or StepFailure("invalid_output")
                outcome = self._stop(new, step_run, problem, confirmed)
        finally:
            if prepared:
                self._clean_up(new.stage, new.workspace_id)
        self._raise_interrupt()  # only now, when everything is saved and cleaned up
        return outcome

    def _completed(
        self,
        definition: StepDefinition,
        progress: Progress,
        new: NewAttempt,
        output: StepOutput,
        step_run: StepRun,
    ) -> CompletedAttempt | None:
        """Everything that Complete saves, or None if the step's result isn't valid."""
        content = _checked_content(definition, output)
        if content is None:
            return None
        try:
            return CompletedAttempt(
                attempt_id=new.attempt_id,
                model=output.model,
                report=self._usage_of(step_run),
                artifact=NewArtifact(
                    artifact_id=_new_id("art"),
                    artifact_type=definition.artifact_type,
                    title=output.title,
                    content=content,
                    schema_version=definition.schema_version,
                    derived_from=tuple(artifact.artifact_id for artifact in progress.inputs),
                ),
                last_step=is_last_step(self._workflow, progress),
            )
        except ValidationError:
            return None

    def _save_result(self, done: CompletedAttempt) -> RunOutcome | None:
        try:
            run = self._save(lambda: self._store.complete_attempt(done))
        except Exception as error:
            certain = not isinstance(error, SaveUncertainError)
            self._warn("result not saved", error)
        else:
            return RunOutcome(run) if run.status.is_terminal else None
        if certain:
            # The usage is known, so don't leave the attempt to be charged as a crash.
            stop = StoppedAttempt(
                attempt_id=done.attempt_id,
                status=StageStatus.FAILED,
                error_code="save_failed",
                model=done.model,
                report=done.report,
            )
            try:
                self._save(lambda: self._store.stop_attempt(stop))
            except Exception as error:
                self._warn("attempt not stopped", error)
        raise OutputNotSavedError(done.artifact, certain=certain)

    def _stop(
        self,
        new: NewAttempt,
        step_run: StepRun | None,
        problem: BaseException,
        confirmed: bool,
    ) -> RunOutcome:
        """End an attempt without a result. Raises an interruption or uncertain Start again."""
        failure = problem if isinstance(problem, StepFailure) else None
        ends_command = _is_interrupt(problem) or not confirmed
        if failure is not None:
            code = failure.error_code
        elif ends_command:
            code = "interrupted" if _is_interrupt(problem) else "start_uncertain"
        else:
            code = "internal_error"
        stop = StoppedAttempt(
            attempt_id=new.attempt_id,
            status=StageStatus.INTERRUPTED if ends_command else StageStatus.FAILED,
            error_code=code,
            model=failure.model if failure else None,
            # Never executed: this process holds the lock and chose the attempt's ID, and preparing
            # sends nothing. That is the proof which a charge of zero needs (ADR-0012).
            report=NOTHING_USED if step_run is None else self._usage_of(step_run),
            token_limit_reached=failure.token_limit_reached if failure else False,
        )
        try:
            run = self._save(lambda: self._store.stop_attempt(stop))
        except Exception as error:
            if not ends_command:
                raise
            run = None
            # "Not found" proves that Start was never saved: the store accepts only one file.
            # After any other error, resuming the run will stop the attempt.
            if not isinstance(error, RunNotFoundError):
                self._warn("attempt not stopped", error)
        self._log(f"attempt stopped ({code})", new.stage, new.attempt)
        if ends_command or run is None:
            raise problem
        unexpected = None if failure else type(problem).__name__
        return RunOutcome(run, error_code=code, error_type=unexpected)

    # ----- Helpers ----------------------------------------------------------------------------

    def _save(self, operation: Callable[[], WorkflowRun]) -> WorkflowRun:
        """Save something. If the outcome is unknown, send exactly the same once more.

        That is safe, because every operation used here is confirmed if it is already stored. It
        repeats only the saving.

        Raises:
            SaveUncertainError: it is still unknown.
            Exception: any other error of the first try. It was certainly not saved.
        """
        try:
            return operation()
        except SaveUncertainError:
            pass
        except Exception:
            raise
        except BaseException as interrupt:
            self._interrupt = interrupt
        try:
            return operation()
        except Exception as error:
            # Even a clear error says nothing about the first try.
            self._warn("saving again failed", error)
        except BaseException as interrupt:
            self._interrupt = interrupt
        raise SaveUncertainError("it is unknown whether the change was saved")

    def _usage_of(self, step_run: StepRun) -> UsageReport:
        """The step's report, or unknown. Never zero because of a problem."""
        try:
            report = step_run.usage()
            if isinstance(report, UsageReport):
                return UsageReport.model_validate(report.model_dump(warnings="error"))
            logger.warning("workflow: usage report has a wrong type")
        except Exception as error:
            self._warn("usage report failed", error)
        except BaseException as interrupt:
            self._interrupt = interrupt
        return UNKNOWN_USAGE

    def _clean_up(self, stage: Stage, workspace_id: str) -> None:
        try:
            self._steps[stage].clean_up(workspace_id)
        except Exception as error:
            self._cleanup_failed = True
            self._warn("cleanup failed", error)
        except BaseException as interrupt:
            self._cleanup_failed = True
            self._interrupt = interrupt

    def _raise_interrupt(self) -> None:
        if self._interrupt is not None:
            raise self._interrupt

    def _log(self, event: str, stage: Stage, attempt: int) -> None:
        logger.info("workflow: %s: run=%s stage=%s attempt=%d", event, self._run_id, stage, attempt)

    def _warn(self, event: str, error: Exception) -> None:
        # Only the type. An error's text can contain anything.
        logger.warning("workflow: %s: run=%s error=%s", event, self._run_id, type(error).__name__)


def _new_id(kind: str) -> str:
    return f"{kind}_{secrets.token_hex(16)}"


def _is_interrupt(error: BaseException | None) -> bool:
    """Ctrl+C and similar: not an error of the step, but the wish to end the program."""
    return error is not None and not isinstance(error, Exception)


def _context(progress: Progress, attempt: StageExecution) -> StepContext:
    return StepContext(
        feature_request=progress.detail.feature_request,
        inputs={artifact.stage: artifact.output for artifact in progress.inputs},
        workspace_id=attempt.workspace_id or "",
        allowance_tokens=attempt.allowance_tokens or 0,
    )


def _checked_content(definition: StepDefinition, output: StepOutput) -> str | None:
    """The result as the text to store, if reading that text gives the same result again."""
    try:
        # "error": a warning would print the unexpected value, which can be model output.
        content = output.output.model_dump_json(warnings="error")
        # Also false for the result of another model, even if its text looks the same.
        same = definition.output_model.model_validate_json(content) == output.output
    except (ValueError, AttributeError):  # ValidationError is a ValueError
        return None
    return content if same else None
