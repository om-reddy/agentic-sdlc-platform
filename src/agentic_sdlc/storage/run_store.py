"""The run store: the only code that changes live runs (ADR-0011, section 5, and ADR-0012).

Every change is one operation with its own connection and one transaction. It is saved completely
or not at all. The store knows nothing about agents, models or the order of the workflow's steps.

**How a change can end:**

- It returns: the change is saved.
- ``RunNotFoundError``, ``StateConflictError``, ``StoredDataError`` or ``NotSavedError``: it is
  certainly not saved.
- ``SaveUncertainError``: nobody knows. The caller must stop, and must not send any request.
- An interruption, such as Ctrl+C: the caller must treat the outcome as unknown too, because it can
  arrive just before or just after the moment of saving.

Only the local transaction is ever tried again, and only after a fresh look at the stored state has
shown that the first try left nothing behind.

**A repeated call** of any operation except Start is confirmed without writing if everything
it would save is already stored. It is compared with the stored records, not with the earlier call's
input: two different reports that lead to the same records are the same to the store.

**A repeated Start is always refused**, because a returned attempt is permission to send paid
requests. The store returns an attempt only if SQLite confirmed this call's own commit. If it only
finds the attempt after an uncertain commit, another caller with the same input could have saved it,
so the outcome is uncertain. Within one database file, one attempt is therefore returned at most
once.

**One store works with one file for its whole life.** An empty replacement would seem to prove that
nothing was ever saved. The store therefore remembers the identity (device and file number) of the
first file that it used, and refuses every other one with ``DatabaseReplacedError``. If that happens
while it looks again after an uncertain commit, the outcome stays uncertain. It can't notice a file
whose content was overwritten in place, a new file that got the number of a deleted one (possible on
Linux), or a replacement after the last look.

**Never show an error's cause or traceback to a user.** The messages of this module's own errors are
safe, but the errors behind them can contain details of stored records.
"""

import logging
import sqlite3
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol, Self

from pydantic import BaseModel, Field, ValidationError, model_validator

from agentic_sdlc.domain.budget import (
    TokenCounts,
    UsageReport,
    determine_charge,
    failure_after_stop,
    failure_after_success,
    refusal_reason,
    stored_usage,
    tokens_left,
)
from agentic_sdlc.domain.models import (
    AgentRole,
    Artifact,
    ArtifactLink,
    ArtifactType,
    AttemptTrigger,
    DomainModel,
    ErrorCode,
    ExecutionMode,
    FeatureRequest,
    LinkRelation,
    NonEmptyStr,
    PositiveCount,
    Priority,
    RunDetail,
    RunFailureReason,
    RunStatus,
    Stage,
    StageExecution,
    StageStatus,
    WorkflowRun,
    WorkspaceId,
    hash_content,
)
from agentic_sdlc.storage.database import (
    primary_error_code,
    require_durable_writes,
    utc_text,
    verify_durable_writes,
)
from agentic_sdlc.storage.repository import WorkflowRepository
from agentic_sdlc.storage.schema import (
    DatabaseKind,
    UnsupportedDatabaseError,
    open_existing_database,
    require_current_database,
)

logger = logging.getLogger(__name__)

COMMIT_TRIES = 3
"""How often one commit is sent while another connection is reading."""

SAVE_TRIES = 3
"""How often a transaction is carried out if each commit fails and proves to be unsaved."""

type _FileIdentity = tuple[int, int]
"""Device and file number: which file it is, whatever its name or content."""


# ----- Errors -----------------------------------------------------------------------------


class RunStoreError(Exception):
    """A problem with a live run's stored state. Messages never contain ideas or model output."""


class RunNotFoundError(RunStoreError):
    """There is no such run or attempt. Nothing was saved."""


class StateConflictError(RunStoreError):
    """The stored state isn't the one that the operation expects. Nothing was saved."""


class NotSavedError(RunStoreError):
    """The change could not be saved, and it is certain that nothing was."""


class SaveUncertainError(RunStoreError):
    """It could not be found out whether the change was saved. Stop, and send no request."""


class StoredDataError(RunStoreError):
    """A stored record is missing or breaks the rules of its model, so it can't be used."""


class DatabaseReplacedError(UnsupportedDatabaseError):
    """This isn't the file that the store has used before. Stop: nothing was saved by this call."""


# ----- Input ------------------------------------------------------------------------------


class NewRun(DomainModel):
    """What a new run needs. The caller chooses the IDs, so a repeated call can be recognized."""

    run_id: NonEmptyStr
    feature_request_id: NonEmptyStr
    intake_attempt_id: NonEmptyStr
    title: Annotated[str, Field(min_length=1, max_length=200)]
    summary: NonEmptyStr
    requested_by: NonEmptyStr
    priority: Priority
    workflow_version: NonEmptyStr
    max_attempts_per_step: PositiveCount
    token_budget: PositiveCount
    min_output_tokens: PositiveCount

    @model_validator(mode="after")
    def _check_budget(self) -> Self:
        if self.token_budget < self.min_output_tokens:
            raise ValueError("token_budget must not be below min_output_tokens")
        return self


class NewAttempt(DomainModel):
    """What a new attempt of an agent step needs. The store decides its trigger and allowance.

    ``attempt`` is the number that the caller expects. A caller with outdated information is
    refused, because the number is no longer the next one.
    """

    attempt_id: NonEmptyStr
    run_id: NonEmptyStr
    stage: Stage
    attempt: PositiveCount
    agent_role: AgentRole
    workspace_id: WorkspaceId
    prompt_version: NonEmptyStr
    agent_token_limit: PositiveCount

    @model_validator(mode="after")
    def _check_role(self) -> Self:
        if self.agent_role is AgentRole.ORCHESTRATOR:
            raise ValueError("only an agent step can be started")
        return self


class StartResult(DomainModel):
    """The run after Start. ``attempt`` is None if a limit was reached and the run failed."""

    run: WorkflowRun
    attempt: StageExecution | None


class StoppedAttempt(DomainModel):
    """How an attempt ended without a result.

    ``report`` states what is known about its usage. Zero usage with 0 open reservations means that
    certainly no paid request was sent. After an interrupted or uncertain Start, only the process
    that chose the attempt's ID may say so, and only if it can prove it (ADR-0012, section 2). The
    store can't check that. A later process must report both parts as unknown (None).

    ``token_limit_reached`` says that the attempt used up its own token limit.
    """

    attempt_id: NonEmptyStr
    status: Literal[StageStatus.FAILED, StageStatus.INTERRUPTED]
    error_code: ErrorCode
    model: NonEmptyStr | None = None
    report: UsageReport
    token_limit_reached: bool = False


class NewArtifact(DomainModel):
    """The validated output of a step, as text. The store calculates its hash and version.

    ``derived_from`` names the artifacts that were its input. They must belong to the same run.

    The caller must check what needs the workflow definition or the content (Step 4.5): that
    ``artifact_type`` is what the attempt's step produces, that ``derived_from`` names exactly the
    artifacts the step has used, and that each of them still matched its hash.
    """

    artifact_id: NonEmptyStr
    artifact_type: ArtifactType
    title: NonEmptyStr
    content: NonEmptyStr
    schema_version: NonEmptyStr
    derived_from: tuple[NonEmptyStr, ...] = ()

    @model_validator(mode="after")
    def _check_parents(self) -> Self:
        if len(set(self.derived_from)) != len(self.derived_from):
            raise ValueError("derived_from must not name an artifact twice")
        if self.artifact_id in self.derived_from:
            raise ValueError("an artifact cannot be its own parent")
        return self


class CompletedAttempt(DomainModel):
    """How an attempt succeeded.

    ``last_step`` is the caller's claim that every step of the workflow has now completed. The store
    doesn't know the workflow, so it can't check this. A wrong claim finishes the run too early.
    """

    attempt_id: NonEmptyStr
    model: NonEmptyStr
    report: UsageReport
    artifact: NewArtifact
    last_step: bool


# ----- The store --------------------------------------------------------------------------


class _Change[T](Protocol):
    """One operation. ``detail`` is the stored run with all its records, or None."""

    def read(self, conn: sqlite3.Connection) -> RunDetail | None:
        """Find the run that this operation is about."""

    def find_result(self, detail: RunDetail | None) -> T | None:
        """The result if this exact operation is already stored completely, or None if not at all.

        Raises ``StateConflictError`` if only a part of it, or something different, is stored, and
        ``RunNotFoundError`` if there is nothing to change.
        """

    def apply(self, conn: sqlite3.Connection, detail: RunDetail | None, now: datetime) -> T:
        """Check the conditions and write. Never commits.

        ``now`` is later than the stored times of the run, its attempts and artifacts.
        """


def utc_now() -> datetime:
    """The current time in UTC."""
    return datetime.now(UTC)


class RunStore:
    """Creates and changes live runs in one existing live database.

    Besides the errors above, a method raises ``UnsupportedDatabaseError`` if the file is missing
    or isn't a current live database (``DatabaseReplacedError`` if it isn't the same file as
    before), and ``IntegritySettingError`` if a needed SQLite setting
    can't be turned on. In both cases, nothing was saved. The same is true for any other error,
    which would be a programming mistake.
    """

    def __init__(
        self,
        path: Path,
        *,
        clock: Callable[[], datetime] = utc_now,
        wait_seconds: float = 5.0,
    ) -> None:
        """Remember the settings. The file isn't opened before the first operation.

        Args:
            path: the live database. It must exist: the store never creates one.
            clock: the current time, with a time zone. Replaced in tests.
            wait_seconds: the longest time to wait for another connection's lock. SQLite can give up
                sooner.
        """
        self._path = path
        self._clock = clock
        self._wait_seconds = wait_seconds
        self._file: _FileIdentity | None = None  # set by the first successful opening

    @property
    def path(self) -> Path:
        """The database file, for the lock files that belong next to it."""
        return self._path

    def get_run(self, run_id: str) -> RunDetail | None:
        """Return a run with all its records as they were at one moment, or None.

        Raises:
            StoredDataError: a record can't be used.
            sqlite3.Error: the database was locked for too long, or can't be read.
        """
        with self._transaction("BEGIN") as conn:
            return _read_run(conn, run_id)

    def get_run_with_links(self, run_id: str) -> tuple[RunDetail, frozenset[ArtifactLink]] | None:
        """Like ``get_run``, with all links from the run's artifacts to their parents."""
        with self._transaction("BEGIN") as conn:
            detail = _read_run(conn, run_id)
            if detail is None:
                return None
            links = [link for a in detail.artifacts for link in _read_links(conn, a.id)]
            return detail, frozenset(links)

    def create_run(self, new: NewRun) -> WorkflowRun:
        """Save the feature request, the run and its completed intake step.

        Calling it again with the same input changes nothing and returns the run as it is now.

        Raises:
            StateConflictError: the run ID belongs to a run that was created from other input.
            NotSavedError: another ID is already in use, or the database couldn't save.
        """
        return self._write(_Create(new))

    def start_attempt(self, new: NewAttempt) -> StartResult:
        """Save a new attempt with its token allowance, before it does any work.

        **Only a returned attempt is permission to send paid requests.** After any error or
        interruption, send none. If a limit is reached, the run is saved as failed, and the result
        has no attempt.

        A step that has succeeded can't be started again. A repeated call is refused.

        The caller must choose a new random attempt ID for each call and hold the run's process
        lock (Step 4.5). The store doesn't know who owns an attempt: without the lock, another
        process could stop it while its requests are still running.

        Raises:
            RunNotFoundError: there is no such run.
            StateConflictError: the run has finished, an attempt is running, the step has
                succeeded, ``attempt`` isn't the next number, or this attempt ID was already used.
            ValueError: the agent's own token limit is below the run's minimum. Nothing is saved.
        """
        return self._write(_Start(new))

    def record_usage(self, attempt_id: str, usage: TokenCounts) -> None:
        """Save what a running attempt has used so far.

        ``usage`` is the total since the attempt started, not only that of the last request. It is
        informative: the charge doesn't depend on it, but is never below it. Every failure is still
        raised.

        Raises:
            RunNotFoundError: there is no such attempt.
            StateConflictError: the attempt has ended, or a number is below the stored one.
        """
        self._write(_RecordUsage(attempt_id, usage))

    def stop_attempt(self, stop: StoppedAttempt) -> WorkflowRun:
        """End a running attempt without a result, and charge it.

        The run becomes ``paused`` if another attempt is allowed, or ``failed`` with the reason.
        If exactly this end is already stored, nothing changes, and the run is returned as it is
        now, even if it has moved on. That confirms the stored attempt with its status, error code,
        model, usage and charge, and the effect on the run. It doesn't confirm that the report was
        the same: different reports can lead to the same conservative charge.

        Raises:
            RunNotFoundError: there is no such attempt. After an uncertain or interrupted Start,
                this means that it was never saved, if the same ``RunStore`` is used. It accepts
                only one file.
            StateConflictError: the attempt has already ended in another way.
        """
        return self._write(_Stop(stop))

    def complete_attempt(self, done: CompletedAttempt) -> WorkflowRun:
        """Save a step's artifact and links, and end its attempt as succeeded, all together.

        The run becomes ``succeeded`` after the last step. Otherwise it stays ``running``, or fails
        if too little budget is left for another step. An answer that was paid for is saved in any
        case, also above the budget or with unknown usage.

        If exactly this is already stored, nothing changes, and the run is returned as it is now,
        even if it has moved on. That compares the artifact with its text and hash, its links, the
        attempt with its charge, and the effect on the run.

        Raises:
            RunNotFoundError: there is no such attempt.
            StateConflictError: the attempt has already ended in another way, a parent isn't an
                artifact of this run, or the run already has an artifact of this type. A second
                version would be rework, which isn't available yet.
        """
        return self._write(_Complete(done))

    def mark_run_damaged(
        self, run_id: str, *, expected: Literal[RunStatus.RUNNING, RunStatus.PAUSED]
    ) -> WorkflowRun:
        """End an unfinished run as failed, because its stored data can't be used any more.

        The caller has found the damage, for example an artifact that doesn't match its hash. The
        store doesn't check that. A finished run never changes, so its damage can only be reported.
        So can a record that breaks the rules of its model: that raises ``StoredDataError`` here
        too, because the store doesn't change a run that it can't read.

        If the run is already marked, nothing changes.

        Raises:
            RunNotFoundError: there is no such run.
            StateConflictError: the run isn't in the ``expected`` state, or an attempt is still
                running. Stop it first, so that it is charged.
        """
        return self._write(_MarkDamaged(run_id, expected))

    # ----- Transactions -------------------------------------------------------------------

    @contextmanager
    def _transaction(self, begin: str) -> Iterator[sqlite3.Connection]:
        """Open a checked connection with a transaction, and always end and close both.

        Whatever wasn't committed is rolled back, also after an error or Ctrl+C.
        """
        identity = _file_identity(self._path)
        if self._file is not None and identity != self._file:
            raise DatabaseReplacedError("the database file was replaced or removed")
        conn = open_existing_database(
            self._path, DatabaseKind.LIVE, wait_seconds=self._wait_seconds
        )
        try:
            require_durable_writes(conn)
            conn.execute(begin)
            # Checked again now, because the file wasn't locked since it was opened.
            require_current_database(conn, DatabaseKind.LIVE)
            verify_durable_writes(conn)
            # The same file before opening and now, so the connection belongs to that file.
            if identity is None or _file_identity(self._path) != identity:
                raise DatabaseReplacedError("the database file was replaced while it was opened")
            self._file = identity
            yield conn
        finally:
            try:
                _clean_up("rollback", conn.rollback)
            finally:
                _clean_up("close", conn.close)

    def _write[T](self, change: _Change[T]) -> T:
        """Carry out a change, and find out what happened if its commit is uncertain."""
        before: RunDetail | None = None
        uncertain = False
        for tries_left in range(SAVE_TRIES, -1, -1):
            commit_started = False
            try:
                # IMMEDIATE takes the write lock before anything is read, so no other process can
                # change the state between the checks and the write.
                with self._transaction("BEGIN IMMEDIATE") as conn:
                    detail = change.read(conn)
                    result = change.find_result(detail)
                    if result is not None:
                        return result
                    if uncertain and detail != before:
                        raise StateConflictError("the run changed in the meantime")
                    # From here on it is certain that an earlier try saved nothing.
                    before, uncertain = detail, False
                    if tries_left == 0:
                        raise NotSavedError("saving failed repeatedly; nothing was saved")
                    result = change.apply(conn, detail, _next_time(detail, self._clock()))
                    commit_started = True
                    _commit(conn)
                    return result
            except Exception as error:
                if uncertain:
                    raise SaveUncertainError(
                        "it is unknown whether the change was saved"
                    ) from error
                # From the commit on, any error can come from a change that was saved. Only _commit
                # itself can prove the opposite, and says so with NotSavedError.
                if commit_started and not isinstance(error, NotSavedError):
                    uncertain = True
                    continue
                # OverflowError: Python refuses to send an integer above 64 bits to SQLite.
                if isinstance(error, sqlite3.Error | OverflowError):
                    raise NotSavedError("the change failed; nothing was saved") from error
                raise
        raise AssertionError("unreachable: the last round never commits")


def _file_identity(path: Path) -> _FileIdentity | None:
    """The identity of the file that has this name now, or None if there is none."""
    try:
        # Only stat, never open(): closing the file again would drop this process's SQLite locks.
        found = path.stat()
    except OSError:
        return None
    return found.st_dev, found.st_ino


def _clean_up(step: str, action: Callable[[], None]) -> None:
    """Carry out a cleanup step. If it fails, only log it.

    Such an error can't change the outcome, because an open transaction is never saved. Raising it
    would hide the real result, such as a change that was saved or the original error.
    """
    try:
        action()
    except Exception as error:
        # Only names, never the error's text. A failing log handler must not matter either.
        with suppress(Exception):
            code = getattr(error, "sqlite_errorname", None) or type(error).__name__
            logger.warning("run store cleanup failed: %s (%s)", step, code)


def _commit(conn: sqlite3.Connection) -> None:
    """Commit. ``NotSavedError`` means certainly not saved. After any other error, nobody knows."""
    for _ in range(COMMIT_TRIES):
        try:
            conn.commit()
            return
        except sqlite3.Error as error:
            code = primary_error_code(error)
            # Only an open transaction proves that nothing was saved.
            if conn.in_transaction and code == sqlite3.SQLITE_BUSY:
                continue  # someone is reading, and SQLite allows the same commit to be sent again
            if conn.in_transaction and code == sqlite3.SQLITE_CONSTRAINT:
                raise NotSavedError(
                    "the change breaks a database rule; nothing was saved"
                ) from error
            raise
    raise NotSavedError("the database stayed busy; nothing was saved")


# ----- Reading and writing records --------------------------------------------------------


def _read_run(conn: sqlite3.Connection, run_id: str) -> RunDetail | None:
    """Read and validate a run with all its records."""
    try:
        return WorkflowRepository(conn).get_run_detail(run_id)
    except (ValidationError, RuntimeError):
        pass  # raised below, without the original error, whose details can contain stored text
    raise StoredDataError("a stored record of this run is missing or invalid")


def _read_run_of(conn: sqlite3.Connection, attempt_id: str) -> RunDetail | None:
    """Read the run that has this attempt."""
    row = conn.execute("SELECT run_id FROM stage_executions WHERE id = ?", (attempt_id,)).fetchone()
    return None if row is None else _read_run(conn, row["run_id"])


def _read_links(conn: sqlite3.Connection, child_id: str) -> set[ArtifactLink]:
    """Read and validate all links from an artifact to its parents."""
    rows = conn.execute("SELECT * FROM artifact_links WHERE child_id = ?", (child_id,)).fetchall()
    try:
        return {ArtifactLink.model_validate(dict(row)) for row in rows}
    except ValidationError:
        pass  # raised below, without the original error
    raise StoredDataError("a stored link of this artifact is invalid")


def _require_run(detail: RunDetail | None) -> RunDetail:
    if detail is None:
        raise RunNotFoundError("there is no such run")
    return detail


def _find_attempt(detail: RunDetail | None, attempt_id: str) -> tuple[RunDetail, StageExecution]:
    for attempt in detail.stages if detail else ():
        if detail and attempt.id == attempt_id:
            return detail, attempt
    raise RunNotFoundError("there is no such attempt")


def _earlier_attempts(detail: RunDetail, attempt: StageExecution) -> list[StageExecution]:
    """All other attempts of the run, except those that started later."""
    # At most one attempt runs at a time, so the start times give the order. If two were ever
    # equal, counting the other attempt is the careful choice: leaving one out frees budget.
    return [
        a
        for a in detail.stages
        if a.id != attempt.id
        and not (a.started_at and attempt.started_at and a.started_at > attempt.started_at)
    ]


def _require_run_after(detail: RunDetail, ended_at: datetime, expected: WorkflowRun) -> None:
    """Check the effect that a stored end of an attempt had on its run.

    ``expected`` is the run right after that end. A finished run never changes, so the run can have
    moved on only if the end left it unfinished:

    - A later attempt started. Its own operations have changed the run since, so nothing more can be
      compared, and any state of the run is possible.
    - The run was marked as damaged. That changes only a few known fields, so all others must match.
    """
    run = detail.run
    if any(a.started_at and a.started_at > ended_at for a in detail.stages):
        fits = not expected.status.is_terminal
    elif run.failure_reason is RunFailureReason.DAMAGED_DATA and not expected.status.is_terminal:
        fits = run.updated_at is not None and run == _as_damaged(expected, run.updated_at)
    else:
        fits = run == expected
    if not fits:
        raise StateConflictError("the stored run doesn't match this end of the attempt")


def _next_time(detail: RunDetail | None, now: datetime) -> datetime:
    """The current time, but later than the stored times of the run, its attempts and artifacts.

    A computer's clock can be set back. Without this, a finished attempt could then end before it
    started and would be impossible to save. It also keeps the order of attempts unambiguous.

    So these times give an order. They aren't exact measurements: after the clock was set back, the
    time between two of them can be as short as a microsecond, whatever really passed.
    """
    if now.utcoffset() is None:
        raise ValueError("the clock must return a timezone-aware time")
    if detail is None:
        return now
    run = detail.run
    times = [run.started_at, run.updated_at, run.finished_at]
    times += [time for a in detail.stages for time in (a.started_at, a.finished_at)]
    times += [artifact.created_at for artifact in detail.artifacts]
    latest = max(time for time in times if time is not None)
    return max(now, latest + timedelta(microseconds=1))


def _changed[T: BaseModel](record: T, **changes: object) -> T:
    """A copy with other values. Not ``model_copy``, which would skip the model's rules."""
    return type(record).model_validate({**record.model_dump(), **changes})


def _as_damaged(run: WorkflowRun, at: datetime) -> WorkflowRun:
    return _changed(
        run,
        status=RunStatus.FAILED,
        failure_reason=RunFailureReason.DAMAGED_DATA,
        updated_at=at,
        finished_at=at,
    )


def _with_summary(
    run: WorkflowRun, attempts: Iterable[StageExecution], **changes: object
) -> WorkflowRun:
    """A changed run whose token totals are calculated from ``attempts``, which must be complete.

    The totals are only for display. Cached tokens are also input, so they are included there.
    """
    used = [stored_usage(attempt) for attempt in attempts]
    output = sum(usage.output_tokens for usage in used)
    total = sum(usage.total for usage in used)
    return _changed(run, input_tokens=total - output, output_tokens=output, **changes)


def _row(record: BaseModel) -> dict[str, Any]:
    """A record as its database row. Times always have six decimals."""
    row = record.model_dump(mode="json")
    for name in row:
        value = getattr(record, name)
        if isinstance(value, datetime):
            row[name] = utc_text(value)
    return row


def _insert(conn: sqlite3.Connection, table: str, record: BaseModel) -> None:
    # Table names come from this module and column names from the models, never from input.
    row = _row(record)
    marks = ", ".join("?" for _ in row)
    conn.execute(f"INSERT INTO {table} ({', '.join(row)}) VALUES ({marks})", tuple(row.values()))


def _update[T: WorkflowRun | StageExecution](
    conn: sqlite3.Connection, table: str, old: T, new: T
) -> None:
    """Save the fields that differ, but only if the record still has its old status."""
    before = _row(old)
    changed = {name: value for name, value in _row(new).items() if value != before[name]}
    expected = (old.id, old.status.value)
    if changed:
        assignments = ", ".join(f"{name} = ?" for name in changed)
        found = conn.execute(
            f"UPDATE {table} SET {assignments} WHERE id = ? AND status = ?",
            (*changed.values(), *expected),
        ).rowcount
    else:  # nothing to write, but the expected state is still required
        found = len(
            conn.execute(f"SELECT 1 FROM {table} WHERE id = ? AND status = ?", expected).fetchall()
        )
    if found != 1:
        raise StateConflictError("the record is no longer in the expected state")


# ----- Create -----------------------------------------------------------------------------

# What never changes after Create. The rest of a run's fields move on with its attempts.
_FIXED_RUN_FIELDS = (
    "id",
    "feature_request_id",
    "execution_mode",
    "started_at",
    "workflow_version",
    "max_attempts_per_step",
    "token_budget",
    "min_output_tokens",
)


class _Create:
    """Saves a feature request, its run and the completed intake attempt."""

    def __init__(self, new: NewRun) -> None:
        self._new = new

    def read(self, conn: sqlite3.Connection) -> RunDetail | None:
        return _read_run(conn, self._new.run_id)

    def find_result(self, detail: RunDetail | None) -> WorkflowRun | None:
        if detail is None:
            return None
        # Rebuild what Create would have saved at the stored time, and compare all of it.
        request, run, _, intake = self._records(detail.feature_request.created_at)
        stored_intake = next((a for a in detail.stages if a.id == intake.id), None)
        same_run = all(getattr(detail.run, n) == getattr(run, n) for n in _FIXED_RUN_FIELDS)
        if detail.feature_request != request or stored_intake != intake or not same_run:
            raise StateConflictError("this run ID is used by another run")
        untouched = len(detail.stages) == 1 and detail.run.status is RunStatus.RUNNING
        if untouched and detail.run != run:
            raise StateConflictError("the stored run differs from the one that was created")
        return detail.run

    def apply(
        self, conn: sqlite3.Connection, detail: RunDetail | None, now: datetime
    ) -> WorkflowRun:
        request, run, started, completed = self._records(now)
        _insert(conn, "feature_requests", request)
        _insert(conn, "workflow_runs", run)
        # The database accepts a live attempt only as running, so it is completed separately.
        _insert(conn, "stage_executions", started)
        _update(conn, "stage_executions", started, completed)
        return run

    def _records(
        self, at: datetime
    ) -> tuple[FeatureRequest, WorkflowRun, StageExecution, StageExecution]:
        """The feature request, the run, and the intake attempt before and after it completed."""
        new, live = self._new, ExecutionMode.LIVE
        request = FeatureRequest(
            id=new.feature_request_id,
            title=new.title,
            summary=new.summary,
            requested_by=new.requested_by,
            priority=new.priority,
            execution_mode=live,
            created_at=at,
        )
        run = WorkflowRun(
            id=new.run_id,
            feature_request_id=request.id,
            status=RunStatus.RUNNING,
            execution_mode=live,
            started_at=at,
            updated_at=at,
            workflow_version=new.workflow_version,
            max_attempts_per_step=new.max_attempts_per_step,
            token_budget=new.token_budget,
            min_output_tokens=new.min_output_tokens,
        )
        nothing = TokenCounts(
            input_tokens=0,
            output_tokens=0,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        )
        started = StageExecution(
            id=new.intake_attempt_id,
            run_id=run.id,
            stage=Stage.INTAKE,
            status=StageStatus.RUNNING,
            agent_role=AgentRole.ORCHESTRATOR,
            execution_mode=live,
            started_at=at,
            trigger_kind=AttemptTrigger.FIRST,
            allowance_tokens=0,
            **nothing.model_dump(),
        )
        # Intake runs no agent, so its usage is known to be zero.
        charge = determine_charge(started, UsageReport(usage=nothing, open_reserved_tokens=0))
        completed = _changed(
            started,
            status=StageStatus.SUCCEEDED,
            finished_at=at,
            open_reserved_tokens=charge.open_reserved_tokens,
            charged_tokens=charge.charged_tokens,
            charge_basis=charge.basis,
        )
        return request, run, started, completed


# ----- Start ------------------------------------------------------------------------------


class _Start:
    """Saves a new running attempt, or the run as failed if a limit allows none."""

    def __init__(self, new: NewAttempt) -> None:
        self._new = new
        self._refused: WorkflowRun | None = None  # the failed run that this call tried to save

    def read(self, conn: sqlite3.Connection) -> RunDetail | None:
        return _read_run(conn, self._new.run_id)

    def find_result(self, detail: RunDetail | None) -> StartResult | None:
        found = _require_run(detail)
        # Never return an attempt from here, even after this call's own uncertain commit. An equal
        # record doesn't prove who saved it: another caller can have the same input and time.
        if any(a.id == self._new.attempt_id for a in found.stages):
            raise StateConflictError("this attempt was already started")
        # A failed run without an attempt permits nothing, so it doesn't matter who saved it.
        if self._refused is not None and self._refused == found.run:
            return StartResult(run=self._refused, attempt=None)
        return None

    def apply(
        self, conn: sqlite3.Connection, detail: RunDetail | None, now: datetime
    ) -> StartResult:
        found = _require_run(detail)
        new, run, attempts = self._new, found.run, found.stages
        _check_startable(new, run, attempts)
        reason = refusal_reason(run, attempts, new.stage)
        if reason is not None:
            failed = _changed(
                run,
                status=RunStatus.FAILED,
                failure_reason=reason,
                updated_at=now,
                finished_at=now,
            )
            self._refused = failed
            _update(conn, "workflow_runs", run, failed)
            return StartResult(run=failed, attempt=None)
        first = new.attempt == 1
        attempt = StageExecution(
            id=new.attempt_id,
            run_id=run.id,
            stage=new.stage,
            status=StageStatus.RUNNING,
            agent_role=new.agent_role,
            execution_mode=ExecutionMode.LIVE,
            attempt=new.attempt,
            started_at=now,
            trigger_kind=AttemptTrigger.FIRST if first else AttemptTrigger.RECOVERY,
            workspace_id=new.workspace_id,
            prompt_version=new.prompt_version,
            allowance_tokens=min(new.agent_token_limit, tokens_left(run, attempts)),
            input_tokens=0,
            output_tokens=0,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        )
        started = _changed(run, status=RunStatus.RUNNING, updated_at=now)
        # The run first: the database accepts an attempt only in a running run.
        _update(conn, "workflow_runs", run, started)
        _insert(conn, "stage_executions", attempt)
        return StartResult(run=started, attempt=attempt)


def _check_startable(
    new: NewAttempt, run: WorkflowRun, attempts: tuple[StageExecution, ...]
) -> None:
    """Refuse a Start that makes no sense in this state. The limits are checked separately."""
    if run.status not in (RunStatus.RUNNING, RunStatus.PAUSED):
        raise StateConflictError(f"the run is {run.status}, so no attempt can start")
    if any(a.status is StageStatus.RUNNING for a in attempts):
        raise StateConflictError("another attempt of this run is still running")
    same_step = [a for a in attempts if a.stage is new.stage]
    if any(a.status is StageStatus.SUCCEEDED for a in same_step):
        raise StateConflictError("this step has already succeeded")
    expected = max((a.attempt for a in same_step), default=0) + 1
    if new.attempt != expected:
        raise StateConflictError(f"the next attempt of this step is number {expected}")
    if run.min_output_tokens is not None and new.agent_token_limit < run.min_output_tokens:
        # A wrong setting, not a used-up budget, so the run must not fail because of it.
        raise ValueError("agent_token_limit is below the run's min_output_tokens")


# ----- Usage ------------------------------------------------------------------------------


class _RecordUsage:
    """Raises the usage of a running attempt, and the run's totals with it."""

    def __init__(self, attempt_id: str, usage: TokenCounts) -> None:
        self._attempt_id = attempt_id
        self._usage = usage

    def read(self, conn: sqlite3.Connection) -> RunDetail | None:
        return _read_run_of(conn, self._attempt_id)

    def find_result(self, detail: RunDetail | None) -> StageExecution | None:
        found, attempt = _find_attempt(detail, self._attempt_id)
        if attempt.status is not StageStatus.RUNNING:
            raise StateConflictError("the attempt has ended, so its usage is final")
        same_usage = stored_usage(attempt) == self._usage
        same_totals = _with_summary(found.run, found.stages) == found.run
        return attempt if same_usage and same_totals else None

    def apply(
        self, conn: sqlite3.Connection, detail: RunDetail | None, now: datetime
    ) -> StageExecution:
        found, attempt = _find_attempt(detail, self._attempt_id)
        stored, reported = stored_usage(attempt).model_dump(), self._usage.model_dump()
        # Each category on its own, because a rise in one could hide a drop in another.
        if any(reported[name] < stored[name] for name in stored):
            raise StateConflictError("usage can't be lower than what is already stored")
        updated = _changed(attempt, **reported)
        others = [a for a in found.stages if a.id != attempt.id]
        _update(conn, "stage_executions", attempt, updated)
        run = _with_summary(found.run, (*others, updated), updated_at=now)
        _update(conn, "workflow_runs", found.run, run)
        return updated


# ----- Stop -------------------------------------------------------------------------------


class _Stop:
    """Ends a running attempt without a result, and pauses or fails its run."""

    def __init__(self, stop: StoppedAttempt) -> None:
        self._stop = stop

    def read(self, conn: sqlite3.Connection) -> RunDetail | None:
        return _read_run_of(conn, self._stop.attempt_id)

    def find_result(self, detail: RunDetail | None) -> WorkflowRun | None:
        found, stored = _find_attempt(detail, self._stop.attempt_id)
        if stored.finished_at is None:
            return None
        # Calculate again what Stop would have saved at the stored time, and compare all of it.
        # Charging a charged attempt again with the same report gives the same result.
        attempt, run = self._records(found, stored, stored.finished_at)
        if stored != attempt:
            raise StateConflictError("the attempt has already ended in another way")
        _require_run_after(found, stored.finished_at, run)
        return found.run

    def apply(
        self, conn: sqlite3.Connection, detail: RunDetail | None, now: datetime
    ) -> WorkflowRun:
        found, stored = _find_attempt(detail, self._stop.attempt_id)
        attempt, run = self._records(found, stored, now)
        # The attempt first: the database keeps a run running while one of its attempts is.
        _update(conn, "stage_executions", stored, attempt)
        _update(conn, "workflow_runs", found.run, run)
        return run

    def _records(
        self, detail: RunDetail, stored: StageExecution, at: datetime
    ) -> tuple[StageExecution, WorkflowRun]:
        """The attempt and the run as they are right after this Stop."""
        stop = self._stop
        charge = determine_charge(stored, stop.report)
        attempt = _changed(
            stored,
            status=stop.status,
            finished_at=at,
            error_code=stop.error_code,
            model=stop.model,
            **charge.usage.model_dump(),
            open_reserved_tokens=charge.open_reserved_tokens,
            charged_tokens=charge.charged_tokens,
            charge_basis=charge.basis,
        )
        earlier = _earlier_attempts(detail, stored)
        reason = failure_after_stop(
            detail.run, earlier, attempt, token_limit_reached=stop.token_limit_reached
        )
        run = _with_summary(
            detail.run,
            (*earlier, attempt),
            status=RunStatus.PAUSED if reason is None else RunStatus.FAILED,
            failure_reason=reason,
            updated_at=at,
            finished_at=None if reason is None else at,
        )
        return attempt, run


# ----- Complete ---------------------------------------------------------------------------


class _Complete:
    """Saves an artifact with its links, ends its attempt as succeeded and updates the run."""

    def __init__(self, done: CompletedAttempt) -> None:
        self._done = done
        self._links: set[ArtifactLink] = set()  # the stored ones, read again in each transaction

    def read(self, conn: sqlite3.Connection) -> RunDetail | None:
        # A run's records don't include the links, so they are read here, under the same lock.
        self._links = _read_links(conn, self._done.artifact.artifact_id)
        return _read_run_of(conn, self._done.attempt_id)

    def find_result(self, detail: RunDetail | None) -> WorkflowRun | None:
        found, stored = _find_attempt(detail, self._done.attempt_id)
        if stored.finished_at is None:
            return None
        # As in Stop: calculate again what would have been saved, and compare all of it.
        attempt, run = self._attempt_and_run(found, stored, stored.finished_at)
        artifact, links = self._artifact_and_links(found, stored, stored.finished_at)
        stored_artifacts = [a for a in found.artifacts if a.execution_id == stored.id]
        if stored != attempt or stored_artifacts != [artifact] or self._links != set(links):
            raise StateConflictError("the attempt has already ended in another way")
        _require_run_after(found, stored.finished_at, run)
        return found.run

    def apply(
        self, conn: sqlite3.Connection, detail: RunDetail | None, now: datetime
    ) -> WorkflowRun:
        found, stored = _find_attempt(detail, self._done.attempt_id)
        new = self._done.artifact
        if any(a.artifact_type is new.artifact_type for a in found.artifacts):
            raise StateConflictError(f"the run already has an artifact of type {new.artifact_type}")
        if not set(new.derived_from) <= {a.id for a in found.artifacts}:
            raise StateConflictError("a parent is not an artifact of this run")
        attempt, run = self._attempt_and_run(found, stored, now)
        artifact, links = self._artifact_and_links(found, stored, now)
        # The database fixes this order: links before their child, an artifact only while its
        # attempt is running, and the run's end only when no attempt is.
        for link in links:
            _insert(conn, "artifact_links", link)
        _insert(conn, "artifacts", artifact)
        _update(conn, "stage_executions", stored, attempt)
        _update(conn, "workflow_runs", found.run, run)
        return run

    def _attempt_and_run(
        self, detail: RunDetail, stored: StageExecution, at: datetime
    ) -> tuple[StageExecution, WorkflowRun]:
        """The attempt and the run as they are right after this Complete."""
        done = self._done
        charge = determine_charge(stored, done.report)
        attempt = _changed(
            stored,
            status=StageStatus.SUCCEEDED,
            finished_at=at,
            error_code=None,
            model=done.model,
            **charge.usage.model_dump(),
            open_reserved_tokens=charge.open_reserved_tokens,
            charged_tokens=charge.charged_tokens,
            charge_basis=charge.basis,
        )
        attempts = (*_earlier_attempts(detail, stored), attempt)
        reason = failure_after_success(detail.run, attempts, last_step=done.last_step)
        if reason is not None:
            status = RunStatus.FAILED
        else:
            status = RunStatus.SUCCEEDED if done.last_step else RunStatus.RUNNING
        run = _with_summary(
            detail.run,
            attempts,
            status=status,
            failure_reason=reason,
            updated_at=at,
            finished_at=at if status.is_terminal else None,
        )
        return attempt, run

    def _artifact_and_links(
        self, detail: RunDetail, attempt: StageExecution, at: datetime
    ) -> tuple[Artifact, list[ArtifactLink]]:
        new, request_id = self._done.artifact, detail.feature_request.id
        artifact = Artifact(
            id=new.artifact_id,
            run_id=detail.run.id,
            stage=attempt.stage,
            artifact_type=new.artifact_type,
            title=new.title,
            content=new.content,
            execution_mode=ExecutionMode.LIVE,
            created_at=at,
            feature_request_id=request_id,
            execution_id=attempt.id,
            content_version=1,  # later versions need rework, which isn't available yet
            schema_version=new.schema_version,
            content_sha256=hash_content(new.content),  # of exactly the text that is stored
        )
        links = [
            ArtifactLink(
                child_id=artifact.id,
                parent_id=parent_id,
                feature_request_id=request_id,
                relation=LinkRelation.DERIVED_FROM,
            )
            for parent_id in new.derived_from
        ]
        return artifact, links


# ----- Damage -----------------------------------------------------------------------------


class _MarkDamaged:
    """Ends an unfinished run as failed because of damaged data."""

    def __init__(self, run_id: str, expected: RunStatus) -> None:
        if expected not in (RunStatus.RUNNING, RunStatus.PAUSED):
            raise ValueError("only a running or paused run can be marked as damaged")
        self._run_id = run_id
        self._expected = expected

    def read(self, conn: sqlite3.Connection) -> RunDetail | None:
        return _read_run(conn, self._run_id)

    def find_result(self, detail: RunDetail | None) -> WorkflowRun | None:
        run = _require_run(detail).run
        # Nobody gets a permission from this result, so it doesn't matter who marked the run.
        return run if run.failure_reason is RunFailureReason.DAMAGED_DATA else None

    def apply(
        self, conn: sqlite3.Connection, detail: RunDetail | None, now: datetime
    ) -> WorkflowRun:
        found = _require_run(detail)
        if found.run.status is not self._expected:
            raise StateConflictError(f"the run is {found.run.status}, not {self._expected}")
        if any(a.status is StageStatus.RUNNING for a in found.stages):
            raise StateConflictError("an attempt of this run is still running")
        run = _as_damaged(found.run, now)
        _update(conn, "workflow_runs", found.run, run)
        return run
