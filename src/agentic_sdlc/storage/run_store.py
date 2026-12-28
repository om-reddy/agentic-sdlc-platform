"""The run store: the only code that changes live runs (ADR-0011, section 5, and ADR-0012).

Every change is one operation with its own connection and one transaction. It is saved completely
or not at all. The store knows nothing about agents, models or the order of the workflow's steps.

**How a change can end:**

- It returns: the change is saved.
- ``StateConflictError``, ``StoredDataError`` or ``NotSavedError``: it is certainly not saved.
- ``SaveUncertainError``: nobody knows. The caller must stop, and must not send any request.
- An interruption, such as Ctrl+C: the caller must treat the outcome as unknown too, because it can
  arrive just before or just after the moment of saving.

Only the local transaction is ever tried again, and only after a fresh look at the stored state has
shown that the first try left nothing behind.

**That look needs the same file.** An empty replacement would seem to prove that nothing was saved.
The store therefore compares the file's identity (device and file number), and reports a replaced
file as uncertain. It can't notice a file whose content was overwritten in place, a new file that
got the number of a deleted one (possible on Linux), or a replacement after the last look.

**Never show an error's cause or traceback to a user.** The messages of this module's own errors are
safe, but the errors behind them can contain details of stored records.
"""

import logging
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Protocol, Self

from pydantic import BaseModel, Field, ValidationError, model_validator

from agentic_sdlc.domain.budget import TokenCounts, UsageReport, determine_charge
from agentic_sdlc.domain.models import (
    AgentRole,
    AttemptTrigger,
    DomainModel,
    ExecutionMode,
    FeatureRequest,
    NonEmptyStr,
    PositiveCount,
    Priority,
    RunDetail,
    RunStatus,
    Stage,
    StageExecution,
    StageStatus,
    WorkflowRun,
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


class StateConflictError(RunStoreError):
    """The stored state isn't the one that the operation expects. Nothing was saved."""


class NotSavedError(RunStoreError):
    """The change could not be saved, and it is certain that nothing was."""


class SaveUncertainError(RunStoreError):
    """It could not be found out whether the change was saved. Stop, and send no request."""


class StoredDataError(RunStoreError):
    """A stored record is missing or breaks the rules of its model, so it can't be used."""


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


# ----- The store --------------------------------------------------------------------------


class _Change[T](Protocol):
    """One operation. ``detail`` is the stored run with all its records, or None."""

    run_id: str

    def find_result(self, detail: RunDetail | None) -> T | None:
        """The result if this exact operation is already stored completely, or None if not at all.

        Raises ``StateConflictError`` if only a part of it, or something different, is stored.
        """

    def apply(self, conn: sqlite3.Connection, detail: RunDetail | None, now: datetime) -> T:
        """Check the conditions and write. Never commits."""


def utc_now() -> datetime:
    """The current time in UTC."""
    return datetime.now(UTC)


class RunStore:
    """Creates and changes live runs in one existing live database.

    Besides the errors above, a method raises ``UnsupportedDatabaseError`` if the file is missing
    or isn't a current live database, and ``IntegritySettingError`` if a needed SQLite setting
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

    def get_run(self, run_id: str) -> RunDetail | None:
        """Return a run with all its records as they were at one moment, or None.

        Raises:
            StoredDataError: a record can't be used.
            sqlite3.Error: the database was locked for too long, or can't be read.
        """
        with self._transaction("BEGIN") as (conn, _):
            return _read_run(conn, run_id)

    def create_run(self, new: NewRun) -> WorkflowRun:
        """Save the feature request, the run and its completed intake step.

        Calling it again with the same input changes nothing and returns the run as it is now.

        Raises:
            StateConflictError: the run ID belongs to a run that was created from other input.
            NotSavedError: another ID is already in use, or the database couldn't save.
        """
        return self._write(_Create(new))

    # ----- Transactions -------------------------------------------------------------------

    @contextmanager
    def _transaction(self, begin: str) -> Iterator[tuple[sqlite3.Connection, _FileIdentity]]:
        """Open a checked connection with a transaction, and always end and close both.

        Whatever wasn't committed is rolled back, also after an error or Ctrl+C.
        """
        identity = _file_identity(self._path)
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
                raise UnsupportedDatabaseError("the database file was replaced while it was opened")
            yield conn, identity
        finally:
            try:
                _clean_up("rollback", conn.rollback)
            finally:
                _clean_up("close", conn.close)

    def _write[T](self, change: _Change[T]) -> T:
        """Carry out a change, and find out what happened if its commit is uncertain."""
        before: RunDetail | None = None
        file_before: _FileIdentity | None = None
        uncertain = False
        for tries_left in range(SAVE_TRIES, -1, -1):
            commit_started = False
            try:
                # IMMEDIATE takes the write lock before anything is read, so no other process can
                # change the state between the checks and the write.
                with self._transaction("BEGIN IMMEDIATE") as (conn, file):
                    if uncertain and file != file_before:
                        raise StateConflictError("the database file was replaced")
                    detail = _read_run(conn, change.run_id)
                    result = change.find_result(detail)
                    if result is not None:
                        return result
                    if uncertain and detail != before:
                        raise StateConflictError("the run changed in the meantime")
                    # From here on it is certain that an earlier try saved nothing.
                    before, file_before, uncertain = detail, file, False
                    if tries_left == 0:
                        raise NotSavedError("saving failed repeatedly; nothing was saved")
                    result = change.apply(conn, detail, self._clock())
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


def _update_attempt(conn: sqlite3.Connection, old: StageExecution, new: StageExecution) -> None:
    """Save the fields that differ, but only if the attempt still has its old status."""
    before = _row(old)
    changed = {name: value for name, value in _row(new).items() if value != before[name]}
    expected = (old.id, old.status.value)
    if changed:
        assignments = ", ".join(f"{name} = ?" for name in changed)
        found = conn.execute(
            f"UPDATE stage_executions SET {assignments} WHERE id = ? AND status = ?",
            (*changed.values(), *expected),
        ).rowcount
    else:  # nothing to write, but the expected state is still required
        found = len(
            conn.execute(
                "SELECT 1 FROM stage_executions WHERE id = ? AND status = ?", expected
            ).fetchall()
        )
    if found != 1:
        raise StateConflictError("the attempt is no longer in the expected state")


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
        self.run_id = new.run_id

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
        _update_attempt(conn, started, completed)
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
        # model_validate, not model_copy: a copy would skip the model's rules.
        completed = StageExecution.model_validate(
            {
                **started.model_dump(),
                "status": StageStatus.SUCCEEDED,
                "finished_at": at,
                "open_reserved_tokens": charge.open_reserved_tokens,
                "charged_tokens": charge.charged_tokens,
                "charge_basis": charge.basis,
            }
        )
        return request, run, started, completed
