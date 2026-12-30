"""Tests for the run store when saving fails, is interrupted or has an unknown outcome.

``Commits`` replaces the commit of the store's connections with planned behavior. Everything else
is real: the file, the transactions, the locks and the second connection that finds out what
happened.
"""

import os
import sqlite3
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from agentic_sdlc.domain.models import RunDetail, RunStatus, StageExecution, WorkflowRun
from agentic_sdlc.storage import run_store
from agentic_sdlc.storage.database import connect, primary_error_code, utc_text
from agentic_sdlc.storage.run_store import (
    DatabaseReplacedError,
    NotSavedError,
    RunNotFoundError,
    RunStore,
    SaveUncertainError,
    StartResult,
    StateConflictError,
)
from agentic_sdlc.storage.schema import (
    DatabaseKind,
    UnsupportedDatabaseError,
    open_database,
    open_existing_database,
)
from factories import (
    DESIGN,
    T0,
    make_complete,
    make_counts,
    make_live_artifact,
    make_live_attempt,
    make_new_attempt,
    make_new_run,
    make_stop,
)
from test_run_store import content, run_sql

RealCommit = Callable[[], None]
Behavior = Callable[[RealCommit], None]


@pytest.fixture
def path(tmp_path: Path) -> Path:
    file = tmp_path / "live.sqlite3"
    open_database(file, DatabaseKind.LIVE).close()
    return file


@pytest.fixture
def store(path: Path) -> RunStore:
    return RunStore(path, clock=lambda: T0, wait_seconds=0.02)


def store_opens_with() -> Callable[..., sqlite3.Connection]:
    """The function that the store opens its connections with now, which may be a replaced one."""
    function: Callable[..., sqlite3.Connection] = vars(run_store)["open_existing_database"]
    return function


def failure(code: int) -> sqlite3.OperationalError:
    error = sqlite3.OperationalError("planted")
    error.sqlite_errorcode = code
    return error


class Commits:
    """What the store's next commits do. After the plan is used up, they work normally."""

    def __init__(self) -> None:
        self.plan: list[Behavior] = []
        self.count = 0
        self.open_connections: set[int] = set()
        self.fail_at_write: int | None = None
        self.writes = 0


def before_second_look(
    patch: pytest.MonkeyPatch, commits: Commits, action: Callable[[], object]
) -> None:
    """Do something once, after the next commit and before the store opens a new connection."""
    opened, count, waiting = store_opens_with(), commits.count, [action]

    def open_after_action(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        if commits.count == count + 1 and waiting:
            waiting.pop()()  # removed first, because the action can open connections itself
        return opened(*args, **kwargs)

    patch.setattr(run_store, "open_existing_database", open_after_action)


@pytest.fixture
def commits(monkeypatch: pytest.MonkeyPatch, path: Path) -> Commits:
    control = Commits()

    class Controlled(sqlite3.Connection):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            control.open_connections.add(id(self))

        def close(self) -> None:
            super().close()
            control.open_connections.discard(id(self))

        def execute(self, statement: str, *args: Any) -> sqlite3.Cursor:
            result = super().execute(statement, *args)
            if statement.startswith(("INSERT", "UPDATE")):
                control.writes += 1
                if control.writes == control.fail_at_write:
                    raise failure(sqlite3.SQLITE_IOERR)
            return result

        def commit(self) -> None:
            control.count += 1
            if control.plan:
                control.plan.pop(0)(super().commit)
            else:
                super().commit()

    real_open = open_existing_database

    def open_controlled(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        with monkeypatch.context() as patch:
            real = sqlite3.connect
            patch.setattr(sqlite3, "connect", lambda *a, **k: real(*a, **k, factory=Controlled))
            return real_open(*args, **kwargs)

    monkeypatch.setattr(run_store, "open_existing_database", open_controlled)
    return control


def saved_but_reported_as_failed(commit: RealCommit) -> None:
    commit()
    raise failure(sqlite3.SQLITE_IOERR_FSYNC)


def not_saved(commit: RealCommit) -> None:
    raise failure(sqlite3.SQLITE_IOERR_FSYNC)


def busy(commit: RealCommit) -> None:
    raise failure(sqlite3.SQLITE_BUSY)


class TestAllOrNothing:
    @pytest.mark.parametrize("write", [1, 2, 3, 4])
    def test_a_failure_after_any_statement_leaves_nothing(
        self, path: Path, store: RunStore, commits: Commits, write: int
    ) -> None:
        before = content(path)
        commits.fail_at_write = write
        with pytest.raises(NotSavedError):
            store.create_run(make_new_run())
        assert content(path) == before
        assert (commits.count, commits.open_connections) == (0, set())

    def test_create_has_four_statements_and_one_commit(
        self, store: RunStore, commits: Commits
    ) -> None:
        store.create_run(make_new_run())  # so the test above covers each of them
        assert (commits.writes, commits.count, commits.open_connections) == (4, 1, set())

    def test_reading_never_commits(self, store: RunStore, commits: Commits) -> None:
        store.get_run("x")
        assert (commits.count, commits.open_connections) == (0, set())


class TestUncertainCommit:
    def test_saved_although_the_commit_reported_an_error(
        self, path: Path, store: RunStore, commits: Commits
    ) -> None:
        commits.plan = [saved_but_reported_as_failed]
        run = store.create_run(make_new_run())
        assert run.id == "run_live"
        assert (commits.count, commits.writes) == (1, 4)  # recognized, and not written again
        assert len(content(path)["workflow_runs"]) == 1

    def test_not_saved_is_tried_again(self, path: Path, store: RunStore, commits: Commits) -> None:
        commits.plan = [not_saved, not_saved]
        store.create_run(make_new_run())
        assert commits.count == 3
        assert len(content(path)["workflow_runs"]) == 1

    def test_repeated_failures_end_as_certainly_not_saved(
        self, path: Path, store: RunStore, commits: Commits
    ) -> None:
        commits.plan = [not_saved] * 9
        with pytest.raises(NotSavedError, match="repeatedly"):
            store.create_run(make_new_run())
        assert commits.count == run_store.SAVE_TRIES
        assert content(path)["workflow_runs"] == []
        assert commits.open_connections == set()

    def test_saved_by_the_last_try(self, store: RunStore, commits: Commits) -> None:
        commits.plan = [not_saved, not_saved, saved_but_reported_as_failed]
        assert store.create_run(make_new_run()).id == "run_live"

    @pytest.mark.parametrize("saved", [True, False])
    def test_a_state_that_cannot_be_read_stays_uncertain(
        self, path: Path, store: RunStore, commits: Commits, saved: bool
    ) -> None:
        blocker = connect(path)
        opened = store_opens_with()

        def lock_before_second_look(*args: Any, **kwargs: Any) -> sqlite3.Connection:
            if commits.count == 1:
                blocker.execute("BEGIN EXCLUSIVE")
            return opened(*args, **kwargs)

        commits.plan = [saved_but_reported_as_failed if saved else not_saved]
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(run_store, "open_existing_database", lock_before_second_look)
            with pytest.raises(SaveUncertainError):
                store.create_run(make_new_run())
        blocker.close()
        assert (store.get_run("run_live") is not None) is saved
        assert commits.count == 1  # nothing was sent again

    def test_a_deleted_file_stays_uncertain_and_is_not_recreated(
        self, path: Path, store: RunStore, commits: Commits
    ) -> None:
        def fail_and_delete(commit: RealCommit) -> None:
            path.unlink()
            raise failure(sqlite3.SQLITE_IOERR)

        commits.plan = [fail_and_delete]
        with pytest.raises(SaveUncertainError):
            store.create_run(make_new_run())
        assert not path.exists()

    def test_something_else_under_the_same_id_stays_uncertain(
        self, path: Path, store: RunStore, commits: Commits
    ) -> None:
        def save_and_change(commit: RealCommit) -> None:
            commit()
            run_sql(path, "UPDATE workflow_runs SET input_tokens = 7")
            raise failure(sqlite3.SQLITE_IOERR)

        commits.plan = [save_and_change]
        with pytest.raises(SaveUncertainError) as caught:
            store.create_run(make_new_run())
        assert isinstance(caught.value.__cause__, StateConflictError)

    def test_a_certain_failure_after_the_uncertainty_was_resolved_is_certain(
        self, path: Path, store: RunStore, commits: Commits
    ) -> None:
        # The second look proves that nothing was saved. Then the second try fails normally.
        commits.plan = [not_saved]
        commits.fail_at_write = 5
        with pytest.raises(NotSavedError):
            store.create_run(make_new_run())
        assert content(path)["workflow_runs"] == []


class Touch:
    """A minimal change of an existing run, to test the rules that Create can't reach."""

    def __init__(self) -> None:
        self.applied = 0

    def read(self, conn: sqlite3.Connection) -> RunDetail | None:
        return run_store._read_run(conn, "run_live")

    def find_result(self, detail: RunDetail | None) -> WorkflowRun | None:
        return None  # never recognizes itself

    def apply(
        self, conn: sqlite3.Connection, detail: RunDetail | None, now: datetime
    ) -> WorkflowRun:
        assert detail is not None
        self.applied += 1
        later = utc_text(now + timedelta(minutes=1))
        conn.execute("UPDATE workflow_runs SET updated_at = ?", (later,))
        return detail.run


class TestRetryNeedsTheOriginalState:
    def test_an_unchanged_run_is_tried_again(self, store: RunStore, commits: Commits) -> None:
        store.create_run(make_new_run())
        commits.plan = [not_saved]
        change = Touch()
        store._write(change)
        assert change.applied == 2

    def test_a_run_that_someone_else_changed_is_not(
        self, path: Path, store: RunStore, commits: Commits
    ) -> None:
        store.create_run(make_new_run())
        opened = store_opens_with()
        started = commits.count

        def change_before_second_look(*args: Any, **kwargs: Any) -> sqlite3.Connection:
            if commits.count == started + 1:
                run_sql(path, "UPDATE workflow_runs SET output_tokens = 9")
            return opened(*args, **kwargs)

        commits.plan = [not_saved]
        change = Touch()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(run_store, "open_existing_database", change_before_second_look)
            with pytest.raises(SaveUncertainError):
                store._write(change)
        assert change.applied == 1
        detail = store.get_run("run_live")
        assert detail is not None
        assert (detail.run.output_tokens, detail.run.updated_at) == (9, T0)


class TestBusy:
    def test_a_commit_is_sent_again_while_someone_reads(
        self, path: Path, store: RunStore, commits: Commits
    ) -> None:
        reader = connect(path, read_only=True)
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM workflow_runs").fetchall()  # holds a read lock from here

        def stop_reading(commit: RealCommit) -> None:
            reader.rollback()
            commit()

        commits.plan = [lambda commit: commit(), stop_reading]  # the first one is really refused
        store.create_run(make_new_run())
        assert (commits.count, commits.writes) == (2, 4)  # the same transaction, sent twice
        reader.close()

    def test_a_reader_that_does_not_stop_means_not_saved(
        self, path: Path, store: RunStore, commits: Commits
    ) -> None:
        reader = connect(path, read_only=True)
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM workflow_runs").fetchall()
        with pytest.raises(NotSavedError, match="busy"):
            store.create_run(make_new_run())
        assert (commits.count, commits.writes) == (run_store.COMMIT_TRIES, 4)
        assert commits.open_connections == set()
        reader.close()
        assert store.get_run("run_live") is None

    def test_busy_without_an_open_transaction_is_uncertain(
        self, store: RunStore, commits: Commits
    ) -> None:
        def saved_but_busy(commit: RealCommit) -> None:
            commit()
            busy(commit)

        commits.plan = [saved_but_busy]
        assert store.create_run(make_new_run()).id == "run_live"
        assert commits.count == 1

    def test_another_writer_means_not_saved(
        self, path: Path, store: RunStore, commits: Commits
    ) -> None:
        writer = connect(path)
        writer.execute("BEGIN IMMEDIATE")
        with pytest.raises(NotSavedError):
            store.create_run(make_new_run())
        assert (commits.writes, commits.count) == (0, 0)
        writer.close()
        store.create_run(make_new_run())

    def test_the_write_lock_is_held_before_the_state_is_read(
        self, path: Path, store: RunStore
    ) -> None:
        # Otherwise two processes could base their changes on the same old state.
        store.create_run(make_new_run())
        other = connect(path, wait_seconds=0)
        attempts: list[int | None] = []

        class LookWhileDeciding(Touch):
            def find_result(self, detail: RunDetail | None) -> WorkflowRun | None:
                with pytest.raises(sqlite3.OperationalError) as caught:
                    other.execute("BEGIN IMMEDIATE")
                attempts.append(primary_error_code(caught.value))
                return None

        store._write(LookWhileDeciding())
        assert attempts == [sqlite3.SQLITE_BUSY]
        other.close()

    def test_locked_is_not_sent_again_blindly(self, store: RunStore, commits: Commits) -> None:
        # The outcome is looked up first. Only then is the whole transaction carried out again.
        def locked(commit: RealCommit) -> None:
            raise failure(sqlite3.SQLITE_LOCKED)

        commits.plan = [locked]
        store.create_run(make_new_run())
        assert (commits.count, commits.writes) == (2, 8)


def test_a_rule_that_is_broken_at_commit_means_not_saved(
    path: Path, store: RunStore, commits: Commits
) -> None:
    # A link to an existing parent whose child never arrives is refused only at commit.
    store.create_run(make_new_run())
    for table, record in (
        ("stage_executions", make_live_attempt()),
        ("artifacts", make_live_artifact()),
    ):
        row = record.model_dump(mode="json")
        marks = ", ".join("?" for _ in row)
        run_sql(path, f"INSERT INTO {table} ({', '.join(row)}) VALUES ({marks})", *row.values())

    class LinkWithoutChild(Touch):
        def apply(
            self, conn: sqlite3.Connection, detail: RunDetail | None, now: datetime
        ) -> WorkflowRun:
            conn.execute(
                "INSERT INTO artifact_links VALUES ('missing', 'art_1', 'fr_test', 'derived_from')"
            )
            return super().apply(conn, detail, now)

    before, count = content(path), commits.count
    with pytest.raises(NotSavedError, match="breaks a database rule"):
        store._write(LinkWithoutChild())
    assert commits.count == count + 1  # it did reach the commit, and wasn't tried again
    assert content(path) == before


class TestInterruption:
    """Ctrl+C is passed on unchanged. The caller must treat the outcome as unknown."""

    def test_before_the_commit(self, path: Path, store: RunStore, commits: Commits) -> None:
        def interrupt(commit: RealCommit) -> None:
            raise KeyboardInterrupt

        commits.plan = [interrupt]
        with pytest.raises(KeyboardInterrupt):
            store.create_run(make_new_run())
        assert content(path)["workflow_runs"] == []
        assert (commits.count, commits.open_connections) == (1, set())

    def test_after_the_commit(self, path: Path, store: RunStore, commits: Commits) -> None:
        def commit_then_interrupt(commit: RealCommit) -> None:
            commit()
            raise KeyboardInterrupt

        commits.plan = [commit_then_interrupt]
        with pytest.raises(KeyboardInterrupt):
            store.create_run(make_new_run())
        assert commits.open_connections == set()
        before = content(path)
        assert store.create_run(make_new_run()).id == "run_live"  # the same call finds it
        assert content(path) == before

    def test_while_the_outcome_is_looked_up(self, store: RunStore, commits: Commits) -> None:
        commits.plan = [saved_but_reported_as_failed]
        opened = store_opens_with()

        def interrupt_second(*args: Any, **kwargs: Any) -> sqlite3.Connection:
            if commits.count == 1:
                raise KeyboardInterrupt
            return opened(*args, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(run_store, "open_existing_database", interrupt_second)
            with pytest.raises(KeyboardInterrupt):
                store.create_run(make_new_run())
        assert commits.open_connections == set()


def test_durability_settings_are_on_when_a_change_is_saved(
    store: RunStore, commits: Commits, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[Any, ...]] = []
    real_commit = run_store._commit

    def look_then_commit(conn: sqlite3.Connection) -> None:
        names = ("synchronous", "fullfsync", "journal_mode", "foreign_keys")
        seen.append(tuple(conn.execute(f"PRAGMA {name}").fetchone()[0] for name in names))
        real_commit(conn)

    monkeypatch.setattr(run_store, "_commit", look_then_commit)
    store.create_run(make_new_run())
    assert seen == [(3, 1, "delete", 1)]


class TestErrorAfterACommit:
    """Once a commit was started, only SQLite's open transaction proves that nothing was saved."""

    @pytest.mark.parametrize(
        "error",
        [
            sqlite3.OperationalError("planted"),
            sqlite3.ProgrammingError("planted"),
            failure(sqlite3.SQLITE_CONSTRAINT),
            OverflowError("planted"),
            StateConflictError("planted"),
            RuntimeError("planted"),
            MemoryError("planted"),
        ],
        ids=lambda error: type(error).__name__,
    )
    @pytest.mark.parametrize("where", ["in the commit", "after the commit"])
    def test_a_saved_change_is_found_whatever_the_error(
        self,
        path: Path,
        store: RunStore,
        commits: Commits,
        monkeypatch: pytest.MonkeyPatch,
        error: Exception,
        where: str,
    ) -> None:
        def commit_then_fail(commit: RealCommit) -> None:
            commit()
            raise error

        real_commit = run_store._commit

        def fail_once_after(conn: sqlite3.Connection) -> None:
            real_commit(conn)
            if commits.count == 1:
                raise error

        if where == "in the commit":
            commits.plan = [commit_then_fail]
        else:
            monkeypatch.setattr(run_store, "_commit", fail_once_after)
        assert store.create_run(make_new_run()).id == "run_live"
        assert (commits.count, commits.writes) == (1, 4)
        assert len(content(path)["workflow_runs"]) == 1

    def test_an_unexpected_error_before_saving_is_tried_again(
        self, path: Path, store: RunStore, commits: Commits
    ) -> None:
        def fail(commit: RealCommit) -> None:
            raise RuntimeError("planted")

        commits.plan = [fail]
        store.create_run(make_new_run())
        assert commits.count == 2
        assert len(content(path)["workflow_runs"]) == 1

    def test_an_unexpected_error_before_the_commit_is_passed_on(
        self, path: Path, commits: Commits
    ) -> None:
        def broken_clock() -> datetime:
            raise RuntimeError("planted")

        with pytest.raises(RuntimeError, match="planted"):
            RunStore(path, clock=broken_clock).create_run(make_new_run())
        assert (commits.count, commits.open_connections) == (0, set())
        assert content(path)["workflow_runs"] == []


def start(store: RunStore) -> object:
    return store.start_attempt(make_new_attempt(2))


def start_without_budget(store: RunStore) -> object:
    return store.start_attempt(make_new_attempt(2))


def record(store: RunStore) -> None:
    store.record_usage("att_1", make_counts(50, 20))


def stop(store: RunStore) -> object:
    return store.stop_attempt(make_stop(usage=make_counts(50, 20), open_reserved=0))


def complete(store: RunStore) -> object:
    return store.complete_attempt(
        make_complete(2, artifact={**DESIGN, "derived_from": ("art_1",)}, last_step=True)
    )


def mark(store: RunStore) -> object:
    return store.mark_run_damaged("run_live", expected=RunStatus.RUNNING)


def prepare(path: Path, operation: Callable[[RunStore], object]) -> None:
    """Bring a new database into the state that the operation needs."""
    store = RunStore(path, clock=lambda: T0)
    store.create_run(make_new_run())
    if operation is start:
        return prepare_paused(store)
    if operation is mark:
        return None
    store.start_attempt(make_new_attempt())
    if operation is complete:
        store.complete_attempt(make_complete(last_step=False))
        store.start_attempt(make_new_attempt(2, stage="design", attempt=1))
    if operation is start_without_budget:
        # The database doesn't know the budget rule, so a run can be paused with too little left.
        run_sql(
            path,
            "UPDATE stage_executions SET status = 'failed', error_code = 'x', finished_at = ?, "
            "charged_tokens = 199999, charge_basis = 'conservative' WHERE id = 'att_1'",
            utc_text(T0 + timedelta(seconds=1)),
        )
    return None


def prepare_paused(store: RunStore) -> None:
    store.start_attempt(make_new_attempt())
    store.stop_attempt(make_stop(usage=make_counts(10, 5), open_reserved=0))


OPERATIONS = pytest.mark.parametrize(
    ("operation", "statements"),
    [(start, 2), (start_without_budget, 1), (record, 2), (stop, 2), (complete, 4), (mark, 1)],
    ids=lambda value: getattr(value, "__name__", ""),
)
FOUND_LATER = pytest.mark.parametrize(
    ("operation", "statements"),
    # Not Start: see TestAuthorization.
    [(start_without_budget, 1), (record, 2), (stop, 2), (complete, 4), (mark, 1)],
    ids=lambda value: getattr(value, "__name__", ""),
)


class TestStartUsageAndStop:
    """The same guarantees as for Create, for every other operation."""

    @OPERATIONS
    def test_a_failure_after_any_statement_leaves_nothing(
        self,
        path: Path,
        store: RunStore,
        commits: Commits,
        operation: Callable[[RunStore], object],
        statements: int,
    ) -> None:
        prepare(path, operation)
        before = content(path)
        for write in range(1, statements + 1):
            commits.writes, commits.count, commits.fail_at_write = 0, 0, write
            with pytest.raises(NotSavedError):
                operation(store)
            assert content(path) == before
            assert (commits.count, commits.open_connections) == (0, set())
        commits.writes, commits.fail_at_write = 0, None
        operation(store)
        assert commits.writes == statements  # so every statement was covered

    @FOUND_LATER
    def test_a_saved_change_is_recognized(
        self,
        path: Path,
        store: RunStore,
        commits: Commits,
        operation: Callable[[RunStore], object],
        statements: int,
    ) -> None:
        prepare(path, operation)
        commits.writes, commits.count = 0, 0
        states: list[object] = []

        def save_and_fail(commit: RealCommit) -> None:
            commit()
            states.append(content(path))
            raise failure(sqlite3.SQLITE_IOERR)

        commits.plan = [save_and_fail]
        operation(store)
        assert (commits.count, commits.writes) == (1, statements)
        assert states == [content(path)]

    @OPERATIONS
    def test_an_unsaved_change_is_tried_again(
        self,
        path: Path,
        store: RunStore,
        commits: Commits,
        operation: Callable[[RunStore], object],
        statements: int,
    ) -> None:
        prepare(path, operation)
        commits.writes, commits.count = 0, 0
        commits.plan = [not_saved]
        operation(store)
        assert (commits.count, commits.writes) == (2, 2 * statements)

    @OPERATIONS
    def test_a_missing_run_after_an_uncertain_commit_is_uncertain(
        self,
        path: Path,
        store: RunStore,
        commits: Commits,
        operation: Callable[[RunStore], object],
        statements: int,
    ) -> None:
        # Not "no such run": the file was replaced, so nobody knows what happened to the change.
        prepare(path, operation)
        other = path.with_name("other.sqlite3")
        open_database(other, DatabaseKind.LIVE).close()

        def replace(commit: RealCommit) -> None:
            os.replace(other, path)
            raise failure(sqlite3.SQLITE_IOERR)

        commits.plan = [replace]
        with pytest.raises(SaveUncertainError):
            operation(store)

    def test_an_interrupted_start_can_be_stopped_with_a_charge_of_zero(
        self, path: Path, store: RunStore, commits: Commits
    ) -> None:
        # The case of ADR-0012, section 2: the same process, which certainly sent no request.
        def commit_then_interrupt(commit: RealCommit) -> None:
            commit()
            raise KeyboardInterrupt

        prepare(path, start)
        commits.plan = [commit_then_interrupt]
        with pytest.raises(KeyboardInterrupt):
            start(store)
        with pytest.raises(StateConflictError):  # a repeated Start is no permission
            start(store)
        nothing_sent = make_stop(2, usage=make_counts(), open_reserved=0, error_code="interrupted")
        assert store.stop_attempt(nothing_sent).status is RunStatus.PAUSED
        detail = store.get_run("run_live")
        assert detail is not None
        assert detail.stages[-1].charged_tokens == 0

    def test_a_start_that_was_never_saved_has_nothing_to_stop(
        self, path: Path, store: RunStore, commits: Commits
    ) -> None:
        def interrupt(commit: RealCommit) -> None:
            raise KeyboardInterrupt

        prepare(path, start)
        before = content(path)
        commits.plan = [interrupt]
        with pytest.raises(KeyboardInterrupt):
            start(store)
        with pytest.raises(RunNotFoundError):
            store.stop_attempt(make_stop(2, usage=make_counts(), open_reserved=0))
        assert content(path) == before


class TestAuthorization:
    """At most one caller may ever get the permission to work on an attempt."""

    @pytest.mark.parametrize("set_back", [timedelta(0), timedelta(days=1)])
    def test_two_callers_with_the_same_input(
        self,
        path: Path,
        commits: Commits,
        monkeypatch: pytest.MonkeyPatch,
        set_back: timedelta,
    ) -> None:
        # A's commit fails and saves nothing. Before A looks again, B saves exactly the same
        # records at the same time. Their content can't show whose they are.
        RunStore(path, clock=lambda: T0).create_run(make_new_run())
        a, b = (RunStore(path, clock=lambda: T0 - set_back) for _ in range(2))
        results: list[StartResult] = []
        before_second_look(
            monkeypatch, commits, lambda: results.append(b.start_attempt(make_new_attempt()))
        )
        commits.plan = [not_saved]
        with pytest.raises(SaveUncertainError):
            a.start_attempt(make_new_attempt())
        assert [result.attempt is not None for result in results] == [True]

    def test_an_attempt_that_is_only_found_later_is_not_returned(
        self, path: Path, store: RunStore, commits: Commits
    ) -> None:
        prepare(path, start)
        commits.writes, commits.count = 0, 0
        commits.plan = [saved_but_reported_as_failed]
        with pytest.raises(SaveUncertainError):
            start(store)
        assert (commits.count, commits.writes) == (1, 2)
        # It is stored and holds its allowance until it is stopped.
        detail = store.get_run("run_live")
        assert detail is not None
        assert detail.stages[-1].allowance_tokens == 100_000
        store.stop_attempt(make_stop(2))

    def test_another_failure_of_the_run_is_not_this_refusal(
        self,
        path: Path,
        store: RunStore,
        commits: Commits,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        prepare(path, start_without_budget)
        time = utc_text(T0 + timedelta(minutes=1))
        before_second_look(
            monkeypatch,
            commits,
            lambda: run_sql(
                path,
                "UPDATE workflow_runs SET status = 'failed', failure_reason = 'damaged_data', "
                "finished_at = ?, updated_at = ?",
                time,
                time,
            ),
        )
        commits.plan = [not_saved]
        with pytest.raises(SaveUncertainError):
            start_without_budget(store)

    def test_an_attempt_after_a_proven_failure_is_returned(
        self, path: Path, store: RunStore, commits: Commits
    ) -> None:
        # The second look finds the old state, and the second commit is confirmed: no doubt left.
        prepare(path, start)
        commits.plan = [not_saved]
        assert store.start_attempt(make_new_attempt(2)).attempt is not None


class TestUncertainComplete:
    @pytest.mark.parametrize(
        "change",
        [
            {"artifact": {"content": "other"}},
            {"artifact": {"title": "other"}},
            {"artifact": {"artifact_id": "other"}},
            {"model": "other"},
            {"open_reserved": 1},
            {"last_step": False},
        ],
        ids=str,
    )
    def test_another_result_is_not_mistaken_for_it(
        self,
        path: Path,
        store: RunStore,
        commits: Commits,
        monkeypatch: pytest.MonkeyPatch,
        change: dict[str, Any],
    ) -> None:
        store.create_run(make_new_run())
        store.start_attempt(make_new_attempt())
        other = make_complete(**change)
        before_second_look(monkeypatch, commits, lambda: store.complete_attempt(other))
        commits.plan = [not_saved]
        with pytest.raises(SaveUncertainError):
            store.complete_attempt(make_complete())

    def test_an_interrupted_complete_can_be_repeated(
        self, path: Path, store: RunStore, commits: Commits
    ) -> None:
        def commit_then_interrupt(commit: RealCommit) -> None:
            commit()
            raise KeyboardInterrupt

        prepare(path, complete)
        commits.plan = [commit_then_interrupt]
        with pytest.raises(KeyboardInterrupt):
            complete(store)
        before = content(path)
        with pytest.raises(StateConflictError):  # a Stop can't undo the finished work
            store.stop_attempt(make_stop(2))
        complete(store)
        assert content(path) == before


class TestUncertainStop:
    """After an uncertain commit, the complete effects of a Stop must be stored."""

    STOP = make_stop(usage=make_counts(50, 20), open_reserved=0, model="m")

    def stop_after(
        self, store: RunStore, commits: Commits, meanwhile: Callable[[], object], *, saved: bool
    ) -> WorkflowRun:
        """Stop with an uncertain commit, while someone else does something."""

        def commit_and_fail(commit: RealCommit) -> None:
            if saved:
                commit()
            raise failure(sqlite3.SQLITE_IOERR)

        commits.plan = [commit_and_fail]
        with pytest.MonkeyPatch.context() as patch:
            before_second_look(patch, commits, meanwhile)
            return store.stop_attempt(self.STOP)

    @pytest.mark.parametrize(
        "change",
        [
            {"status": "interrupted"},
            {"error_code": "other"},
            {"model": "other"},
            {"usage": make_counts(20, 50)},
            {"open_reserved": 1},
            {"token_limit_reached": True},  # an equal attempt, but the run failed
        ],
        ids=str,
    )
    def test_another_end_is_not_mistaken_for_it(
        self, path: Path, store: RunStore, commits: Commits, change: dict[str, Any]
    ) -> None:
        store.create_run(make_new_run(token_budget=100_000))
        store.start_attempt(make_new_attempt())
        same: dict[str, Any] = {"usage": make_counts(50, 20), "open_reserved": 0, "model": "m"}
        other = make_stop(**{**same, **change})
        with pytest.raises(SaveUncertainError):
            self.stop_after(store, commits, lambda: store.stop_attempt(other), saved=False)

    def test_it_is_recognized_after_the_run_has_moved_on(
        self, path: Path, store: RunStore, commits: Commits
    ) -> None:
        store.create_run(make_new_run())
        store.start_attempt(make_new_attempt())

        def next_attempt() -> None:
            store.start_attempt(make_new_attempt(2))
            store.record_usage("att_2", make_counts(7))

        run = self.stop_after(store, commits, next_attempt, saved=True)
        detail = store.get_run("run_live")
        assert detail is not None
        assert run == detail.run
        assert run.status is RunStatus.RUNNING


class TestReplacedFile:
    @pytest.mark.parametrize("copy_has_the_run", [False, True])
    def test_after_an_uncertain_commit_it_proves_nothing(
        self, path: Path, store: RunStore, commits: Commits, copy_has_the_run: bool
    ) -> None:
        # Both files exist at the same time, so they can't have the same file number.
        other = path.with_name("other.sqlite3")
        open_database(other, DatabaseKind.LIVE).close()
        if copy_has_the_run:
            RunStore(other, clock=lambda: T0).create_run(make_new_run())
        count, before = commits.count, content(other)

        def replace(commit: RealCommit) -> None:
            commit()
            os.replace(other, path)
            raise failure(sqlite3.SQLITE_IOERR)

        commits.plan = [replace]
        with pytest.raises(SaveUncertainError) as caught:
            store.create_run(make_new_run())
        assert "replaced" in str(caught.value.__cause__)
        assert commits.count == count + 1  # nothing was written into the replacement
        assert content(path) == before

    @pytest.mark.parametrize("then", ["replaced", "deleted"])
    def test_while_it_is_opened(
        self, path: Path, store: RunStore, monkeypatch: pytest.MonkeyPatch, then: str
    ) -> None:
        # Otherwise the change would go into a file that no longer has a name.
        other = path.with_name("other.sqlite3")
        open_database(other, DatabaseKind.LIVE).close()

        def open_then_swap(*args: Any, **kwargs: Any) -> sqlite3.Connection:
            conn = open_existing_database(*args, **kwargs)
            if then == "replaced":
                os.replace(other, path)
            else:
                path.unlink()
            return conn

        monkeypatch.setattr(run_store, "open_existing_database", open_then_swap)
        with pytest.raises(UnsupportedDatabaseError, match="replaced"):
            store.create_run(make_new_run())
        if then == "replaced":
            assert content(path)["workflow_runs"] == []

    @pytest.mark.parametrize("operation", [start, record, stop, complete, mark])
    @pytest.mark.parametrize("then", ["replaced", "deleted"])
    def test_a_store_never_changes_to_another_file(
        self, path: Path, store: RunStore, operation: Callable[[RunStore], object], then: str
    ) -> None:
        # Otherwise "no such attempt" in an older copy would read as "never saved".
        store.get_run("run_live")
        other = path.with_name("other.sqlite3")
        open_database(other, DatabaseKind.LIVE).close()
        RunStore(other, clock=lambda: T0).create_run(make_new_run())
        before = content(other)
        path.unlink()
        if then == "replaced":
            os.replace(other, path)
        for call in (lambda: store.get_run("run_live"), lambda: operation(store)):
            with pytest.raises(DatabaseReplacedError):
                call()
        if then == "replaced":
            assert content(path) == before
            assert RunStore(path).get_run("run_live") is not None  # a new store accepts it
        else:
            assert not path.exists()

    def test_a_file_that_was_refused_does_not_count_as_used(self, path: Path) -> None:
        good = path.with_name("good.sqlite3")
        os.replace(path, good)
        path.write_text("not a database", encoding="utf-8")
        store = RunStore(path)
        with pytest.raises(UnsupportedDatabaseError):
            store.get_run("run_live")
        os.replace(good, path)
        assert store.get_run("run_live") is None


class TestCleanup:
    @pytest.fixture
    def failing(self, commits: Commits, monkeypatch: pytest.MonkeyPatch) -> dict[str, Exception]:
        """Cleanup steps that fail after they did their work."""
        errors: dict[str, Exception] = {}
        opened = store_opens_with()

        def open_failing(*args: Any, **kwargs: Any) -> sqlite3.Connection:
            conn = opened(*args, **kwargs)
            for step, error in errors.items():
                conn.__dict__[step] = failing_after(getattr(conn, step), error)
            return conn

        def failing_after(action: Callable[[], None], error: Exception) -> Callable[[], None]:
            def step() -> None:
                action()
                raise error

            return step

        monkeypatch.setattr(run_store, "open_existing_database", open_failing)
        return errors

    ERRORS = (sqlite3.OperationalError("secret"), RuntimeError("secret"))

    @pytest.mark.parametrize("error", ERRORS, ids=lambda error: type(error).__name__)
    def test_a_saved_change_is_still_reported_as_saved(
        self,
        store: RunStore,
        commits: Commits,
        failing: dict[str, Exception],
        caplog: pytest.LogCaptureFixture,
        error: Exception,
    ) -> None:
        failing.update(rollback=error, close=error)
        assert store.create_run(make_new_run()).id == "run_live"
        assert (commits.count, commits.open_connections) == (1, set())  # close was still tried
        name = type(error).__name__
        assert [record.getMessage() for record in caplog.records] == [
            f"run store cleanup failed: rollback ({name})",
            f"run store cleanup failed: close ({name})",
        ]
        assert all(record.exc_info is None for record in caplog.records)
        assert "secret" not in caplog.text

    def test_the_log_names_the_kind_of_sqlite_error(
        self, store: RunStore, failing: dict[str, Exception], caplog: pytest.LogCaptureFixture
    ) -> None:
        error = failure(sqlite3.SQLITE_IOERR)
        error.sqlite_errorname = "SQLITE_IOERR"
        failing["close"] = error
        store.get_run("x")
        assert "close (SQLITE_IOERR)" in caplog.text

    @pytest.mark.parametrize("error", ERRORS, ids=lambda error: type(error).__name__)
    def test_the_original_error_is_still_reported(
        self,
        path: Path,
        store: RunStore,
        commits: Commits,
        failing: dict[str, Exception],
        error: Exception,
    ) -> None:
        failing.update(rollback=error, close=error)
        commits.fail_at_write = 2
        with pytest.raises(NotSavedError) as caught:
            store.create_run(make_new_run())
        assert str(caught.value.__cause__) == "planted"
        assert content(path)["workflow_runs"] == []

    def test_an_interruption_is_still_passed_on(
        self, store: RunStore, commits: Commits, failing: dict[str, Exception]
    ) -> None:
        def interrupt(commit: RealCommit) -> None:
            raise KeyboardInterrupt

        failing.update(rollback=RuntimeError(), close=RuntimeError())
        commits.plan = [interrupt]
        with pytest.raises(KeyboardInterrupt):
            store.create_run(make_new_run())
        assert commits.open_connections == set()

    def test_a_failing_log_changes_nothing(
        self,
        store: RunStore,
        failing: dict[str, Exception],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def broken_log(*args: object) -> None:
            raise RuntimeError("the disk with the log is full")

        monkeypatch.setattr(run_store.logger, "warning", broken_log)
        failing.update(rollback=RuntimeError(), close=RuntimeError())
        assert store.create_run(make_new_run()).id == "run_live"


class TestUpdateWithoutChanges:
    def test_the_expected_state_is_enough(self, path: Path, store: RunStore) -> None:
        store.create_run(make_new_run())
        intake = stored_intake(store)
        before = content(path)
        conn = connect(path)
        run_store._update(conn, "stage_executions", intake, intake)
        conn.commit()
        conn.close()
        assert content(path) == before

    @pytest.mark.parametrize("other", [{"id": "missing"}, {"status": "failed", "error_code": "x"}])
    def test_another_state_is_refused(
        self, path: Path, store: RunStore, other: dict[str, str]
    ) -> None:
        store.create_run(make_new_run())
        expected = StageExecution.model_validate({**stored_intake(store).model_dump(), **other})
        conn = connect(path)
        with pytest.raises(StateConflictError):
            run_store._update(conn, "stage_executions", expected, expected)
        conn.close()


def stored_intake(store: RunStore) -> StageExecution:
    detail = store.get_run("run_live")
    assert detail is not None
    return detail.stages[0]
