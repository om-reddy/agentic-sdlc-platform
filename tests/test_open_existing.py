"""Tests for opening a database that must already exist, also after a crash (ADR-0012).

The crashes are real: another process is killed in the middle of a write. It leaves a journal, the
file in which SQLite keeps the old content of what it was changing. SQLite uses it to undo the
unfinished change when the database is next opened for writing.
"""

import signal
import sqlite3
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from agentic_sdlc.storage import schema
from agentic_sdlc.storage.database import (
    connect,
    primary_error_code,
    verify_integrity_settings,
)
from agentic_sdlc.storage.schema import (
    DatabaseKind,
    UnsupportedDatabaseError,
    database_kind,
    open_database,
    open_existing_database,
    require_current_database,
)

LIVE, DEMO = DatabaseKind.LIVE, DatabaseKind.DEMO
ADD_REQUEST = "INSERT INTO feature_requests VALUES (?, 't', ?, 'me', 'low', ?, ?)"
TIME = "2026-12-01T09:00:00.000000Z"

CRASH = f"""
import os, signal, sqlite3, sys
path, mode = sys.argv[1:]
conn = sqlite3.connect(path)
conn.execute("PRAGMA cache_size = 1")  # so that changes reach the file before the commit
conn.execute("BEGIN IMMEDIATE")
for number in range(200):
    row = (f"unfinished-{{number}}", "x" * 3000, mode, "{TIME}")
    conn.execute("{ADD_REQUEST}", row)
os.kill(os.getpid(), signal.SIGKILL)
"""

TRY_TO_WRITE = """
import sqlite3, sys
conn = sqlite3.connect(sys.argv[1], timeout=0)
try:
    conn.execute("BEGIN IMMEDIATE")
    print("got the lock")
except sqlite3.OperationalError as error:
    print(error.sqlite_errorname)
"""


def create(path: Path, kind: DatabaseKind, *extra: str) -> Path:
    """A current database with one saved request, changed by ``extra`` statements."""
    conn = open_database(path, kind)
    conn.execute(ADD_REQUEST, ("saved", "s", kind.mode.value, TIME))
    for statement in extra:
        conn.execute(statement)
    conn.commit()
    conn.close()
    return path


def crash_while_writing(path: Path, kind: DatabaseKind) -> Path:
    before = path.read_bytes()
    result = subprocess.run([sys.executable, "-c", CRASH, str(path), kind.mode.value], check=False)
    assert result.returncode == -signal.SIGKILL
    assert journal(path).exists()
    assert path.read_bytes() != before  # the file really is half-changed
    return path


def journal(path: Path) -> Path:
    return path.with_name(path.name + "-journal")


def folder_content(folder: Path) -> dict[str, bytes]:
    return {file.name: file.read_bytes() for file in folder.iterdir()}


def request_ids(conn: sqlite3.Connection) -> list[str]:
    return [row["id"] for row in conn.execute("SELECT id FROM feature_requests")]


class TestAccepted:
    @pytest.mark.parametrize("kind", list(DatabaseKind))
    def test_an_existing_database_is_opened_for_writing(
        self, tmp_path: Path, kind: DatabaseKind
    ) -> None:
        path = create(tmp_path / "db.sqlite3", kind)
        before = folder_content(tmp_path)
        conn = open_existing_database(path, kind)
        assert folder_content(tmp_path) == before  # opening alone changes nothing
        assert database_kind(conn) is kind
        verify_integrity_settings(conn)
        assert not conn.in_transaction
        conn.execute(ADD_REQUEST, ("new", "s", kind.mode.value, TIME))
        conn.commit()
        assert request_ids(conn) == ["new", "saved"]
        conn.close()

    def test_it_works_while_another_connection_is_writing(self, tmp_path: Path) -> None:
        path = create(tmp_path / "live.sqlite3", LIVE)
        writer = connect(path)
        writer.execute("BEGIN IMMEDIATE")
        open_existing_database(path, LIVE).close()
        # The check must not drop this process's own lock, as closing a plain file would.
        command = [sys.executable, "-c", TRY_TO_WRITE, str(path)]
        other = subprocess.run(command, capture_output=True, text=True, check=True)
        assert other.stdout.strip() == "SQLITE_BUSY"
        writer.close()


class TestMissingFile:
    def test_it_is_refused_and_nothing_is_created(self, tmp_path: Path) -> None:
        for path in (tmp_path / "live.sqlite3", tmp_path / "folder" / "live.sqlite3"):
            with pytest.raises(UnsupportedDatabaseError, match="no database file"):
                open_existing_database(path, LIVE)
        assert list(tmp_path.iterdir()) == []

    def test_a_file_deleted_after_the_check_is_not_recreated(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = create(tmp_path / "live.sqlite3", LIVE)
        read_marker = schema._marked_kind

        def read_marker_then_delete(*args: Any) -> DatabaseKind | None:
            kind = read_marker(*args)
            path.unlink()
            return kind

        monkeypatch.setattr(schema, "_marked_kind", read_marker_then_delete)
        with pytest.raises(UnsupportedDatabaseError, match="cannot be read safely"):
            open_existing_database(path, LIVE)
        assert list(tmp_path.iterdir()) == []

    def test_connect_without_create_makes_neither_file_nor_folder(self, tmp_path: Path) -> None:
        with pytest.raises(sqlite3.OperationalError):
            connect(tmp_path / "folder" / "x.sqlite3", create=False)
        assert list(tmp_path.iterdir()) == []


def write(content: bytes) -> Callable[[Path], object]:
    return lambda path: path.write_bytes(content)


REFUSED: dict[str, tuple[Callable[[Path], object], str]] = {
    "demo database": (lambda p: create(p, DEMO), "not a live database"),
    "empty file": (write(b""), "not a live database"),
    "text file": (write(b"plain text, " * 100), "cannot be read safely"),
    "folder": (lambda p: p.mkdir(), "no database file"),
    "other marker": (lambda p: create(p, LIVE, "PRAGMA application_id = 7"), "not a live database"),
    "missing rule": (
        lambda p: create(p, LIVE, "DROP TRIGGER artifacts_no_update"),
        "differ from the expected",
    ),
    "rule with other spacing inside quotes": (
        lambda p: create(
            p,
            LIVE,
            "DROP TRIGGER links_no_delete",
            "CREATE TRIGGER links_no_delete BEFORE DELETE ON artifact_links WHEN 1 "
            "BEGIN SELECT RAISE(ABORT, 'a link  cannot be deleted'); END",
        ),
        "differ from",
    ),
    "extra table": (lambda p: create(p, LIVE, "CREATE TABLE notes (a)"), "differ from"),
    "newer version": (lambda p: create(p, LIVE, "PRAGMA user_version = 3"), "version 3 is not"),
}


@pytest.mark.parametrize("name", REFUSED)
def test_anything_else_is_refused_and_unchanged(tmp_path: Path, name: str) -> None:
    make, message = REFUSED[name]
    path = tmp_path / "db.sqlite3"
    make(path)
    before = {} if path.is_dir() else folder_content(tmp_path)
    with pytest.raises(UnsupportedDatabaseError, match=message):
        open_existing_database(path, LIVE)
    assert ({} if path.is_dir() else folder_content(tmp_path)) == before


class TestAfterACrash:
    @pytest.mark.parametrize("kind", list(DatabaseKind))
    def test_the_unfinished_change_is_undone(self, tmp_path: Path, kind: DatabaseKind) -> None:
        path = create(tmp_path / "db.sqlite3", kind)
        saved = path.read_bytes()
        crash_while_writing(path, kind)
        conn = open_existing_database(path, kind)
        assert request_ids(conn) == ["saved"]
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        conn.close()
        assert path.read_bytes() == saved
        assert not journal(path).exists()

    @pytest.mark.parametrize(("actual", "wanted"), [(DEMO, LIVE), (LIVE, DEMO)])
    def test_the_wrong_database_is_refused_before_it_is_repaired(
        self, tmp_path: Path, actual: DatabaseKind, wanted: DatabaseKind
    ) -> None:
        path = crash_while_writing(create(tmp_path / "db.sqlite3", actual), actual)
        before = folder_content(tmp_path)
        assert len(before) == 2  # the database and its journal
        with pytest.raises(UnsupportedDatabaseError, match=f"not a {wanted} database"):
            open_existing_database(path, wanted)
        assert folder_content(tmp_path) == before

    def test_the_schema_is_checked_after_the_repair(self, tmp_path: Path) -> None:
        # The marker is right, so SQLite repairs the file. Its changed rules are then refused.
        path = create(tmp_path / "live.sqlite3", LIVE, "DROP TRIGGER artifacts_no_update")
        crash_while_writing(path, LIVE)
        with pytest.raises(UnsupportedDatabaseError, match="differ from the expected"):
            open_existing_database(path, LIVE)


class TestLockConflictsAreNotUnsupported:
    def test_a_locked_database_is_reported_as_locked(self, tmp_path: Path) -> None:
        # A caller may wait and try again, which would be wrong for an unsupported file.
        path = create(tmp_path / "live.sqlite3", LIVE)
        writer = connect(path)
        writer.execute("BEGIN EXCLUSIVE")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            open_existing_database(path, LIVE, wait_seconds=0.05)
        writer.close()
        open_existing_database(path, LIVE).close()

    def test_a_lock_taken_after_the_marker_was_read_is_reported_as_locked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = create(tmp_path / "live.sqlite3", LIVE)
        writer = connect(path)
        read_marker = schema._marked_kind

        def read_marker_then_lock(*args: Any) -> DatabaseKind | None:
            kind = read_marker(*args)
            writer.execute("BEGIN EXCLUSIVE")
            return kind

        monkeypatch.setattr(schema, "_marked_kind", read_marker_then_lock)
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            open_existing_database(path, LIVE, wait_seconds=0.05)
        writer.close()

    def test_busy_inside_the_inspection_itself(self, tmp_path: Path) -> None:
        # No lock was taken first, so the first statement of the inspection meets the conflict.
        path = create(tmp_path / "live.sqlite3", LIVE)
        writer, reader = connect(path), connect(path, wait_seconds=0)
        writer.execute("BEGIN EXCLUSIVE")
        with pytest.raises(sqlite3.OperationalError) as caught:
            require_current_database(reader, LIVE)
        assert primary_error_code(caught.value) == sqlite3.SQLITE_BUSY
        writer.close()
        require_current_database(reader, LIVE)  # the same connection works afterwards
        reader.close()

    def test_locked_inside_the_inspection_itself(self) -> None:
        # Two connections with a shared cache are the simplest way to get a real SQLITE_LOCKED.
        uri = "file:locked-inspection?mode=memory&cache=shared"
        writer, reader = sqlite3.connect(uri, uri=True), sqlite3.connect(uri, uri=True)
        writer.execute("BEGIN")
        writer.execute("CREATE TABLE t (a)")
        with pytest.raises(sqlite3.OperationalError) as caught:
            require_current_database(reader, LIVE)
        assert caught.value.sqlite_errorcode == sqlite3.SQLITE_LOCKED_SHAREDCACHE
        assert primary_error_code(caught.value) == sqlite3.SQLITE_LOCKED
        writer.close()
        reader.close()

    @pytest.mark.parametrize("fails_at", ["user_version", "application_id", "sqlite_master"])
    @pytest.mark.parametrize(
        ("code", "expected"),
        [
            (sqlite3.SQLITE_BUSY, sqlite3.OperationalError),
            (sqlite3.SQLITE_BUSY_SNAPSHOT, sqlite3.OperationalError),
            (sqlite3.SQLITE_LOCKED, sqlite3.OperationalError),
            (sqlite3.SQLITE_CORRUPT, UnsupportedDatabaseError),
            (sqlite3.SQLITE_IOERR_READ, UnsupportedDatabaseError),
            (None, UnsupportedDatabaseError),
        ],
    )
    def test_every_statement_of_the_inspection_is_classified(
        self, tmp_path: Path, fails_at: str, code: int | None, expected: type[Exception]
    ) -> None:
        path = create(tmp_path / "live.sqlite3", LIVE)

        class Failing(sqlite3.Connection):
            def execute(self, statement: str, *args: Any) -> sqlite3.Cursor:
                if fails_at in statement:
                    error = sqlite3.OperationalError("planted")
                    if code is not None:
                        error.sqlite_errorcode = code
                    raise error
                return super().execute(statement, *args)

        conn = sqlite3.connect(path, factory=Failing)
        with pytest.raises(expected):
            require_current_database(conn, LIVE)
        conn.close()

    def test_the_waiting_time_is_set(self, tmp_path: Path) -> None:
        path = create(tmp_path / "live.sqlite3", LIVE)
        for wait, milliseconds in ((0.25, 250), (5.0, 5_000)):
            conn = open_existing_database(path, LIVE, wait_seconds=wait)
            assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == milliseconds
            conn.close()


class TestConnectionsAreClosed:
    @pytest.fixture
    def still_open(self, monkeypatch: pytest.MonkeyPatch) -> set[int]:
        """The connections that were opened and not closed yet."""
        connections: set[int] = set()

        class Tracked(sqlite3.Connection):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                connections.add(id(self))

            def close(self) -> None:
                connections.discard(id(self))
                super().close()

        real_connect = sqlite3.connect
        monkeypatch.setattr(
            sqlite3, "connect", lambda *a, **k: real_connect(*a, **k, factory=Tracked)
        )
        return connections

    def test_only_the_returned_connection_stays_open(
        self, tmp_path: Path, still_open: set[int]
    ) -> None:
        path = crash_while_writing(create(tmp_path / "live.sqlite3", LIVE), LIVE)
        conn = open_existing_database(path, LIVE)
        assert still_open == {id(conn)}
        conn.close()

    @pytest.mark.parametrize("name", REFUSED)
    def test_none_stays_open_after_a_refusal(
        self, tmp_path: Path, still_open: set[int], name: str
    ) -> None:
        path = tmp_path / "db.sqlite3"
        REFUSED[name][0](path)
        with pytest.raises(UnsupportedDatabaseError):
            open_existing_database(path, LIVE)
        assert still_open == set()

    @pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
    def test_none_stays_open_after_an_interruption(
        self,
        tmp_path: Path,
        still_open: set[int],
        monkeypatch: pytest.MonkeyPatch,
        error: type[BaseException],
    ) -> None:
        path = create(tmp_path / "live.sqlite3", LIVE)

        def fail(*args: object) -> None:
            raise error

        monkeypatch.setattr(schema, "require_current_database", fail)
        with pytest.raises(error):
            open_existing_database(path, LIVE)
        assert still_open == set()


class TestRequireCurrentDatabase:
    def test_an_empty_database_is_refused_and_stays_empty(self, tmp_path: Path) -> None:
        conn = connect(tmp_path / "x.sqlite3")
        with pytest.raises(UnsupportedDatabaseError, match="empty or has an old version"):
            require_current_database(conn, LIVE)
        assert conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()[0] == 0
        conn.close()

    def test_it_works_inside_a_write_transaction(self, live_conn: sqlite3.Connection) -> None:
        live_conn.execute("BEGIN IMMEDIATE")
        require_current_database(live_conn, LIVE)
        assert live_conn.in_transaction
        with pytest.raises(UnsupportedDatabaseError, match="not a demo database"):
            require_current_database(live_conn, DEMO)
        assert live_conn.in_transaction  # ending the transaction is the caller's decision
