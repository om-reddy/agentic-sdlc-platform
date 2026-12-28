"""Tests for recognizing, creating and refusing database files (schema version and marker)."""

import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest

from agentic_sdlc.demo.seed import DEFAULT_RUN_COUNT, prepare_database, seed_database
from agentic_sdlc.storage import schema
from agentic_sdlc.storage.database import IN_MEMORY, connect
from agentic_sdlc.storage.repository import WorkflowRepository
from agentic_sdlc.storage.schema import (
    SCHEMA_VERSION,
    DatabaseKind,
    UnsupportedDatabaseError,
    database_kind,
    initialize_schema,
    open_database,
)
from factories import FIXED_DATE

V1_SQL = (Path(__file__).parent / "schema_v1.sql").read_text(encoding="utf-8")
ADD_REQUEST = "INSERT INTO feature_requests VALUES ('{id}', 't', 's', 'me', 'low', '{mode}', 'now')"
ADD_RUN = "INSERT INTO workflow_runs VALUES ('r', 'fr', 'running', '{mode}', 'now', NULL, 0, 0, 0)"
ADD_EVENT = (
    "INSERT INTO agent_events VALUES "
    "('e', 'r', 'intake', 'orchestrator', 'started', 'm', '{mode}', 'now', 0, 0, NULL)"
)


def old_demo(path: Path, *extra: str) -> Path:
    """A version 1 file with one simulated run, changed by ``extra`` statements."""
    conn = sqlite3.connect(path)
    conn.executescript(V1_SQL + "PRAGMA user_version = 1;")
    conn.execute(ADD_REQUEST.format(id="fr", mode="simulated"))
    conn.execute(ADD_RUN.format(mode="simulated"))
    for statement in extra:
        conn.execute(statement)
    conn.commit()
    conn.close()
    return path


def current(path: Path, kind: DatabaseKind, *extra: str) -> Path:
    conn = open_database(path, kind)
    for statement in extra:
        conn.execute(statement)
    conn.commit()
    conn.close()
    return path


def unknown(path: Path, *statements: str) -> Path:
    conn = sqlite3.connect(path)
    for statement in statements:
        conn.execute(statement)
    conn.commit()
    conn.close()
    return path


def seed(path: Path) -> None:
    prepare_database(path, seed_demo=True, reference_date=FIXED_DATE)


class TestAccepted:
    @pytest.mark.parametrize("kind", list(DatabaseKind))
    def test_new_file_gets_version_and_marker(self, tmp_path: Path, kind: DatabaseKind) -> None:
        conn = open_database(tmp_path / "folder" / "new.sqlite3", kind)
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION == 2
        assert database_kind(conn) is kind
        conn.close()

    def test_empty_file_counts_as_new(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.sqlite3"
        path.touch()
        open_database(path, DatabaseKind.DEMO).close()

    def test_current_database_is_used_as_it_is(self, tmp_path: Path) -> None:
        path = tmp_path / "demo.sqlite3"
        seed(path)
        before = path.read_bytes()
        open_database(path, DatabaseKind.DEMO).close()
        assert path.read_bytes() == before

    def test_old_demo_is_recreated_and_seeded(self, tmp_path: Path) -> None:
        path = old_demo(tmp_path / "demo.sqlite3")
        seed(path)
        conn = open_database(path, DatabaseKind.DEMO)
        assert WorkflowRepository(conn).count_runs() == DEFAULT_RUN_COUNT
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        conn.close()

    def test_analyzed_old_demo_is_still_recognized(self, tmp_path: Path) -> None:
        seed(old_demo(tmp_path / "demo.sqlite3", "ANALYZE"))  # adds SQLite's own tables only


OLD_LIVE_REQUEST = ADD_REQUEST.format(id="fr2", mode="live")

REFUSED: dict[str, tuple[Callable[[Path], Path], str]] = {
    "live database": (lambda p: current(p, DatabaseKind.LIVE), "not a demo database"),
    "version 2 without a marker": (
        lambda p: current(p, DatabaseKind.DEMO, "PRAGMA application_id = 0"),
        "not a demo database",
    ),
    "version 2 with a missing rule": (
        lambda p: current(p, DatabaseKind.DEMO, "DROP TRIGGER artifacts_no_update"),
        "differ from the expected",
    ),
    "version 2 with another table": (
        lambda p: current(p, DatabaseKind.DEMO, "CREATE TABLE notes (a)"),
        "differ from the expected",
    ),
    "old demo with a live request": (lambda p: old_demo(p, OLD_LIVE_REQUEST), "only simulated"),
    "old demo with a live run": (
        lambda p: old_demo(p, "UPDATE workflow_runs SET execution_mode = 'live'"),
        "only simulated",
    ),
    "old demo with one live event": (
        lambda p: old_demo(p, ADD_EVENT.format(mode="live")),
        "only simulated",
    ),
    "old demo with another table": (
        lambda p: old_demo(p, "CREATE TABLE notes (a)"),
        "not recognized",
    ),
    "old demo with a look-alike internal table": (
        lambda p: old_demo(p, "CREATE TABLE sqliteXnotes (a)"),
        "not recognized",
    ),
    "old demo with another column": (
        lambda p: old_demo(p, "ALTER TABLE artifacts ADD COLUMN note TEXT"),
        "not recognized",
    ),
    "old demo with a view": (
        lambda p: old_demo(p, "CREATE VIEW v AS SELECT id FROM artifacts"),
        "not recognized",
    ),
    "old demo with another program's marker": (
        lambda p: old_demo(p, "PRAGMA application_id = 7"),
        "not recognized",
    ),
    "old demo tables without a version": (
        lambda p: old_demo(p, "PRAGMA user_version = 0"),
        "not recognized",
    ),
    "someone else's database": (lambda p: unknown(p, "CREATE TABLE t (a)"), "not recognized"),
    "someone else's version 1": (
        lambda p: unknown(p, "CREATE TABLE t (a)", "PRAGMA user_version = 1"),
        "not recognized",
    ),
    "newer version": (
        lambda p: current(p, DatabaseKind.DEMO, "PRAGMA user_version = 3"),
        "version 3 is not supported",
    ),
    "not a database": (
        lambda p: p if p.write_bytes(b"plain text, " * 100) else p,
        "cannot be read safely",
    ),
}


@pytest.mark.parametrize("name", REFUSED)
def test_anything_else_is_refused_and_unchanged(tmp_path: Path, name: str) -> None:
    make, message = REFUSED[name]
    path = make(tmp_path / "db.sqlite3")
    before = path.read_bytes()
    with pytest.raises(UnsupportedDatabaseError, match=message):
        seed(path)
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["db.sqlite3"]  # no journal left behind


class TestOldDemoIsHandledCarefully:
    def test_not_recreated_when_seeding_is_off(self, tmp_path: Path) -> None:
        path = old_demo(tmp_path / "demo.sqlite3")
        before = path.read_bytes()
        with pytest.raises(UnsupportedDatabaseError, match="Seed the demo data"):
            prepare_database(path, seed_demo=False, reference_date=FIXED_DATE)
        assert path.read_bytes() == before

    def test_never_becomes_a_live_database(self, tmp_path: Path) -> None:
        path = old_demo(tmp_path / "demo.sqlite3")
        with pytest.raises(UnsupportedDatabaseError, match="only simulated"):
            open_database(path, DatabaseKind.LIVE, recreate_old_demo=True)

    @pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
    def test_failure_halfway_leaves_the_old_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[BaseException]
    ) -> None:
        path = old_demo(tmp_path / "demo.sqlite3")
        before = path.read_bytes()
        schema._expected_fingerprint(DatabaseKind.DEMO)  # so that only the change itself fails
        create = schema._create_objects

        def create_then_fail(conn: sqlite3.Connection, kind: DatabaseKind) -> None:
            create(conn, kind)
            raise error

        monkeypatch.setattr(schema, "_create_objects", create_then_fail)
        with pytest.raises(error):
            seed(path)
        assert path.read_bytes() == before


class TestInitializeSchema:
    def test_live_marker_is_checked_on_an_open_connection_too(self) -> None:
        conn = connect(IN_MEMORY)
        initialize_schema(conn, DatabaseKind.LIVE)
        with pytest.raises(UnsupportedDatabaseError, match="not a demo database"):
            seed_database(conn)
        conn.close()

    def test_open_transaction_is_refused_and_kept(self, conn: sqlite3.Connection) -> None:
        conn.execute("BEGIN")
        with pytest.raises(RuntimeError, match="without an open transaction"):
            initialize_schema(conn, DatabaseKind.DEMO)
        assert conn.in_transaction


class TestFingerprint:
    @staticmethod
    def of(statement: str, *, ignore_spacing: bool = False) -> str | None:
        conn = sqlite3.connect(IN_MEMORY)
        conn.execute(statement)
        try:
            return schema._fingerprint(conn, ignore_spacing=ignore_spacing)
        finally:
            conn.close()

    @pytest.mark.parametrize(
        ("rule", "different_rule"),
        [
            ("CHECK (a <> 'x y')", "CHECK (a <> 'x  y')"),
            ("CHECK (a <> 'x y')", "CHECK (a <> 'x\ty')"),
            ("CHECK (a <> 'x y')", "CHECK (a <> 'x\ny')"),
            ('CHECK ("a b" <> 1)', 'CHECK ("a  b" <> 1)'),
        ],
    )
    def test_spacing_inside_quotes_is_a_difference(self, rule: str, different_rule: str) -> None:
        table = 'CREATE TABLE t (a, "a b", "a  b", {})'
        one, other = table.format(rule), table.format(different_rule)
        assert self.of(one) != self.of(other)
        # Version 1 was recognized without this difference, which is why the option exists.
        assert self.of(one, ignore_spacing=True) == self.of(other, ignore_spacing=True)

    @pytest.mark.parametrize("kind", list(DatabaseKind))
    def test_a_current_database_is_recognized_after_vacuum(
        self, tmp_path: Path, kind: DatabaseKind
    ) -> None:
        # VACUUM rewrites the whole file, but keeps the text of the schema.
        path = current(tmp_path / "db.sqlite3", kind)
        conn = sqlite3.connect(path)
        conn.execute("VACUUM")
        conn.close()
        open_database(path, kind).close()

    def test_version_1_is_still_recognized_by_its_original_fingerprint(
        self, tmp_path: Path
    ) -> None:
        conn = connect(old_demo(tmp_path / "demo.sqlite3"))
        assert schema._fingerprint(conn, ignore_spacing=True) == schema._OLD_DEMO_FINGERPRINT
        conn.close()
