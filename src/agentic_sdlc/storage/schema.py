"""SQLite schema for workflow runs and their related records, and its safe creation.

Design notes:
- Column names match the domain model field names exactly, so a row converts to a model
  with no mapping code.
- CHECK constraints repeat the models' rules inside the database: a second line of defence if
  data is ever written without going through the models. Rules that need another row or the
  previous state are triggers (``triggers.py``).
- A CHECK passes when its result is NULL (unknown), so a missing value can slip through a
  comparison. Rules on columns that may be empty therefore use ``IS`` or test for NULL.
- Tables are ``STRICT``: SQLite otherwise stores 5.5 or 'abc' in an INTEGER column.
- Timestamps are stored as ISO 8601 text in UTC, so they can be compared as text. Decimals are
  optional, so two times within the same second may sort wrongly (Step 4.4 fixes this for live
  runs by always writing the same number of decimals).
- Every record also refers to its run's ``execution_mode``, so simulated and live records can't
  be mixed in one run.
- Child records are deleted automatically with their run (``ON DELETE CASCADE``), which only
  happens to simulated runs. A feature request cannot be deleted while runs refer to it.
- Protected tables are ``WITHOUT ROWID``: otherwise a row could be replaced through SQLite's
  hidden row number, which no unique key covers.
"""

import hashlib
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from enum import StrEnum
from functools import cache
from pathlib import Path

from agentic_sdlc.domain.models import (
    AgentRole,
    ApprovalOutcome,
    ArtifactType,
    AttemptTrigger,
    ChargeBasis,
    EventType,
    ExecutionMode,
    LinkRelation,
    Priority,
    RunFailureReason,
    RunStatus,
    Stage,
    StageStatus,
)
from agentic_sdlc.storage.database import (
    IN_MEMORY,
    connect,
    is_lock_conflict,
    verify_integrity_settings,
)
from agentic_sdlc.storage.triggers import triggers_for

SCHEMA_VERSION = 2
"""Stored in SQLite's ``user_version``; increase it when the schema changes."""


class DatabaseKind(StrEnum):
    """What a database file holds. Each file is marked with exactly one kind."""

    DEMO = "demo"
    LIVE = "live"

    @property
    def marker(self) -> int:
        """The number stored in SQLite's ``application_id``: the letters "ASD" or "ASL"."""
        return {DatabaseKind.DEMO: 0x41534400, DatabaseKind.LIVE: 0x41534C00}[self]

    @property
    def mode(self) -> ExecutionMode:
        """The only execution mode that such a file accepts."""
        return ExecutionMode.LIVE if self is DatabaseKind.LIVE else ExecutionMode.SIMULATED


class UnsupportedDatabaseError(RuntimeError):
    """The database isn't one that this version may use.

    This program changed nothing in it. SQLite itself may have undone a change that a crash left
    unfinished, which it does when a file is opened for writing, before its content can be checked.
    """


# ----- Tables -----------------------------------------------------------------------------


def _one_of(column: str, enum_type: type[StrEnum]) -> str:
    # Builds e.g. "CHECK (status IN ('running', 'failed'))". The values come from our own enum
    # definitions, never from user input, so building this SQL text is safe.
    values = ", ".join(f"'{member.value}'" for member in enum_type)
    return f"CHECK ({column} IN ({values}))"


def _filled(column: str) -> str:
    # Only for identifiers and origins, which every trace depends on.
    return f"CHECK ({column} <> '')"


def _utc(column: str) -> str:
    # Checks the shape 2026-12-01T09:00:00Z, with optional decimals before the Z. Date filters
    # and sorting compare these texts, which would go wrong with another time zone or format.
    shape = "[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T[0-9][0-9]:[0-9][0-9]:[0-9][0-9]*Z"
    return f"CHECK ({column} GLOB '{shape}')"


_LARGEST_FLOAT = "1.7976931348623157e308"  # anything above it is infinity


def _all_set(*columns: str) -> str:
    return " AND ".join(f"{column} IS NOT NULL" for column in columns)


_MODE = _one_of("execution_mode", ExecutionMode)
_STAGE = _one_of("stage", Stage)
_ROLE = _one_of("agent_role", AgentRole)
_RUN_REFERENCE = (
    "FOREIGN KEY (run_id, execution_mode) "
    "REFERENCES workflow_runs (id, execution_mode) ON DELETE CASCADE"
)
_MEASURED = (
    "(COALESCE(input_tokens, 0) + COALESCE(output_tokens, 0) "
    "+ COALESCE(cache_read_input_tokens, 0) + COALESCE(cache_creation_input_tokens, 0))"
)

_TABLE_SQL: dict[str, str] = {
    "feature_requests": f"""
CREATE TABLE feature_requests (
    id                  TEXT PRIMARY KEY {_filled("id")},
    title               TEXT NOT NULL,
    summary             TEXT NOT NULL,
    requested_by        TEXT NOT NULL,
    priority            TEXT NOT NULL {_one_of("priority", Priority)},
    execution_mode      TEXT NOT NULL {_MODE},
    created_at          TEXT NOT NULL {_utc("created_at")},
    UNIQUE (id, execution_mode)
) STRICT, WITHOUT ROWID""",
    "workflow_runs": f"""
CREATE TABLE workflow_runs (
    id                    TEXT PRIMARY KEY {_filled("id")},
    feature_request_id    TEXT NOT NULL,
    status                TEXT NOT NULL {_one_of("status", RunStatus)},
    execution_mode        TEXT NOT NULL {_MODE},
    started_at            TEXT NOT NULL {_utc("started_at")},
    finished_at           TEXT {_utc("finished_at")},
    input_tokens          INTEGER NOT NULL CHECK (input_tokens >= 0),
    output_tokens         INTEGER NOT NULL CHECK (output_tokens >= 0),
    estimated_cost_usd    REAL CHECK (
        estimated_cost_usd BETWEEN 0 AND {_LARGEST_FLOAT}),
    updated_at            TEXT {_utc("updated_at")},
    workflow_version      TEXT {_filled("workflow_version")},
    max_attempts_per_step INTEGER CHECK (max_attempts_per_step >= 1),
    token_budget          INTEGER CHECK (token_budget >= 1),
    min_output_tokens     INTEGER CHECK (min_output_tokens >= 1),
    failure_reason        TEXT {_one_of("failure_reason", RunFailureReason)},
    UNIQUE (id, execution_mode),
    UNIQUE (id, feature_request_id),
    FOREIGN KEY (feature_request_id, execution_mode)
        REFERENCES feature_requests (id, execution_mode),
    CONSTRAINT run_finish_time CHECK (
        (finished_at IS NOT NULL) = (status IN ('succeeded', 'failed', 'rejected'))),
    CONSTRAINT run_budget_minimum CHECK (token_budget >= min_output_tokens),
    CONSTRAINT run_failure_reason CHECK (failure_reason IS NULL OR status = 'failed'),
    CONSTRAINT simulated_run_cost CHECK (
        execution_mode = 'live' OR estimated_cost_usd IS NOT NULL),
    CONSTRAINT live_run_fields CHECK (execution_mode = 'simulated' OR (
        {_all_set("updated_at", "workflow_version", "max_attempts_per_step")}
        AND {_all_set("token_budget", "min_output_tokens")}
        AND (status <> 'failed' OR failure_reason IS NOT NULL)))
) STRICT, WITHOUT ROWID""",
    "stage_executions": f"""
CREATE TABLE stage_executions (
    id                          TEXT PRIMARY KEY {_filled("id")},
    run_id                      TEXT NOT NULL,
    stage                       TEXT NOT NULL {_STAGE},
    status                      TEXT NOT NULL {_one_of("status", StageStatus)},
    agent_role                  TEXT NOT NULL {_ROLE},
    execution_mode              TEXT NOT NULL {_MODE},
    attempt                     INTEGER NOT NULL CHECK (attempt >= 1),
    started_at                  TEXT {_utc("started_at")},
    finished_at                 TEXT {_utc("finished_at")},
    trigger_kind                TEXT {_one_of("trigger_kind", AttemptTrigger)},
    workspace_id                TEXT UNIQUE CHECK (
        length(workspace_id) = 32 AND workspace_id NOT GLOB '*[^0-9a-f]*'),
    prompt_version              TEXT {_filled("prompt_version")},
    model                       TEXT {_filled("model")},
    error_code                  TEXT CHECK (
        length(error_code) BETWEEN 1 AND 64 AND error_code NOT GLOB '*[^a-z0-9_]*'),
    allowance_tokens            INTEGER CHECK (allowance_tokens >= 0),
    input_tokens                INTEGER CHECK (input_tokens >= 0),
    output_tokens               INTEGER CHECK (output_tokens >= 0),
    cache_read_input_tokens     INTEGER CHECK (cache_read_input_tokens >= 0),
    cache_creation_input_tokens INTEGER CHECK (cache_creation_input_tokens >= 0),
    open_reserved_tokens        INTEGER CHECK (open_reserved_tokens >= 0),
    charged_tokens              INTEGER CHECK (charged_tokens >= 0),
    charge_basis                TEXT {_one_of("charge_basis", ChargeBasis)},
    UNIQUE (run_id, stage, attempt),
    UNIQUE (id, run_id, stage),
    {_RUN_REFERENCE},
    CONSTRAINT attempt_start_time CHECK (
        (started_at IS NOT NULL) = (status NOT IN ('pending', 'skipped'))),
    CONSTRAINT attempt_finish_time CHECK (
        (finished_at IS NOT NULL) = (status IN ('succeeded', 'failed', 'interrupted'))),
    CONSTRAINT attempt_trigger CHECK ((trigger_kind = 'first') = (attempt = 1)),
    CONSTRAINT attempt_error_code CHECK (
        error_code IS NULL OR status IN ('failed', 'interrupted')),
    CONSTRAINT charge_complete CHECK (
        (charged_tokens IS NULL) = (charge_basis IS NULL)
        AND (charged_tokens IS NOT NULL OR open_reserved_tokens IS NULL)),
    CONSTRAINT charge_measured CHECK (charge_basis IS NOT 'measured' OR (
        open_reserved_tokens IS 0 AND charged_tokens = {_MEASURED})),
    CONSTRAINT charge_conservative CHECK (charge_basis IS NOT 'conservative' OR (
        charged_tokens >= {_MEASURED} + COALESCE(open_reserved_tokens, 0)
        AND (open_reserved_tokens IS NOT NULL
             OR charged_tokens >= COALESCE(allowance_tokens, 0)))),
    CONSTRAINT live_attempt_fields CHECK (execution_mode = 'simulated' OR (
        status NOT IN ('pending', 'skipped')
        AND {_all_set("trigger_kind", "allowance_tokens", "input_tokens", "output_tokens")}
        AND {_all_set("cache_read_input_tokens", "cache_creation_input_tokens")}
        AND (status = 'running') = (charged_tokens IS NULL)
        AND (status IN ('failed', 'interrupted')) = (error_code IS NOT NULL))),
    CONSTRAINT live_agent_fields CHECK (
        execution_mode = 'simulated' OR agent_role = 'orchestrator' OR (
        {_all_set("workspace_id", "prompt_version")}
        AND allowance_tokens > 0
        AND (status <> 'succeeded' OR model IS NOT NULL)))
) STRICT, WITHOUT ROWID""",
    "agent_events": f"""
CREATE TABLE agent_events (
    id                  TEXT PRIMARY KEY {_filled("id")},
    run_id              TEXT NOT NULL,
    stage               TEXT NOT NULL {_STAGE},
    agent_role          TEXT NOT NULL {_ROLE},
    event_type          TEXT NOT NULL {_one_of("event_type", EventType)},
    message             TEXT NOT NULL,
    execution_mode      TEXT NOT NULL {_MODE},
    occurred_at         TEXT NOT NULL {_utc("occurred_at")},
    input_tokens        INTEGER NOT NULL CHECK (input_tokens >= 0),
    output_tokens       INTEGER NOT NULL CHECK (output_tokens >= 0),
    duration_ms         INTEGER CHECK (duration_ms >= 0),
    {_RUN_REFERENCE}
) STRICT""",
    "approval_decisions": f"""
CREATE TABLE approval_decisions (
    id                  TEXT PRIMARY KEY {_filled("id")},
    run_id              TEXT NOT NULL,
    stage               TEXT NOT NULL {_STAGE},
    outcome             TEXT NOT NULL {_one_of("outcome", ApprovalOutcome)},
    reviewer            TEXT NOT NULL,
    comment             TEXT NOT NULL,
    execution_mode      TEXT NOT NULL {_MODE},
    decided_at          TEXT NOT NULL {_utc("decided_at")},
    {_RUN_REFERENCE}
) STRICT""",
    "artifacts": f"""
CREATE TABLE artifacts (
    id                  TEXT PRIMARY KEY {_filled("id")},
    run_id              TEXT NOT NULL,
    stage               TEXT NOT NULL {_STAGE},
    artifact_type       TEXT NOT NULL {_one_of("artifact_type", ArtifactType)},
    title               TEXT NOT NULL,
    content             TEXT NOT NULL,
    execution_mode      TEXT NOT NULL {_MODE},
    created_at          TEXT NOT NULL {_utc("created_at")},
    feature_request_id  TEXT,
    execution_id        TEXT,
    content_version     INTEGER CHECK (content_version >= 1),
    schema_version      TEXT {_filled("schema_version")},
    content_sha256      TEXT CHECK (
        length(content_sha256) = 64 AND content_sha256 NOT GLOB '*[^0-9a-f]*'),
    UNIQUE (id, feature_request_id),
    UNIQUE (feature_request_id, artifact_type, content_version),
    UNIQUE (execution_id, artifact_type),
    {_RUN_REFERENCE},
    FOREIGN KEY (run_id, feature_request_id) REFERENCES workflow_runs (id, feature_request_id),
    FOREIGN KEY (execution_id, run_id, stage) REFERENCES stage_executions (id, run_id, stage),
    CONSTRAINT live_artifact_fields CHECK (execution_mode = 'simulated' OR (
        {_all_set("feature_request_id", "execution_id", "content_version")}
        AND {_all_set("schema_version", "content_sha256")}))
) STRICT, WITHOUT ROWID""",
    # The child reference is checked at commit, because links are saved before their child.
    "artifact_links": f"""
CREATE TABLE artifact_links (
    child_id            TEXT NOT NULL,
    parent_id           TEXT NOT NULL,
    feature_request_id  TEXT NOT NULL,
    relation            TEXT NOT NULL {_one_of("relation", LinkRelation)},
    PRIMARY KEY (child_id, parent_id, relation),
    FOREIGN KEY (child_id, feature_request_id) REFERENCES artifacts (id, feature_request_id)
        DEFERRABLE INITIALLY DEFERRED,
    FOREIGN KEY (parent_id, feature_request_id) REFERENCES artifacts (id, feature_request_id),
    CONSTRAINT link_not_to_itself CHECK (child_id <> parent_id)
) STRICT, WITHOUT ROWID""",
}

TABLES: tuple[str, ...] = tuple(_TABLE_SQL)
"""All tables, parents before children."""

_INDEX_SQL: tuple[str, ...] = (
    # At most one running attempt per live run. A partial index covers only matching rows.
    "CREATE UNIQUE INDEX one_running_attempt ON stage_executions (run_id) "
    "WHERE status = 'running' AND execution_mode = 'live'",
    # The dashboard's most common lookups. The unique keys already cover attempts by run.
    "CREATE INDEX idx_runs_started_at ON workflow_runs (started_at)",
    "CREATE INDEX idx_runs_status ON workflow_runs (status)",
    "CREATE INDEX idx_events_run ON agent_events (run_id, occurred_at)",
    "CREATE INDEX idx_approvals_run ON approval_decisions (run_id)",
    "CREATE INDEX idx_artifacts_run ON artifacts (run_id)",
)


def _create_objects(conn: sqlite3.Connection, kind: DatabaseKind) -> None:
    for statement in (*_TABLE_SQL.values(), *_INDEX_SQL):
        conn.execute(statement)
    for trigger in triggers_for(kind.mode):
        conn.execute(trigger.sql)
    # PRAGMA statements cannot take query parameters; both values are our own integers.
    conn.execute(f"PRAGMA application_id = {kind.marker}")
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")


# ----- Recognizing an existing database ---------------------------------------------------

_OLD_DEMO_FINGERPRINT = "c684701db2b6f5ca8af6d90312e86c8bc3f4a2eae5e555ab93a1491866199805"
"""Fingerprint of the complete version 1 schema, which never changed while it was in use.

It was calculated with ``ignore_spacing``, so version 1 files must be compared in the same way.
"""

_OLD_DEMO_TABLES = (
    "agent_events",
    "approval_decisions",
    "artifacts",
    "stage_executions",
    "workflow_runs",
    "feature_requests",
)
"""The version 1 tables, children before parents, which is the order to remove them in."""


class _State(StrEnum):
    EMPTY = "empty"
    READY = "ready"
    OLD_DEMO = "old_demo"


def _fingerprint(conn: sqlite3.Connection, *, ignore_spacing: bool = False) -> str | None:
    """A hash of every table, index, trigger and view, or None if there are none.

    SQLite keeps the text of each statement exactly as it was written, and it is compared exactly.
    Spaces matter: inside quotes they are part of a rule, as in ``status = 'failed'``.
    ``ignore_spacing`` is only for recognizing version 1 (``_OLD_DEMO_FINGERPRINT``).

    Names that start with ``sqlite_`` are reserved for SQLite's own objects.
    """
    rows = conn.execute(
        "SELECT type, name, tbl_name, sql FROM sqlite_master WHERE substr(name, 1, 7) <> 'sqlite_'"
    ).fetchall()
    if not rows:
        return None
    objects = sorted(
        (*tuple(row)[:3], " ".join(row[3].split()) if ignore_spacing else row[3]) for row in rows
    )
    return hashlib.sha256(repr(objects).encode()).hexdigest()


@cache
def _expected_fingerprint(kind: DatabaseKind) -> str | None:
    conn = connect(IN_MEMORY)
    try:
        _create_objects(conn, kind)
        return _fingerprint(conn)
    finally:
        conn.close()


def _holds_only_simulated(conn: sqlite3.Connection, tables: Iterable[str]) -> bool:
    return not any(
        conn.execute(
            f"SELECT EXISTS (SELECT 1 FROM {table} WHERE execution_mode IS NOT 'simulated')"
        ).fetchone()[0]
        for table in tables
    )


@contextmanager
def _unreadable_is_unsupported() -> Iterator[None]:
    """Turn SQLite's errors into ``UnsupportedDatabaseError``, except lock conflicts.

    The one place that decides this. A lock conflict passes through unchanged, because it says
    nothing about the file.
    """
    try:
        yield
    except sqlite3.DatabaseError as error:
        if is_lock_conflict(error):
            raise
        raise UnsupportedDatabaseError("the database cannot be read safely") from error


def _inspect(conn: sqlite3.Connection, kind: DatabaseKind) -> _State:
    """Decide what the database is, by reading only. Anything not recognized is refused."""
    with _unreadable_is_unsupported():
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        marker = conn.execute("PRAGMA application_id").fetchone()[0]
        fingerprint = _fingerprint(conn)
        if version == 0 and marker == 0 and fingerprint is None:
            return _State.EMPTY
        if version == SCHEMA_VERSION:
            if marker != kind.marker:
                raise UnsupportedDatabaseError(f"this is not a {kind} database")
            if fingerprint != _expected_fingerprint(kind):
                raise UnsupportedDatabaseError(
                    "the database's tables or rules differ from the expected ones"
                )
            return _State.READY
        if (
            version == 1
            and marker == 0
            and _fingerprint(conn, ignore_spacing=True) == _OLD_DEMO_FINGERPRINT
        ):
            if kind is DatabaseKind.DEMO and _holds_only_simulated(conn, _OLD_DEMO_TABLES):
                return _State.OLD_DEMO
            raise UnsupportedDatabaseError(
                "this version 1 database is not a demo with only simulated records"
            )
    raise UnsupportedDatabaseError(
        f"database schema version {version} is not supported or not recognized "
        f"(expected {SCHEMA_VERSION})"
    )


def database_kind(conn: sqlite3.Connection) -> DatabaseKind | None:
    """The kind in the database's marker, or None if it has no known marker."""
    marker = conn.execute("PRAGMA application_id").fetchone()[0]
    return next((kind for kind in DatabaseKind if kind.marker == marker), None)


def require_current_database(conn: sqlite3.Connection, kind: DatabaseKind) -> None:
    """Raise ``UnsupportedDatabaseError`` unless this is a complete, current ``kind`` database.

    This only reads, and neither starts nor ends a transaction. Before writing, call it inside the
    write transaction, so that no other process can change the database after the check.

    **This isn't a check of the data.** It proves that the tables and rules are the expected ones,
    not that the stored rows are complete, undamaged or valid. Code that uses a row must
    validate it. Scans of the whole file, such as ``PRAGMA integrity_check``, are for diagnosis,
    not for each operation.
    """
    if _inspect(conn, kind) is not _State.READY:
        raise UnsupportedDatabaseError("the database is empty or has an old version")


# ----- Creating and opening ---------------------------------------------------------------


def initialize_schema(
    conn: sqlite3.Connection, kind: DatabaseKind, *, recreate_old_demo: bool = False
) -> None:
    """Make sure ``conn`` is a ``kind`` database of the current version. Safe to repeat.

    An empty database gets the schema. A recognized version 1 demo is replaced by an empty
    current one, only with ``recreate_old_demo``. Everything else raises
    ``UnsupportedDatabaseError``. The check and the change share one transaction, so another
    process can't change the database in between, and a failure leaves it as it was.
    """
    verify_integrity_settings(conn)
    if conn.in_transaction:
        raise RuntimeError("initialize_schema needs a connection without an open transaction")
    try:
        conn.execute("BEGIN IMMEDIATE")  # takes the write lock now, before reading
        state = _inspect(conn, kind)
        if state is _State.OLD_DEMO:
            if not recreate_old_demo:
                raise UnsupportedDatabaseError(
                    "this demo database has the old schema version 1. Seed the demo data to "
                    "recreate it, or delete the file"
                )
            for table in _OLD_DEMO_TABLES:
                conn.execute(f"DROP TABLE {table}")
        if state is not _State.READY:
            _create_objects(conn, kind)
        conn.commit()
    except BaseException:  # also on Ctrl+C, so that no half-made schema can be kept
        conn.rollback()
        raise


def open_database(
    path: str | Path, kind: DatabaseKind, *, recreate_old_demo: bool = False
) -> sqlite3.Connection:
    """Open a writable database file of ``kind``, creating it if it doesn't exist.

    An existing file is first checked through a read-only connection, so a file that isn't
    ours is refused without ever being opened for writing.
    """
    file = Path(path)
    if str(path) != IN_MEMORY and file.exists() and file.stat().st_size > 0:
        reader = connect(file, read_only=True)
        try:
            _inspect(reader, kind)
        finally:
            reader.close()
    conn = connect(path)
    try:
        initialize_schema(conn, kind, recreate_old_demo=recreate_old_demo)
    except BaseException:
        conn.close()
        raise
    return conn


def _marked_kind(file: Path, wait_seconds: float) -> DatabaseKind | None:
    """Read a file's marker without changing the file, even if a crash left it half-changed."""
    try:
        conn = connect(file, read_only=True, wait_seconds=wait_seconds)
        try:
            return database_kind(conn)
        finally:
            conn.close()
    except sqlite3.OperationalError as error:
        if getattr(error, "sqlite_errorcode", 0) != sqlite3.SQLITE_READONLY_ROLLBACK:
            raise
    # A crash left a journal, and SQLite wants to undo the unfinished change before reading, which
    # a read-only connection can't do. "immutable" ignores the journal. That is safe only for the
    # marker, which never changes after the database is created.
    # Never read the file with open() instead: closing it would drop this process's SQLite locks.
    conn = sqlite3.connect(f"{file.resolve().as_uri()}?immutable=1", uri=True)
    try:
        return database_kind(conn)
    finally:
        conn.close()


def open_existing_database(
    path: str | Path, kind: DatabaseKind, *, wait_seconds: float = 5.0
) -> sqlite3.Connection:
    """Open a database of ``kind`` for writing. The file must exist and is never created.

    1. The marker is read without changing anything. A file of another kind is refused here.
    2. The file is opened for writing. If a crash interrupted a write, SQLite now undoes it.
    3. The complete schema is checked. It couldn't be before, while the file was half-changed.

    What this can't detect: a journal from another database that was put next to the file, which
    SQLite would apply, or a file that is swapped between steps 1 and 2. The marker prevents
    mistakes, but doesn't prove who made the file.

    Raises:
        UnsupportedDatabaseError: the file is missing, unreadable or not a current ``kind`` one.
        sqlite3.OperationalError: a lock conflict. Usually another connection held its lock for
            ``wait_seconds``, but SQLite can give up sooner (see ``is_lock_conflict``).
    """
    file = Path(path)
    if not file.is_file():
        raise UnsupportedDatabaseError("there is no database file; nothing was created")
    with _unreadable_is_unsupported():
        if _marked_kind(file, wait_seconds) is not kind:
            raise UnsupportedDatabaseError(f"this is not a {kind} database")
        conn = connect(file, create=False, wait_seconds=wait_seconds)
        try:
            # One read transaction, so every part of the check sees the same state. The first
            # read takes the lock, and undoes an unfinished change.
            conn.execute("BEGIN")
            require_current_database(conn, kind)
            conn.rollback()
        except BaseException:
            conn.close()
            raise
    return conn
