"""Opening SQLite connections with the settings this project relies on, and times as text."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

IN_MEMORY = ":memory:"
"""Special path for a temporary database that lives only in memory (used by tests)."""

_REQUIRED_SETTINGS: dict[str, int] = {
    "foreign_keys": 1,  # references are checked
    "defer_foreign_keys": 0,  # and not postponed, except where the schema says so
    "ignore_check_constraints": 0,  # CHECK rules are applied
}

MINIMUM_SQLITE = (3, 37, 0)
"""The first SQLite version with STRICT tables. The library comes with the Python in use."""


def utc_text(value: datetime) -> str:
    """A time as UTC text that always has six decimals, such as ``2026-12-01T09:00:00.000000Z``.

    Times are compared as text. With a fixed number of decimals, text order is time order.
    """
    # utcoffset() is None without a time zone, and also with one that doesn't know its offset.
    # Python would then silently use this computer's own time zone.
    if value.utcoffset() is None:
        raise ValueError("a time must be timezone-aware")
    return value.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


class IntegritySettingError(RuntimeError):
    """A connection doesn't have the SQLite settings that protect the data."""


def primary_error_code(error: sqlite3.Error) -> int | None:
    """SQLite's general error code, such as ``sqlite3.SQLITE_BUSY``.

    SQLite adds details in the higher bits, so ``error.sqlite_errorcode`` alone rarely matches.
    None means that Python's own module raised the error.
    """
    code = getattr(error, "sqlite_errorcode", None)
    return None if code is None else code & 0xFF


def is_lock_conflict(error: sqlite3.Error) -> bool:
    """Whether the database is fine but someone else is using it. Never proof of damage.

    - ``SQLITE_BUSY``: another connection holds a lock. SQLite has already waited for the
      connection's ``wait_seconds``. Trying again later can help.
    - ``SQLITE_LOCKED``: a conflict within one connection or a shared cache. SQLite doesn't wait,
      and waiting doesn't help. This project uses no shared cache, so it would be our own mistake.

    A caller decides separately whether to try again, and only ever for ``SQLITE_BUSY``.
    """
    return primary_error_code(error) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


def verify_integrity_settings(conn: sqlite3.Connection) -> None:
    """Read the settings back and raise ``IntegritySettingError`` if one is wrong.

    SQLite doesn't report a problem when a PRAGMA has no effect: for example, turning foreign
    keys on inside a transaction is silently ignored. Reading them back is the only proof.
    """
    for name, required in _REQUIRED_SETTINGS.items():
        row = conn.execute(f"PRAGMA {name}").fetchone()
        if row is None or row[0] != required:
            raise IntegritySettingError(f"SQLite setting {name} must be {required}")


def connect(
    path: str | Path,
    *,
    read_only: bool = False,
    create: bool = True,
    check_same_thread: bool = True,
    wait_seconds: float = 5.0,
) -> sqlite3.Connection:
    """Open a SQLite connection configured for this project.

    - Rows are returned as ``sqlite3.Row``, so columns can be read by name.
    - Foreign keys are enforced. SQLite leaves them off by default, which would let
      records point at runs that do not exist. The settings are read back to be sure.
    - ``read_only=True`` opens an existing database file in SQLite's read-only mode: any
      attempt to write fails. The web application uses this for every request.
    - ``check_same_thread=False`` allows the connection to be used from a different thread
      than the one that opened it. Only use it when the connection is still never used by
      two threads at the same time (for example, one connection per web request).
    - For a writable file database, the file and its parent folder are created if they are
      missing. ``create=False`` fails instead, so a lost database is never replaced by an empty
      one.
    - ``wait_seconds`` is how long SQLite waits for another connection's lock before it fails.
    """
    if sqlite3.sqlite_version_info < MINIMUM_SQLITE:
        needed = ".".join(map(str, MINIMUM_SQLITE))
        raise RuntimeError(f"SQLite {needed} or newer is needed, not {sqlite3.sqlite_version}")
    if read_only or not create:
        if str(path) == IN_MEMORY:
            raise ValueError("an in-memory database cannot be opened as an existing file")
        # SQLite URI syntax; as_uri() produces a correctly escaped absolute file:// URI.
        # Mode "ro" only reads and "rw" also writes. Neither creates a file.
        uri = f"{Path(path).resolve().as_uri()}?mode={'ro' if read_only else 'rw'}"
        conn = sqlite3.connect(
            uri, uri=True, timeout=wait_seconds, check_same_thread=check_same_thread
        )
    else:
        if str(path) != IN_MEMORY:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, timeout=wait_seconds, check_same_thread=check_same_thread)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        verify_integrity_settings(conn)
    except BaseException:  # nobody else can close a connection that is never returned
        conn.close()
        raise
    return conn
