"""Opening SQLite connections with the settings this project relies on."""

import sqlite3
from pathlib import Path

IN_MEMORY = ":memory:"
"""Special path for a temporary database that lives only in memory (used by tests)."""


def connect(
    path: str | Path, *, read_only: bool = False, check_same_thread: bool = True
) -> sqlite3.Connection:
    """Open a SQLite connection configured for this project.

    - Rows are returned as ``sqlite3.Row``, so columns can be read by name.
    - Foreign keys are enforced. SQLite leaves them off by default, which would let
      records point at runs that do not exist.
    - ``read_only=True`` opens an existing database file in SQLite's read-only mode: any
      attempt to write fails. The web application uses this for every request.
    - ``check_same_thread=False`` allows the connection to be used from a different thread
      than the one that opened it. Only use it when the connection is still never used by
      two threads at the same time (for example, one connection per web request).
    - For a writable file database, the parent folder is created if it is missing.
    """
    if read_only:
        if str(path) == IN_MEMORY:
            raise ValueError("an in-memory database cannot be opened read-only")
        # SQLite URI syntax; as_uri() produces a correctly escaped absolute file:// URI.
        uri = f"{Path(path).resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, check_same_thread=check_same_thread)
    else:
        if str(path) != IN_MEMORY:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, check_same_thread=check_same_thread)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn
