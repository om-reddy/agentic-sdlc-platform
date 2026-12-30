"""A separate process that uses the run store, for ``test_run_store_processes.py``.

Usage: ``python run_store_worker.py DATABASE MODE [ARGUMENT ...]``

- ``crash OPERATION before|after``: carry out one operation, and kill this process just before or
  just after its commit.
- ``stream``: create one run after another, and print each ID once its save is confirmed.
- ``race``: for each line ``OPERATION RUN_ID NAME`` on standard input, carry out the operation and
  print its outcome.
"""

import os
import signal
import sqlite3
import sys
from collections.abc import Callable
from itertools import count
from pathlib import Path
from typing import Any

from agentic_sdlc.domain.models import RunStatus
from agentic_sdlc.storage import run_store
from agentic_sdlc.storage.run_store import RunStore, StartResult
from factories import make_complete, make_counts, make_new_attempt, make_new_run, make_stop

BIG_TEXT = "x" * 1_000_000
"""More than the small cache below holds, so SQLite writes to the file before the commit."""


def create(store: RunStore) -> object:
    return store.create_run(make_new_run(summary=BIG_TEXT))


def start(store: RunStore) -> object:
    return store.start_attempt(make_new_attempt())


def record(store: RunStore) -> None:
    store.record_usage("att_1", make_counts(50, 20))


def stop(store: RunStore) -> object:
    return store.stop_attempt(make_stop(usage=make_counts(50, 20), open_reserved=0))


def complete(store: RunStore) -> object:
    return store.complete_attempt(make_complete(artifact={"content": BIG_TEXT}))


def mark(store: RunStore) -> object:
    return store.mark_run_damaged("run_live", expected=RunStatus.RUNNING)


OPERATIONS: dict[str, Callable[[RunStore], object]] = {
    operation.__name__: operation for operation in (create, start, record, stop, complete, mark)
}


def crash(path: Path, operation: str, moment: str) -> None:
    opened, commit = vars(run_store)["open_existing_database"], run_store._commit

    def open_with_small_cache(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn: sqlite3.Connection = opened(*args, **kwargs)
        conn.execute("PRAGMA cache_size = 1")
        return conn

    def commit_and_die(conn: sqlite3.Connection) -> None:
        if moment == "after":
            commit(conn)
        os.kill(os.getpid(), signal.SIGKILL)

    vars(run_store)["open_existing_database"] = open_with_small_cache
    run_store._commit = commit_and_die
    OPERATIONS[operation](RunStore(path))


def stream(path: Path) -> None:
    store = RunStore(path)
    for number in count():
        store.create_run(run_number(number))
        print(f"run_{number}", flush=True)


def run_number(number: int) -> run_store.NewRun:
    return make_new_run(
        run_id=f"run_{number}",
        feature_request_id=f"fr_{number}",
        intake_attempt_id=f"intake_{number}",
    )


def race(path: Path) -> None:
    store = RunStore(path)
    print("ready", flush=True)
    for line in sys.stdin:
        operation, run_id, name = line.split()
        try:
            print(outcome(store, operation, run_id, name), flush=True)
        except run_store.RunStoreError as error:
            print(type(error).__name__, flush=True)


def outcome(store: RunStore, operation: str, run_id: str, name: str) -> str:
    """``name`` makes the attempt and workspace ID. Callers with equal names have equal input."""
    attempt_id = f"{run_id}_{name}"
    if operation == "start":
        workspace = attempt_id.encode().hex().rjust(32, "0")[-32:]
        new = make_new_attempt(run_id=run_id, attempt_id=attempt_id, workspace_id=workspace)
        result: StartResult = store.start_attempt(new)
        return "authorized" if result.attempt else "refused"
    if operation == "stop":
        store.stop_attempt(make_stop(attempt_id=attempt_id, usage=make_counts(5), open_reserved=0))
        return "stopped"
    artifact = {"artifact_id": f"art_{run_id}"}
    store.complete_attempt(make_complete(attempt_id=attempt_id, artifact=artifact))
    return "completed"


if __name__ == "__main__":
    database, mode, *arguments = sys.argv[1:]
    if mode == "crash":
        crash(Path(database), *arguments)
    elif mode == "stream":
        stream(Path(database))
    else:
        race(Path(database))
