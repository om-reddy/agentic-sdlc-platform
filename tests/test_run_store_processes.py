"""Tests with real processes: killed at the worst moments, and competing for the same run.

SIGKILL ends a process at once, without any cleanup in Python. It is the closest thing to a crash
that a test can do. It isn't a power loss: what was handed to the operating system stays there.
"""

import signal
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

import run_store_worker
from agentic_sdlc.domain.models import AttemptTrigger, ChargeBasis, RunStatus, StageStatus
from agentic_sdlc.storage.run_store import RunStore, StateConflictError
from agentic_sdlc.storage.schema import DatabaseKind, open_database
from factories import make_counts, make_new_attempt, make_new_run, make_stop
from run_store_worker import OPERATIONS, run_number
from test_run_store import content

WORKER = Path(run_store_worker.__file__)
RACERS = 4


@pytest.fixture
def path(tmp_path: Path) -> Path:
    file = tmp_path / "live.sqlite3"
    open_database(file, DatabaseKind.LIVE).close()
    return file


@pytest.fixture
def store(path: Path) -> RunStore:
    return RunStore(path)


def command(path: Path, *arguments: str) -> list[str]:
    return [sys.executable, str(WORKER), str(path), *arguments]


def check_file(path: Path) -> None:
    """SQLite's own complete check, and every reference."""
    conn = sqlite3.connect(path)
    assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    conn.close()


class TestKilled:
    @staticmethod
    def prepare(store: RunStore, operation: str) -> None:
        if operation == "create":
            return
        store.create_run(make_new_run())
        if operation in ("record", "stop", "complete"):
            store.start_attempt(make_new_attempt())

    @staticmethod
    def kill(path: Path, operation: str, moment: str) -> None:
        result = subprocess.run(
            command(path, "crash", operation, moment), check=False, timeout=60, capture_output=True
        )
        assert result.returncode == -signal.SIGKILL, result.stderr

    @pytest.mark.parametrize("operation", OPERATIONS)
    def test_before_the_commit_nothing_is_saved(
        self, path: Path, store: RunStore, operation: str
    ) -> None:
        self.prepare(store, operation)
        before, file_before = content(path), path.read_bytes()
        self.kill(path, operation, "before")
        assert path.with_name(path.name + "-journal").exists()
        if operation in ("create", "complete"):  # the big ones have already reached the file
            assert path.read_bytes() != file_before

        store.get_run("run_live")  # the next operation of the store undoes the unfinished change
        assert content(path) == before
        check_file(path)
        OPERATIONS[operation](store)
        assert content(path) != before

    @pytest.mark.parametrize("operation", OPERATIONS)
    def test_after_the_commit_everything_is_saved(
        self, path: Path, store: RunStore, operation: str
    ) -> None:
        self.prepare(store, operation)
        before = content(path)
        self.kill(path, operation, "after")
        saved = content(path)
        assert saved != before
        check_file(path)
        if operation == "start":  # never a second permission for the same attempt
            with pytest.raises(StateConflictError):
                OPERATIONS[operation](store)
        else:
            OPERATIONS[operation](store)
        assert content(path) == saved

    def test_a_killed_attempt_is_charged_its_allowance_and_can_be_repeated(
        self, path: Path, store: RunStore
    ) -> None:
        # What a later process does: it knows nothing about the lost requests.
        store.create_run(make_new_run())
        self.kill(path, "start", "after")
        self.kill(path, "record", "after")
        run = store.stop_attempt(make_stop(status="interrupted", error_code="interrupted"))
        assert run.status is RunStatus.PAUSED
        detail = store.get_run("run_live")
        assert detail is not None
        attempt = detail.stages[-1]
        assert attempt.status is StageStatus.INTERRUPTED
        assert attempt.measured_tokens == 70
        assert (attempt.charged_tokens, attempt.charge_basis) == (
            100_000,
            ChargeBasis.CONSERVATIVE,
        )
        result = store.start_attempt(make_new_attempt(2))
        assert result.attempt is not None
        assert result.attempt.trigger_kind is AttemptTrigger.RECOVERY
        assert result.attempt.allowance_tokens == 100_000

    @pytest.mark.parametrize("delay", [0.0, 0.011, 0.023, 0.037, 0.052])
    def test_at_any_moment_every_confirmed_run_is_there_and_complete(
        self, path: Path, store: RunStore, delay: float
    ) -> None:
        with subprocess.Popen(
            command(path, "stream"), stdout=subprocess.PIPE, text=True
        ) as process:
            assert process.stdout is not None
            confirmed = [process.stdout.readline().strip() for _ in range(3)]
            # Reading at the same time never shows an unfinished run.
            detail = store.get_run(confirmed[-1])
            assert detail is not None
            assert [a.status for a in detail.stages] == [StageStatus.SUCCEEDED]
            time.sleep(delay)
            process.kill()
            confirmed += process.stdout.read().split()

        assert confirmed == [f"run_{number}" for number in range(len(confirmed))]
        # The kill may have left an unfinished change. The store's next operation undoes it. A
        # read-only connection, as in content(), can't.
        assert store.get_run(confirmed[0]) is not None
        saved = content(path)
        for number, run_id in enumerate(confirmed):
            assert store.create_run(run_number(number)).id == run_id
        assert content(path) == saved  # all of them were recognized, and none was written again
        # At most the run that was being saved is there without a confirmation.
        assert len(saved["workflow_runs"]) in (len(confirmed), len(confirmed) + 1)
        assert len(saved["stage_executions"]) == len(saved["workflow_runs"])
        check_file(path)


class Racers:
    """Several processes that get their orders at almost the same time."""

    def __init__(self, processes: list[subprocess.Popen[str]]) -> None:
        self._processes = processes

    def run(self, *orders: str) -> list[str]:
        assert len(orders) == len(self._processes)
        for process, order in zip(self._processes, orders, strict=True):
            assert process.stdin is not None
            process.stdin.write(order + "\n")
            process.stdin.flush()
        return [self.read(process) for process in self._processes]

    @staticmethod
    def read(process: subprocess.Popen[str]) -> str:
        assert process.stdout is not None
        return process.stdout.readline().strip()


@contextmanager
def racing(path: Path) -> Iterator[Racers]:
    pipe = subprocess.PIPE
    processes = [
        subprocess.Popen(command(path, "race"), stdin=pipe, stdout=pipe, text=True)
        for _ in range(RACERS)
    ]
    try:
        assert [Racers.read(process) for process in processes] == ["ready"] * RACERS
        yield Racers(processes)
    finally:
        for process in processes:
            process.kill()
            process.communicate()


class TestCompeting:
    ROUNDS = 8

    def test_only_one_process_gets_the_permission_to_work(
        self, path: Path, store: RunStore
    ) -> None:
        with racing(path) as racers:
            for number in range(self.ROUNDS):
                run_id = store.create_run(run_number(number)).id
                # Equal input in even rounds, and four different attempt IDs in odd ones.
                names = ["same"] * RACERS if number % 2 == 0 else ["a", "b", "c", "d"]
                results = racers.run(*(f"start {run_id} {name}" for name in names))
                assert sorted(results) == ["StateConflictError"] * (RACERS - 1) + ["authorized"]
                detail = store.get_run(run_id)
                assert detail is not None
                running = [a for a in detail.stages if a.status is StageStatus.RUNNING]
                assert len(running) == 1
                winner = names[results.index("authorized")]
                assert running[0].id == f"{run_id}_{winner}"
        check_file(path)

    def test_an_attempt_ends_in_only_one_way(self, path: Path, store: RunStore) -> None:
        with racing(path) as racers:
            for number in range(self.ROUNDS):
                run_id = store.create_run(run_number(number)).id
                attempt_id = f"{run_id}_x"
                store.start_attempt(
                    make_new_attempt(
                        run_id=run_id, attempt_id=attempt_id, workspace_id=f"{number:032x}"
                    )
                )
                orders = ["stop", "complete"] * (RACERS // 2)
                results = racers.run(*(f"{order} {run_id} x" for order in orders))
                detail = store.get_run(run_id)
                assert detail is not None
                # The first one decides. Its equal repetition is confirmed, the other end refused.
                if detail.run.status is RunStatus.SUCCEEDED:
                    assert results == ["StateConflictError", "completed"] * (RACERS // 2)
                    assert len(detail.artifacts) == 1
                else:
                    assert detail.run.status is RunStatus.PAUSED
                    assert results == ["stopped", "StateConflictError"] * (RACERS // 2)
                    assert detail.artifacts == ()
        check_file(path)

    def test_no_change_is_lost_between_different_runs(self, path: Path, store: RunStore) -> None:
        runs = [store.create_run(run_number(number)).id for number in range(RACERS)]
        with racing(path) as racers:
            for order in ("start", "complete"):
                results = racers.run(*(f"{order} {run_id} x" for run_id in runs))
                assert set(results) == {"authorized" if order == "start" else "completed"}
        for run_id in runs:
            detail = store.get_run(run_id)
            assert detail is not None
            assert detail.run.status is RunStatus.SUCCEEDED
            assert detail.stages[-1].measured_tokens == make_counts(1_000, 500).total
            assert [a.id for a in detail.artifacts] == [f"art_{run_id}"]
        check_file(path)
