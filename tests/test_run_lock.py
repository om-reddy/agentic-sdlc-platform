"""Tests for the lock that lets only one process work on a run (ADR-0013)."""

import fcntl
import os
import signal
import sqlite3
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from agentic_sdlc.orchestration.run_lock import (
    RunLockedError,
    UnsafeLocationError,
    hold_run_lock,
)
from workflow_helpers import create_live_database

HOLD = """
import sys
from pathlib import Path
from agentic_sdlc.orchestration.run_lock import RunLockedError, hold_run_lock
try:
    with hold_run_lock(Path(sys.argv[1]), sys.argv[2]):
        print("held", flush=True)
        sys.stdin.readline()
except RunLockedError:
    print("refused", flush=True)
"""


@pytest.fixture
def database(tmp_path: Path) -> Path:
    return create_live_database(tmp_path / "data")


def lock_file(database: Path, run_id: str = "run_1") -> Path:
    return database.parent / "locks" / f"{run_id}.lock"


def holder(database: Path, run_id: str = "run_1") -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-c", HOLD, str(database), run_id],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )


def answer(process: subprocess.Popen[str]) -> str:
    assert process.stdout is not None
    return process.stdout.readline().strip()


class TestExclusion:
    def test_another_process_is_refused_until_the_first_one_is_killed(self, database: Path) -> None:
        with holder(database) as first:
            assert answer(first) == "held"
            with pytest.raises(RunLockedError), hold_run_lock(database, "run_1"):
                pass
            with hold_run_lock(database, "run_2"):  # another run is free
                pass
            first.send_signal(signal.SIGKILL)
            first.wait()
            with hold_run_lock(database, "run_1"), holder(database) as second:
                assert answer(second) == "refused"

    def test_the_same_process_can_not_hold_it_twice(self, database: Path) -> None:
        with hold_run_lock(database, "run_1"):
            for _ in range(2):  # a refused try must not release it
                with pytest.raises(RunLockedError), hold_run_lock(database, "run_1"):
                    pass

    @pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt])
    def test_it_is_released_after_an_error(
        self, database: Path, error: type[BaseException]
    ) -> None:
        with pytest.raises(error), hold_run_lock(database, "run_1"):
            raise error
        with hold_run_lock(database, "run_1"):
            pass

    def test_a_started_program_does_not_keep_it(self, database: Path) -> None:
        with hold_run_lock(database, "run_1"):
            child = subprocess.Popen(
                [sys.executable, "-c", "input()"], stdin=subprocess.PIPE, close_fds=False
            )
        with child, hold_run_lock(database, "run_1"):
            child.kill()

    def test_no_file_stays_open_and_the_lock_file_stays(self, database: Path) -> None:
        def open_files() -> int:
            return len(os.listdir("/dev/fd"))

        with hold_run_lock(database, "run_1"):
            pass
        before, number = open_files(), lock_file(database).stat().st_ino
        for _ in range(3):
            with (
                hold_run_lock(database, "run_1"),
                pytest.raises(RunLockedError),
                hold_run_lock(database, "run_1"),
            ):
                pass
        assert open_files() == before
        assert lock_file(database).stat().st_ino == number  # never deleted or replaced

    def test_it_does_not_disturb_sqlite(self, database: Path) -> None:
        conn = sqlite3.connect(database)
        conn.execute("BEGIN IMMEDIATE")
        with hold_run_lock(database, "run_1"):
            pass
        code = (
            "import sqlite3, sys\n"
            "sqlite3.connect(sys.argv[1], timeout=0).execute('BEGIN IMMEDIATE')"
        )
        other = subprocess.run([sys.executable, "-c", code, str(database)], capture_output=True)
        assert b"locked" in other.stderr
        conn.close()


class TestAlternativePaths:
    def test_paths_to_the_same_folder_share_the_lock(
        self, database: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "link").symlink_to(tmp_path, target_is_directory=True)
        monkeypatch.chdir(database.parent)
        others = (
            Path(database.name),
            database.parent / ".." / "data" / database.name,
            tmp_path / "link" / "data" / database.name,  # a symlink further up
        )
        with hold_run_lock(database, "run_1"):
            for other in others:
                with pytest.raises(RunLockedError), hold_run_lock(other, "run_1"):
                    pass

    @pytest.mark.parametrize("make", [os.symlink, os.link], ids=["symlink", "hard link"])
    def test_a_second_name_of_the_database_is_refused(
        self, database: Path, tmp_path: Path, make: Callable[[Path, Path], None]
    ) -> None:
        other = tmp_path / "other"
        other.mkdir(mode=0o700)
        make(database, other / "live.sqlite3")
        with pytest.raises(UnsafeLocationError), hold_run_lock(other / "live.sqlite3", "run_1"):
            pass
        assert not (other / "locks").exists()

    def test_a_symlink_to_the_folder_is_refused(self, database: Path, tmp_path: Path) -> None:
        (tmp_path / "other").symlink_to(database.parent, target_is_directory=True)
        with (
            pytest.raises(UnsafeLocationError),
            hold_run_lock(tmp_path / "other" / database.name, "run_1"),
        ):
            pass


def make_pipe(database: Path) -> None:
    os.mkfifo(lock_file(database), 0o600)


def make_symlink(database: Path) -> None:
    target = database.parent / "target"
    target.write_text("precious", encoding="utf-8")
    target.chmod(0o600)
    lock_file(database).symlink_to(target)


def make_dangling_symlink(database: Path) -> None:
    lock_file(database).symlink_to(database.parent / "nowhere")


def make_hard_link(database: Path) -> None:
    lock_file(database).touch(mode=0o600)
    os.link(lock_file(database), database.parent / "second-name")


def make_open_file(database: Path) -> None:
    lock_file(database).touch()
    lock_file(database).chmod(0o640)


def make_folder(database: Path) -> None:
    lock_file(database).mkdir()


class TestUnsafe:
    def refused(self, database: Path, message: str = "") -> None:
        with (
            pytest.raises(UnsafeLocationError, match=message) as caught,
            hold_run_lock(database, "run_1"),
        ):
            pass
        assert str(database.parent) not in str(caught.value)

    @pytest.mark.parametrize(
        "prepare",
        [
            make_pipe,
            make_symlink,
            make_dangling_symlink,
            make_hard_link,
            make_open_file,
            make_folder,
        ],
    )
    def test_lock_files(self, database: Path, prepare: Callable[[Path], None]) -> None:
        lock_file(database).parent.mkdir(mode=0o700)
        prepare(database)
        self.refused(database, "lock file")
        assert not (database.parent / "nowhere").exists()

    @pytest.mark.parametrize("mode", [0o755, 0o710, 0o701, 0o770])
    @pytest.mark.parametrize("which", ["data", "locks"])
    def test_folders_that_are_open_to_others(self, database: Path, which: str, mode: int) -> None:
        folder = database.parent if which == "data" else database.parent / "locks"
        folder.mkdir(mode=0o700, exist_ok=True)
        folder.chmod(mode)
        self.refused(database)

    def test_a_pipe_is_refused_before_it_is_locked(self, database: Path) -> None:
        # macOS can't lock a pipe anyway, but Linux can.
        lock_file(database).parent.mkdir(mode=0o700)
        make_pipe(database)
        self.refused(database, "normal file")

    def test_a_symlink_as_the_lock_folder(self, database: Path, tmp_path: Path) -> None:
        (tmp_path / "elsewhere").mkdir(mode=0o700)
        (database.parent / "locks").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
        self.refused(database)
        assert list((tmp_path / "elsewhere").iterdir()) == []

    def test_another_owner(self, database: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        user = os.geteuid()
        monkeypatch.setattr(os, "geteuid", lambda: user + 1)
        self.refused(database)

    def test_a_missing_database(self, tmp_path: Path) -> None:
        (tmp_path / "data").mkdir(mode=0o700)
        self.refused(tmp_path / "data" / "live.sqlite3")
        assert list((tmp_path / "data").iterdir()) == []
        self.refused(tmp_path / "nowhere" / "live.sqlite3")

    @pytest.mark.parametrize("which", ["file", "folder"])
    def test_a_lock_that_is_replaced_while_it_is_taken(
        self, database: Path, monkeypatch: pytest.MonkeyPatch, which: str
    ) -> None:
        real = fcntl.flock

        def replace_then_lock(descriptor: int, operation: int) -> None:
            if which == "file":
                lock_file(database).unlink()
                lock_file(database).touch(mode=0o600)
            else:
                (database.parent / "locks").rename(database.parent / "moved")
                (database.parent / "locks").mkdir(mode=0o700)
            real(descriptor, operation)

        monkeypatch.setattr(fcntl, "flock", replace_then_lock)
        self.refused(database)

    def test_a_filesystem_without_locks(
        self, database: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def unsupported(descriptor: int, operation: int) -> None:
            raise OSError("not supported")

        monkeypatch.setattr(fcntl, "flock", unsupported)
        self.refused(database)

    @pytest.mark.parametrize("run_id", ["", "../run", "a/b", "run.1", "x" * 65, "run_1\n", "ü"])
    def test_ids_that_are_not_safe_as_a_file_name(self, database: Path, run_id: str) -> None:
        with pytest.raises(ValueError, match="isn't valid"), hold_run_lock(database, run_id):
            pass
        assert not (database.parent / "locks").exists()
