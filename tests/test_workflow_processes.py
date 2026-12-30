"""End-to-end tests with real processes: killed, interrupted, and competing for one run.

Everything is offline. Each process is a new Python program that knows only the database file, as
a later command does.
"""

import signal
import sqlite3
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

import workflow_worker
from agentic_sdlc.domain.models import RunDetail, RunStatus, Stage, StageStatus
from agentic_sdlc.orchestration.progress import check_progress
from agentic_sdlc.storage.run_store import RunStore
from workflow_helpers import STAGES, WORKFLOW, create_live_database
from workflow_worker import KILLED_AT

WORKER = Path(workflow_worker.__file__)
ALLOWANCE, USED = 20_000, 1_500


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return create_live_database(tmp_path / "data")


def launch(path: Path, command: str, point: str = "") -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, str(WORKER), str(path), command, point],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def finish(process: subprocess.Popen[str]) -> tuple[int, list[str]]:
    out, err = process.communicate(timeout=60)
    assert "Traceback" not in err, err
    return process.returncode, out.split()


def line(process: subprocess.Popen[str]) -> str:
    assert process.stdout is not None
    return process.stdout.readline().strip()


def load(path: Path, run_id: str) -> RunDetail | None:
    return RunStore(path).get_run(run_id)


def executions(path: Path) -> Counter[str]:
    log = path.parent / "executed.txt"
    return Counter(log.read_text(encoding="utf-8").split() if log.exists() else [])


def succeeded(detail: RunDetail) -> set[Stage]:
    return {a.stage for a in detail.stages if a.status is StageStatus.SUCCEEDED}


def check_finished(path: Path, run_id: str) -> None:
    """The run fits its workflow completely, and nothing in the file is broken."""
    stored = RunStore(path).get_run_with_links(run_id)
    assert stored is not None
    progress = check_progress(WORKFLOW, *stored)
    assert stored[0].run.status is RunStatus.SUCCEEDED
    assert (progress.damaged, len(progress.artifacts)) == (False, 3)
    conn = sqlite3.connect(path)
    assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    conn.close()


class TestKilled:
    @pytest.mark.parametrize("point", KILLED_AT)
    def test_another_process_continues_and_repeats_no_completed_step(
        self, path: Path, point: str
    ) -> None:
        code, (run_id,) = finish(launch(path, "start", point))
        assert code == -signal.SIGKILL
        left = load(path, run_id)
        if point == "create:1:before":
            assert left is None
            return
        assert left is not None
        abandoned = [a for a in left.stages if a.status is StageStatus.RUNNING]
        before = executions(path)

        assert finish(launch(path, run_id)) == (0, ["succeeded"])
        check_finished(path, run_id)
        again = executions(path) - before
        assert again == Counter(str(stage) for stage in STAGES if stage not in succeeded(left))
        detail = load(path, run_id)
        assert detail is not None
        ended = {a.id: a for a in detail.stages}
        for attempt in abandoned:  # nobody knows what it used, so never less than its allowance
            assert ended[attempt.id].status is StageStatus.INTERRUPTED
            assert ended[attempt.id].charged_tokens == ALLOWANCE
        assert len(detail.stages) == 4 + len(abandoned)

    def test_one_crash_after_another(self, path: Path) -> None:
        _, (run_id,) = finish(launch(path, "start", "start:1:after"))
        points = (
            "stop:1:before",
            "stop:1:after",
            "clean_up:1:before",
            "execute:1:after",
            "complete:1:before",
            "complete:1:after",
            "start:1:after",
            "complete:2:after",
        )
        for point in points:
            code, _ = finish(launch(path, run_id, point))
            # A point that this resume doesn't reach any more ends normally.
            assert code in (0, -signal.SIGKILL)
            detail = load(path, run_id)
            assert detail is not None
            assert sum(a.status is StageStatus.RUNNING for a in detail.stages) <= 1
        assert finish(launch(path, run_id)) == (0, ["succeeded"])
        check_finished(path, run_id)
        detail = load(path, run_id)
        assert detail is not None
        for stage in STAGES:
            attempts = [a for a in detail.stages if a.stage is stage]
            assert executions(path)[stage] <= len(attempts)
            assert sum(a.charged_tokens or 0 for a in attempts) >= USED * executions(path)[stage]


class TestCtrlC:
    def test_a_real_signal_saves_the_known_usage(self, path: Path) -> None:
        process = launch(path, "start", "wait:execute:2:before")
        run_id = line(process)
        assert line(process) == "waiting"
        process.send_signal(signal.SIGINT)
        assert finish(process) == (0, ["interrupted"])
        detail = load(path, run_id)
        assert detail is not None
        assert detail.run.status is RunStatus.PAUSED
        attempt = detail.stages[-1]
        assert (attempt.stage, attempt.status) == (Stage.DESIGN, StageStatus.INTERRUPTED)
        assert attempt.charged_tokens == USED

        assert finish(launch(path, run_id)) == (0, ["succeeded"])
        check_finished(path, run_id)
        assert executions(path) == {"requirements": 1, "design": 2, "coding": 1}


class TestCompeting:
    def test_only_one_process_works_on_a_run(self, path: Path) -> None:
        _, (run_id,) = finish(launch(path, "start", "start:1:after"))
        first = launch(path, run_id, "wait:execute:1:before")
        assert line(first) == "waiting"
        others = [launch(path, run_id) for _ in range(3)]
        assert [finish(other) for other in others] == [(0, ["locked"])] * 3
        assert first.communicate("go\n", timeout=60)[0].split() == ["succeeded"]
        check_finished(path, run_id)
        assert executions(path) == {str(stage): 1 for stage in STAGES}

    def test_processes_that_resume_at_the_same_time(self, path: Path) -> None:
        _, (run_id,) = finish(launch(path, "start", "start:1:after"))
        results = [finish(process) for process in [launch(path, run_id) for _ in range(4)]]
        # A late one can find the run finished, and then only reads it.
        assert {code for code, _ in results} == {0}
        assert {word for _, words in results for word in words} <= {"succeeded", "locked"}
        check_finished(path, run_id)
        assert executions(path) == {str(stage): 1 for stage in STAGES}

    def test_different_runs_do_not_block_each_other(self, path: Path) -> None:
        waiting = launch(path, "start", "wait:execute:1:before")
        first = line(waiting)
        assert line(waiting) == "waiting"
        code, (second, status) = finish(launch(path, "start"))
        assert (code, status) == (0, "succeeded")
        assert waiting.communicate("go\n", timeout=60)[0].split() == ["succeeded"]
        check_finished(path, first)
        check_finished(path, second)
