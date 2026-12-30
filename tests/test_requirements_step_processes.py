"""The requirements workflow in real processes: killed, interrupted and competing. All offline."""

import signal
import subprocess
import sys
from pathlib import Path

import pytest

import requirements_step_worker
from agentic_sdlc.domain.models import RunStatus, StageStatus
from requirements_step_helpers import StepWorld
from requirements_step_worker import KILLED_AT
from test_workflow_processes import finish, line
from workspace_helpers import run_folders

WORKER = Path(requirements_step_worker.__file__)
ALLOWANCE = 100_000
USED = 1_460  # reported for each request
RESERVED = 8_011


@pytest.fixture
def world(tmp_path: Path) -> StepWorld:
    return StepWorld(tmp_path)


def launch(world: StepWorld, command: str, point: str = "") -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, str(WORKER), str(world.root), command, point],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def paid(world: StepWorld) -> int:
    log = world.root / "paid.txt"
    return len(log.read_text().splitlines()) if log.exists() else 0


def check_succeeded(world: StepWorld) -> None:
    detail = world.detail()
    assert (detail.run.status, len(detail.artifacts)) == (RunStatus.SUCCEEDED, 1)
    # Whatever happened, no request is missing from the charges.
    assert sum(attempt.charged_tokens or 0 for attempt in world.attempts) >= paid(world) * USED


@pytest.mark.parametrize("point", KILLED_AT)
def test_a_killed_process_is_recovered_without_hiding_or_repeating_more_than_needed(
    world: StepWorld, point: str
) -> None:
    code, (world.run_id,) = finish(launch(world, "start", point))
    assert code == -signal.SIGKILL
    first = world.attempts[0]
    finished = first.status is StageStatus.SUCCEEDED
    before = paid(world)
    left = [folder.name for folder in run_folders(world.root)]

    assert finish(launch(world, world.run_id)) == (0, ["succeeded"])
    check_succeeded(world)
    assert paid(world) - before == (0 if finished else 2)
    if finished:
        assert world.charges() == [(2 * USED, "measured")]
        # The finished run is only returned, so its folder is left to the cleanup by age.
        assert [folder.name for folder in run_folders(world.root)] == left
    else:
        assert world.charges() == [(ALLOWANCE, "conservative"), (2 * USED, "measured")]
        assert run_folders(world.root) == []


def test_ctrl_c_in_a_paid_request_saves_what_is_known(world: StepWorld) -> None:
    process = launch(world, "start", "wait:paid:2:before")
    world.run_id = line(process)
    assert line(process) == "waiting"
    process.send_signal(signal.SIGINT)
    assert finish(process) == (0, ["interrupted"])
    assert world.charges() == [(USED + RESERVED, "conservative")]
    assert world.detail().run.status is RunStatus.PAUSED
    assert run_folders(world.root) == []
    assert finish(launch(world, world.run_id)) == (0, ["succeeded"])
    check_succeeded(world)


def test_a_competing_resume_sends_nothing_and_deletes_nothing(world: StepWorld) -> None:
    process = launch(world, "start", "wait:paid:2:before")
    world.run_id = line(process)
    assert line(process) == "waiting"
    folders = run_folders(world.root)
    others = [launch(world, world.run_id) for _ in range(3)]
    assert [finish(other) for other in others] == [(0, ["locked"])] * 3
    assert (paid(world), run_folders(world.root), len(folders)) == (2, folders, 1)
    assert process.stdin is not None
    process.stdin.write("\n")
    process.stdin.flush()
    assert finish(process) == (0, ["succeeded"])
    assert (paid(world), world.charges()) == (2, [(2 * USED, "measured")])


def test_several_resumes_after_a_crash_repeat_the_work_only_once(world: StepWorld) -> None:
    _, (world.run_id,) = finish(launch(world, "start", "paid:2:after"))
    others = [launch(world, world.run_id) for _ in range(4)]
    results = [finish(other)[1][0] for other in others]
    assert set(results) <= {"succeeded", "locked"}
    if "succeeded" not in results:
        pytest.fail("one of them must get the lock")
    check_succeeded(world)
    assert (paid(world), len(world.attempts)) == (4, 2)
    assert run_folders(world.root) == []
