"""A separate process that runs a workflow with fake steps, for ``test_workflow_processes.py``.

Usage: ``python workflow_worker.py DATABASE COMMAND [POINT]``

``COMMAND`` is ``start`` or the ID of a run to resume. At ``POINT``, such as ``complete:2:after``,
the process does something special: it kills itself, or, for ``wait:...``, it prints ``waiting`` and
continues when it gets a line. Every execution of a step is added to ``executed.txt`` next to the
database, so that they can be counted over several processes.
"""

import os
import signal
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agentic_sdlc.domain.models import Stage
from agentic_sdlc.orchestration.engine import WorkflowEngine
from agentic_sdlc.orchestration.run_lock import RunLockedError
from agentic_sdlc.orchestration.step import StepContext, StepOutput, StepRun
from agentic_sdlc.storage.run_store import RunStore
from workflow_helpers import STAGES, WORKFLOW, FakeStep, make_request

KILLED_AT = [
    "create:1:before", "create:1:after",
    "start:1:before", "start:1:after", "start:2:after",
    "prepare:1:before", "execute:1:before", "execute:1:after", "execute:3:after",
    "usage:1:before",
    "complete:1:before", "complete:1:after", "complete:2:after", "complete:3:after",
    "clean_up:1:before",
]  # fmt: skip


class Points:
    """Counts what happens in this process, and acts when the chosen point is reached."""

    def __init__(self, chosen: str) -> None:
        self._waits = chosen.startswith("wait:")
        self._chosen = chosen.removeprefix("wait:")
        self._counts: Counter[str] = Counter()

    def around[T](self, name: str, action: Callable[[], T]) -> T:
        self._counts[name] += 1
        self._reach(f"{name}:{self._counts[name]}:before")
        result = action()
        self._reach(f"{name}:{self._counts[name]}:after")
        return result

    def _reach(self, point: str) -> None:
        if point != self._chosen:
            return
        if self._waits:
            print("waiting", flush=True)
            sys.stdin.readline()
        else:
            os.kill(os.getpid(), signal.SIGKILL)


class WorkerStore(RunStore):
    def __init__(self, path: Path, points: Points) -> None:
        super().__init__(path)
        self._points = points

    def create_run(self, new: Any) -> Any:
        real = super().create_run
        return self._points.around("create", lambda: real(new))

    def start_attempt(self, new: Any) -> Any:
        real = super().start_attempt
        return self._points.around("start", lambda: real(new))

    def stop_attempt(self, stop: Any) -> Any:
        real = super().stop_attempt
        return self._points.around("stop", lambda: real(stop))

    def complete_attempt(self, done: Any) -> Any:
        real = super().complete_attempt
        return self._points.around("complete", lambda: real(done))


class WorkerStep(FakeStep):
    def __init__(self, stage: Stage, points: Points, log: Path) -> None:
        super().__init__(stage)
        self._points = points
        self._log = log

    def prepare(self, context: StepContext) -> StepRun:
        real = super().prepare
        return self._points.around("prepare", lambda: real(context))

    def execute(self) -> StepOutput:
        with self._log.open("a", encoding="utf-8") as file:
            file.write(f"{self.stage}\n")
        return self._points.around("execute", super().execute)

    def usage(self) -> Any:
        return self._points.around("usage", super().usage)

    def clean_up(self, workspace_id: str) -> None:
        real = super().clean_up
        self._points.around("clean_up", lambda: real(workspace_id))


def main(database: str, command: str, point: str = "") -> None:
    # A shell lets its background jobs ignore Ctrl+C, and child processes inherit that. The tests
    # must give the same result there.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    path, points = Path(database), Points(point)
    steps = {stage: WorkerStep(stage, points, path.parent / "executed.txt") for stage in STAGES}
    engine = WorkflowEngine(WorkerStore(path, points), WORKFLOW, steps)
    try:
        if command == "start":
            request = make_request(max_attempts_per_step=20, token_budget=2_000_000)
            outcome = engine.start(request, announce=lambda run_id: print(run_id, flush=True))
        else:
            outcome = engine.resume(command)
    except RunLockedError:
        print("locked", flush=True)
    except KeyboardInterrupt:
        print("interrupted", flush=True)
    else:
        print(outcome.run.status.value, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
