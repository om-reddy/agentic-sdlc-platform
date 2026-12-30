"""A separate process that runs the requirements workflow with a scripted model, offline.

Usage: ``python requirements_step_worker.py ROOT COMMAND [POINT]``

As ``workflow_worker.py``, but with the real step, agent, tools and workspace. Each paid request is
added to ``paid.txt`` when it would leave the computer, so that they can be counted over several
processes. The model first reads a file and then answers, so a complete attempt has two requests.
"""

import signal
import sys
from pathlib import Path
from typing import Any

from agentic_sdlc.domain.models import Stage
from agentic_sdlc.llm.fake import FakeLLMClient
from agentic_sdlc.llm.models import LLMRequest, LLMResponse
from agentic_sdlc.orchestration.definition import REQUIREMENTS_WORKFLOW
from agentic_sdlc.orchestration.engine import WorkflowEngine
from agentic_sdlc.orchestration.run_lock import RunLockedError
from agentic_sdlc.orchestration.steps.requirements import RequirementsStep
from agentic_sdlc.workspace import WorkspaceManager
from ask_helpers import IDEA, answer, read
from requirements_step_helpers import MODEL
from workflow_helpers import make_request
from workflow_worker import Points, WorkerStore

KILLED_AT = [
    "start:1:after",
    "folder:1:before", "folder:1:after",
    "count:1:before", "count:2:after",
    "paid:1:before", "paid:1:after", "paid:2:before", "paid:2:after",
    "complete:1:before", "complete:1:after",
    "clean_up:1:before", "clean_up:1:after",
]  # fmt: skip


class WorkerClient(FakeLLMClient):
    def __init__(self, points: Points, log: Path) -> None:
        super().__init__([read("README.md"), answer()])
        self._points = points
        self._log = log

    def count_input_tokens(self, request: LLMRequest) -> int:
        real = super().count_input_tokens
        return self._points.around("count", lambda: real(request))

    def complete(self, request: LLMRequest) -> LLMResponse:
        with self._log.open("a", encoding="utf-8") as file:
            file.write("paid\n")
        real = super().complete
        return self._points.around("paid", lambda: real(request))


class WorkerManager(WorkspaceManager):
    def __init__(self, root: Path, points: Points) -> None:
        super().__init__(root)
        self._points = points

    def _prepare(self, *arguments: Any) -> Any:  # the folder exists, but has no project yet
        real = super()._prepare
        return self._points.around("folder", lambda: real(*arguments))


class WorkerStep(RequirementsStep):
    points: Points

    def clean_up(self, workspace_id: str) -> None:
        real = super().clean_up
        self.points.around("clean_up", lambda: real(workspace_id))


def main(root_path: str, command: str, point: str = "") -> None:
    signal.signal(signal.SIGINT, signal.default_int_handler)  # see workflow_worker.py
    root, points = Path(root_path), Points(point)
    step = WorkerStep(WorkerClient(points, root / "paid.txt"), MODEL, WorkerManager(root, points))
    step.points = points
    store = WorkerStore(root / "data" / "live.sqlite3", points)
    engine = WorkflowEngine(store, REQUIREMENTS_WORKFLOW, {Stage.REQUIREMENTS: step})
    try:
        if command == "start":
            request = make_request(summary=IDEA, max_attempts_per_step=9, token_budget=2_000_000)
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
