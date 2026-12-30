"""The real requirements step, engine and database, with a scripted model. Everything is offline."""

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from agentic_sdlc.agents import ModelOptions, RunEvent, RunLimits
from agentic_sdlc.domain.models import RunDetail, Stage, StageExecution
from agentic_sdlc.llm.errors import LLMError
from agentic_sdlc.llm.fake import FakeLLMClient
from agentic_sdlc.llm.models import LLMRequest, LLMResponse
from agentic_sdlc.orchestration.definition import REQUIREMENTS_WORKFLOW
from agentic_sdlc.orchestration.engine import RunOutcome, WorkflowEngine
from agentic_sdlc.orchestration.steps.requirements import RequirementsStep
from agentic_sdlc.storage.run_store import RunStore
from agentic_sdlc.workspace import WorkspaceManager
from ask_helpers import IDEA, copy_sample_project
from workflow_helpers import create_live_database, make_request

MODEL = ModelOptions(model="claude-haiku-5-5", max_tokens=8_000)


class ScriptedClient(FakeLLMClient):
    """A fake client that can also raise Ctrl+C, and calls ``during`` before each answer."""

    def __init__(
        self,
        outcomes: Iterable[LLMResponse | LLMError | KeyboardInterrupt],
        counts: Iterable[int | LLMError] | None = None,
    ) -> None:
        self.script = list(outcomes)
        super().__init__([o for o in self.script if not isinstance(o, KeyboardInterrupt)],
                         token_counts=counts)  # fmt: skip
        self.during: Callable[[], None] = lambda: None
        self.paid = 0

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.paid += 1
        self.during()
        if self.script and isinstance(self.script.pop(0), KeyboardInterrupt):
            raise KeyboardInterrupt
        return super().complete(request)


class StepWorld:
    """A project with a live database. Each command gets a new store, engine, step and client."""

    def __init__(self, root: Path) -> None:
        self.root = root
        copy_sample_project(root)
        self.path = create_live_database(root / "data")
        self.run_id = ""
        self.events: list[RunEvent] = []
        self.observer: Callable[[RunEvent], None] = self.events.append
        self.limits = RunLimits()
        self.model = MODEL
        self.during: Callable[[], None] = lambda: None  # called in each paid request
        self.client = ScriptedClient([])
        self.store = RunStore(self.path)
        self.workspaces = WorkspaceManager(root)

    def step(self) -> RequirementsStep:
        self.client.during = self.during
        return RequirementsStep(
            self.client, self.model, self.workspaces, limits=self.limits, observer=self.observer
        )

    def engine(self) -> WorkflowEngine:
        steps = {Stage.REQUIREMENTS: self.step()}
        return WorkflowEngine(self.store, REQUIREMENTS_WORKFLOW, steps)

    def start(self, *outcomes: Any, counts: Any = None, **request: Any) -> RunOutcome:
        def announce(run_id: str) -> None:
            self.run_id = run_id

        self.client = ScriptedClient(outcomes, counts)
        return self.engine().start(make_request(**{"summary": IDEA, **request}), announce=announce)

    def resume(self, *outcomes: Any, counts: Any = None) -> RunOutcome:
        self.client = ScriptedClient(outcomes, counts)
        self.store = RunStore(self.path)
        return self.engine().resume(self.run_id)

    def detail(self) -> RunDetail:
        detail = RunStore(self.path).get_run(self.run_id)
        assert detail is not None
        return detail

    @property
    def attempts(self) -> list[StageExecution]:
        return [a for a in self.detail().stages if a.stage is Stage.REQUIREMENTS]

    def charges(self) -> list[tuple[int | None, str]]:
        return [(a.charged_tokens, str(a.charge_basis)) for a in self.attempts]
