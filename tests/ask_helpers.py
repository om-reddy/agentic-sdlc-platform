"""Helpers for tests that run the whole ``ask`` command offline, with a scripted model."""

import json
import shutil
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from agentic_sdlc.llm.errors import LLMError
from agentic_sdlc.llm.fake import FakeLLMClient
from agentic_sdlc.llm.models import (
    AssistantTurn,
    LLMRequest,
    LLMResponse,
    OpaqueProviderContent,
    StopReason,
    TokenUsage,
    ToolCall,
)
from agentic_sdlc.llm.settings import AnthropicSettings

IDEA = "Acme Bookstore needs a wishlist feature"
USAGE = TokenUsage(
    input_tokens=812, output_tokens=640, cache_read_input_tokens=5, cache_creation_input_tokens=3
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def requirements(**overrides: Any) -> dict[str, Any]:
    """A valid answer about a wishlist, as plain data."""
    values: dict[str, Any] = {
        "summary": "Signed-in customers can save books to a wishlist and find them again.",
        "assumptions": [{"text": "A wishlist belongs to one account.", "label": "A1"}],
        "user_stories": [
            {
                "label": "US1",
                "user_type": "signed-in customer",
                "capability": "to save a book for later",
                "benefit": "I can find it again",
                "acceptance_criteria": [
                    {
                        "given": "a signed-in customer is on a book's page",
                        "when": "they save the book",
                        "then": "the book appears on their wishlist",
                        "assumption_labels": ["A1"],
                    }
                ],
            }
        ],
        "open_questions": ["What happens when a saved book is discontinued?"],
    }
    return values | overrides


ANSWER = json.dumps(requirements())
INVALID_ANSWER = json.dumps(requirements(user_stories=[], open_questions=[], assumptions=[]))
"""Well-formed, but breaks a rule: without stories, there must be an open question."""


def answer(text: str = ANSWER, **overrides: Any) -> LLMResponse:
    """A final answer from the scripted model."""
    if "turn" not in overrides:
        provider_content = OpaqueProviderContent(provider="fake", payload="[]")
        overrides["turn"] = AssistantTurn(text=text, provider_content=provider_content)
    values: dict[str, Any] = {
        "text": text,
        "model": "claude-haiku-5-5",
        "stop_reason": StopReason.END_TURN,
        "usage": USAGE,
        "request_id": "req_answer",
    }
    return LLMResponse(**(values | overrides))


def tool_calls(*calls: tuple[str, dict[str, Any]], **overrides: Any) -> LLMResponse:
    """An answer that asks for tools, such as ``("read_file", {"path": "README.md"})``."""
    turn = AssistantTurn(
        text="",
        tool_calls=tuple(
            ToolCall(call_id=f"call_{number}", name=name, arguments=json.dumps(arguments))
            for number, (name, arguments) in enumerate(calls)
        ),
        provider_content=OpaqueProviderContent(provider="fake", payload=json.dumps(len(calls))),
    )
    return answer(
        "",
        **({"stop_reason": StopReason.TOOL_USE, "request_id": "req_tools", "turn": turn})
        | overrides,
    )


def read(*paths: str) -> LLMResponse:
    return tool_calls(*(("read_file", {"path": path}) for path in paths))


class ClosableFake:
    """Wraps ``FakeLLMClient`` with the ``close()`` the CLI calls, and records it."""

    def __init__(
        self, fake: FakeLLMClient, before_complete: Callable[[int], None] | None = None
    ) -> None:
        self.fake = fake
        self.closed = False
        self._before_complete = before_complete

    def complete(self, request: LLMRequest) -> LLMResponse:
        if self._before_complete is not None:
            self._before_complete(len(self.fake.requests) + 1)
        return self.fake.complete(request)

    def count_input_tokens(self, request: LLMRequest) -> int:
        return self.fake.count_input_tokens(request)

    def close(self) -> None:
        self.closed = True


class Factory:
    """A ``client_factory`` that returns one ``ClosableFake`` and records the settings.

    ``before_complete`` runs before each completion, with the request's number. Tests use it to
    look at the workspace, or to interfere, while the run is active.
    """

    def __init__(
        self,
        *outcomes: LLMResponse | LLMError,
        counts: Iterable[int | LLMError] | None = None,
        before_complete: Callable[[int], None] | None = None,
    ) -> None:
        self.client = ClosableFake(FakeLLMClient(outcomes, token_counts=counts), before_complete)
        self.settings: list[AnthropicSettings] = []

    def __call__(self, settings: AnthropicSettings) -> ClosableFake:
        self.settings.append(settings)
        return self.client

    @property
    def requests(self) -> tuple[LLMRequest, ...]:
        return self.client.fake.requests


class Result:
    """What one command printed, logged and returned."""

    def __init__(self, code: int, out: str, err: str) -> None:
        self.code, self.out, self.err = code, out, err

    @property
    def records(self) -> list[dict[str, Any]]:
        """Every JSON log line on stderr."""
        return [json.loads(line) for line in self.err.splitlines() if line.startswith("{")]

    def events(self, name: str) -> list[dict[str, Any]]:
        return [record for record in self.records if record["event"] == name]

    @property
    def record(self) -> dict[str, Any]:
        """The final record. There must be exactly one, and it must come last."""
        (record,) = self.events("agent_run")
        assert self.records[-1] == record
        return record

    @property
    def messages(self) -> str:
        """stderr without the JSON lines."""
        lines = [line for line in self.err.splitlines() if not line.startswith("{")]
        return "\n".join(lines)


def copy_sample_project(root: Path) -> Path:
    """Copy the repository's real sample project below a temporary root; return the copy."""
    target = root / "examples" / "acme-bookstore"
    shutil.copytree(PROJECT_ROOT / "examples" / "acme-bookstore", target)
    return target
