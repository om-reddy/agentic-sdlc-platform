"""A deterministic, offline ``LLMClient`` for tests (ADR-0008).

``FakeLLMClient`` replays a script of outcomes: each call to ``complete`` records the request
and returns the next scripted response or raises the next scripted error. It never uses the
network, a clock or randomness, so tests give the same result on every run.
"""

from collections import deque
from collections.abc import Iterable
from typing import Self

from agentic_sdlc.llm.errors import LLMError
from agentic_sdlc.llm.models import LLMRequest, LLMResponse, StopReason, TokenUsage

FAKE_MODEL = "fake-model"
FAKE_USAGE = TokenUsage(input_tokens=10, output_tokens=20)


class UnexpectedLLMCallError(AssertionError):
    """A test made more requests than it scripted.

    Deliberately not an ``LLMError``: code under test that handles ``LLMError`` cannot catch
    it, so an unplanned extra request always fails the test.
    """


class FakeLLMClient:
    """An ``LLMClient`` that replays scripted responses and errors, in order."""

    def __init__(self, outcomes: Iterable[LLMResponse | LLMError] = ()) -> None:
        self._outcomes: deque[LLMResponse | LLMError] = deque(outcomes)
        self._requests: list[LLMRequest] = []

    @classmethod
    def replying(cls, *texts: str, model: str = FAKE_MODEL) -> Self:
        """A fake that answers each request with the next text, with fixed token usage."""
        return cls(
            LLMResponse(text=text, model=model, stop_reason=StopReason.END_TURN, usage=FAKE_USAGE)
            for text in texts
        )

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Record the request, then return or raise the next scripted outcome."""
        self._requests.append(request)
        if not self._outcomes:
            raise UnexpectedLLMCallError(
                f"FakeLLMClient received request {len(self._requests)}, "
                "but no more outcomes were scripted"
            )
        outcome = self._outcomes.popleft()
        if isinstance(outcome, LLMError):
            raise outcome
        return outcome

    @property
    def requests(self) -> tuple[LLMRequest, ...]:
        """Every request received so far, in order."""
        return tuple(self._requests)

    @property
    def remaining(self) -> int:
        """How many scripted outcomes have not been used yet."""
        return len(self._outcomes)
