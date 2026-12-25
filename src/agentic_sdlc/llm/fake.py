"""A deterministic, offline ``LLMClient`` for tests (ADR-0008, ADR-0009).

``FakeLLMClient`` replays a script of outcomes: each call to ``complete`` records the request
and returns the next scripted response or raises the next scripted error. Token counts work the
same way, with their own script and record. It never uses the network, a clock or randomness, so
tests give the same result on every run.

The fake doesn't compare a script with the request: a scripted tool call is returned even if the
request offers no tools. Rejecting that is the adapter's job, and tested there.
"""

import json
from collections import deque
from collections.abc import Iterable
from typing import Self

from agentic_sdlc.llm.errors import LLMError
from agentic_sdlc.llm.models import (
    AssistantTurn,
    LLMRequest,
    LLMResponse,
    OpaqueProviderContent,
    StopReason,
    TokenUsage,
    ToolCall,
)

FAKE_MODEL = "fake-model"
FAKE_USAGE = TokenUsage(input_tokens=10, output_tokens=20)
FAKE_INPUT_TOKENS = 10
"""The count returned when a test scripts no token counts."""


class UnexpectedLLMCallError(AssertionError):
    """A test made more requests than it scripted.

    Deliberately not an ``LLMError``: code under test that handles ``LLMError`` cannot catch
    it, so an unplanned extra request always fails the test.
    """


def _fake_response(
    text: str, tool_calls: tuple[ToolCall, ...], model: str, stop_reason: StopReason
) -> LLMResponse:
    payload = json.dumps([text, *(call.call_id for call in tool_calls)])
    turn = AssistantTurn(
        text=text,
        tool_calls=tool_calls,
        provider_content=OpaqueProviderContent(provider="fake", payload=payload),
    )
    return LLMResponse(text=text, model=model, stop_reason=stop_reason, usage=FAKE_USAGE, turn=turn)


def fake_tool_use(*tool_calls: ToolCall, text: str = "", model: str = FAKE_MODEL) -> LLMResponse:
    """A scripted response in which the model asks for tools, with fixed token usage."""
    return _fake_response(text, tool_calls, model, StopReason.TOOL_USE)


class FakeLLMClient:
    """An ``LLMClient`` that replays scripted responses, token counts and errors, in order."""

    def __init__(
        self,
        outcomes: Iterable[LLMResponse | LLMError] = (),
        *,
        token_counts: Iterable[int | LLMError] | None = None,
    ) -> None:
        """Set the script. Without ``token_counts``, every count is ``FAKE_INPUT_TOKENS``."""
        self._outcomes: deque[LLMResponse | LLMError] = deque(outcomes)
        self._requests: list[LLMRequest] = []
        self._token_counts = None if token_counts is None else deque(token_counts)
        self._count_requests: list[LLMRequest] = []

    @classmethod
    def replying(cls, *texts: str, model: str = FAKE_MODEL) -> Self:
        """A fake that answers each request with the next text, with fixed token usage."""
        return cls(_fake_response(text, (), model, StopReason.END_TURN) for text in texts)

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

    def count_input_tokens(self, request: LLMRequest) -> int:
        """Record the request, then return or raise the next scripted count."""
        self._count_requests.append(request)
        if self._token_counts is None:
            return FAKE_INPUT_TOKENS
        if not self._token_counts:
            raise UnexpectedLLMCallError(
                f"FakeLLMClient received token-count request {len(self._count_requests)}, "
                "but no more counts were scripted"
            )
        count = self._token_counts.popleft()
        if isinstance(count, LLMError):
            raise count
        return count

    @property
    def requests(self) -> tuple[LLMRequest, ...]:
        """Every ``complete`` request received so far, in order."""
        return tuple(self._requests)

    @property
    def count_requests(self) -> tuple[LLMRequest, ...]:
        """Every ``count_input_tokens`` request received so far, in order."""
        return tuple(self._count_requests)

    @property
    def remaining(self) -> int:
        """How many scripted outcomes have not been used yet."""
        return len(self._outcomes)
