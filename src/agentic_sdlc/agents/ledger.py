"""``TokenLedger``: what one agent run has used, and what it may have used (ADR-0011, section 7).

The caller can create the ledger and keep it. It can then read the numbers however the run ends:
with an answer, an error or Ctrl+C. The ledger holds only numbers, never text.

**Our budget, not a bill.** The ledger counts tokens to enforce a budget of this application. The
provider's bill can differ in both directions:

- A reservation is an estimate. A request whose usage never arrives can have used more.
- A request that failed may not have been billed at all, but its reservation still counts.
- Cache reads count like other tokens although they cost less.
"""

from dataclasses import dataclass

from pydantic import ValidationError

from agentic_sdlc.llm.models import TokenUsage

INPUT_MARGIN_PERCENT = 10
"""Added to every estimate of a request's input.

The provider says that actual input can differ from its count by a small amount, but not by how
much. This is our own choice, not a promise that the actual input stays below it.
"""


def with_input_margin(estimated_input_tokens: int) -> int:
    """The input to plan for: the estimate plus the safety margin, rounded up."""
    margin = -(-estimated_input_tokens * INPUT_MARGIN_PERCENT // 100)  # "-(-a // b)" rounds up
    return estimated_input_tokens + margin


class LedgerError(Exception):
    """The ledger was used in the wrong order. This is a programming error and ends the run."""


@dataclass(frozen=True)
class LedgerState:
    """The numbers at one moment. They always belong together."""

    usage: TokenUsage  # reported by the provider, over all requests
    open_reserved_tokens: int  # reserved for a request whose usage isn't known

    @property
    def committed_tokens(self) -> int:
        """What counts against the budget."""
        return self.usage.total_tokens + self.open_reserved_tokens


_NOTHING = LedgerState(TokenUsage(input_tokens=0, output_tokens=0), 0)


class TokenLedger:
    """Counts the tokens of one run: reserve before a paid request, settle after it.

    Ctrl+C can arrive between any two operations. Every change therefore builds the new state
    first and then replaces the old one with a single assignment, so that a reader sees the
    state before a change or after it, but never a mixture.
    """

    def __init__(self) -> None:
        self._state = _NOTHING

    @property
    def state(self) -> LedgerState:
        """The current numbers. Read it once if several of them must fit together."""
        return self._state

    @property
    def is_unused(self) -> bool:
        """Whether no paid request was ever reserved, which proves that none was sent."""
        return self._state == _NOTHING

    def reserve(self, tokens: int) -> None:
        """Count the most that the next request is expected to use. Call this before sending it.

        Raises:
            LedgerError: the amount isn't positive, or the last request isn't settled.
        """
        if type(tokens) is not int or tokens <= 0:
            raise LedgerError("a reservation must be a positive whole number")
        if self._state.open_reserved_tokens:
            raise LedgerError("the last request has no known usage")
        self._state = LedgerState(self._state.usage, tokens)

    def settle(self, usage: TokenUsage | None) -> bool:
        """Replace the open reservation with the reported usage, however high it is.

        Returns False if the report can't be a measurement: it is missing, malformed, or without
        any input, which every request has. The reservation then stays open, and is raised if the
        report shows more.

        Raises:
            LedgerError: nothing is reserved.
        """
        state = self._state
        if not state.open_reserved_tokens:
            raise LedgerError("there is no reservation to settle")
        reported = _checked(usage)
        if reported is None:
            return False
        if reported.total_tokens == reported.output_tokens:
            if reported.output_tokens > state.open_reserved_tokens:
                self._state = LedgerState(state.usage, reported.output_tokens)
            return False
        self._state = LedgerState(_sum(state.usage, reported), 0)
        return True


def _checked(usage: object) -> TokenUsage | None:
    """The usage, validated again: ``model_construct`` and ``model_copy`` can skip that."""
    if not isinstance(usage, TokenUsage):
        return None
    try:
        return TokenUsage.model_validate(dict(usage))
    except ValidationError:
        return None


def _sum(first: TokenUsage, second: TokenUsage) -> TokenUsage:
    return TokenUsage(
        input_tokens=first.input_tokens + second.input_tokens,
        output_tokens=first.output_tokens + second.output_tokens,
        cache_read_input_tokens=first.cache_read_input_tokens + second.cache_read_input_tokens,
        cache_creation_input_tokens=(
            first.cache_creation_input_tokens + second.cache_creation_input_tokens
        ),
    )
