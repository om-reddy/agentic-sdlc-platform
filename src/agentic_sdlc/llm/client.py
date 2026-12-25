"""The provider-neutral LLM client interface (ADR-0008, ADR-0009)."""

from typing import Protocol

from agentic_sdlc.llm.models import LLMRequest, LLMResponse


class LLMClient(Protocol):
    """Anything that can send one LLM request and return a usable response.

    This is a structural interface: a class satisfies it by having matching methods, without
    inheriting from it or declaring it. mypy checks the match wherever an object is used as an
    ``LLMClient``. Implementations: ``FakeLLMClient`` for tests and ``AnthropicClient``.

    Clients keep no conversation state: each request carries the whole conversation.
    """

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Send one logical request and return the model's usable answer.

        One logical request may cause more than one HTTP attempt when the provider client
        retries; implementations add no retries of their own.

        Raises:
            LLMError: a subclass from ``agentic_sdlc.llm.errors`` for every failure,
                including refusals and truncated answers. No provider exception escapes.
        """
        ...

    def count_input_tokens(self, request: LLMRequest) -> int:
        """Estimate the input tokens that ``complete`` would use for the same request.

        Generates nothing. The provider's own count, in ``LLMResponse.usage``, may differ.

        Raises:
            LLMError: as for ``complete``.
        """
        ...
