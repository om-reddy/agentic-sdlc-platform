"""Errors raised by agents themselves, as opposed to the LLM errors in ``agentic_sdlc.llm.errors``.

An agent passes every ``LLMError`` through unchanged. ``AgentInputError`` means that nothing was
sent. ``AgentLimitError`` and ``AgentOutputError`` end a bounded run (ADR-0009).

All messages are fixed text, never built from input or model output.
"""

from enum import StrEnum


class AgentInputError(Exception):
    """The input given to an agent cannot be used; detected before any LLM request is sent.

    Deliberately neither an ``LLMError`` (nothing reached a model) nor a ``ValueError``
    (Pydantic's ``ValidationError`` is one, and callers must be able to tell them apart).

    The message is fixed text, never built from the input, so the user's input cannot
    leak into logs or error output. The constructor therefore takes no arguments. A
    specialized agent that needs a more specific message defines a subclass that overrides
    ``default_message``.
    """

    default_message = "The input for this agent is not valid."

    def __init__(self) -> None:
        super().__init__(self.default_message)
        self.message = self.default_message


class RunLimit(StrEnum):
    """Which limit ended a bounded run. Safe to log."""

    MODEL_REQUESTS = "model_requests"
    TOOL_CALLS = "tool_calls"
    TOOL_RESULTS = "tool_results"
    BLOCKED_PATHS = "blocked_paths"
    TIME = "time"
    TOKENS = "tokens"


class AgentLimitError(Exception):
    """A bounded run reached one of its limits. ``limit`` says which one."""

    def __init__(self, limit: RunLimit) -> None:
        super().__init__("The run was stopped because it reached one of its limits.")
        self.limit = limit


class AgentOutputError(Exception):
    """The model's answer was still invalid after its one correction."""

    def __init__(self) -> None:
        super().__init__("The model did not give a valid answer.")
