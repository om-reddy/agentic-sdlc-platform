"""Errors raised by agents themselves, as opposed to the LLM errors in ``agentic_sdlc.llm.errors``.

An agent passes every ``LLMError`` through unchanged. It raises the errors defined here only
for problems it detects before any LLM request is sent.
"""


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
