"""Provider-neutral request and response models for one LLM request (ADR-0008).

These models describe what an agent asks for and what it gets back, without any provider's
types. A provider adapter (for example the Anthropic adapter, added in a later step) maps
them to and from its own API.

Conventions, shared with the domain models:
- Models are immutable (``frozen``) and reject unknown fields (``extra="forbid"``).
- Every limit is validated when a model is created, so an invalid request can never reach a
  provider and an invalid response can never reach an agent.
"""

from enum import StrEnum
from typing import Annotated, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

MAX_OUTPUT_TOKENS = 16_000
"""Project ceiling for ``max_tokens`` (ADR-0008). The 8,000 default belongs to the settings."""

MAX_SYSTEM_CHARS = 20_000
"""Sanity limit for the system prompt. Cost is bounded by the agent's own input limits."""

MAX_MESSAGE_CHARS = 100_000
"""Sanity limit for the text of one message."""

MAX_MESSAGES = 50
"""Sanity limit for the number of messages in one request."""

MAX_MODEL_ID_CHARS = 100


def _not_blank(value: str) -> str:
    # Whitespace is kept as written (it can matter in prompts); only all-blank text is rejected.
    if not value.strip():
        raise ValueError("must not be empty or only whitespace")
    return value


def _no_whitespace(value: str) -> str:
    if any(character.isspace() for character in value):
        raise ValueError("must not contain whitespace")
    return value


ModelId = Annotated[
    str,
    Field(min_length=1, max_length=MAX_MODEL_ID_CHARS),
    AfterValidator(_no_whitespace),
]
SystemText = Annotated[str, Field(max_length=MAX_SYSTEM_CHARS), AfterValidator(_not_blank)]
MessageText = Annotated[str, Field(max_length=MAX_MESSAGE_CHARS), AfterValidator(_not_blank)]
ResponseText = Annotated[str, AfterValidator(_not_blank)]
TokenCount = Annotated[int, Field(ge=0)]


class _LLMModel(BaseModel):
    """Base class for the LLM models: immutable and strict about unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class ReasoningEffort(StrEnum):
    """How much reasoning the caller asks for, from least to most.

    A provider-neutral preference, not a guarantee: models differ in which levels they
    accept, and some accept none. A provider adapter sends a level only to models it has
    verified to support that level, and omits it otherwise (ADR-0008).
    """

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"


class MessageRole(StrEnum):
    """Who wrote a message in the conversation."""

    USER = "user"
    ASSISTANT = "assistant"


class StopReason(StrEnum):
    """Why the model stopped writing."""

    END_TURN = "end_turn"  # finished normally
    STOP_SEQUENCE = "stop_sequence"  # reached a caller-defined stop sequence
    MAX_TOKENS = "max_tokens"  # cut off by max_tokens: raised as LLMOutputTruncatedError
    REFUSAL = "refusal"  # declined by a safety classifier: raised as LLMRefusalError


USABLE_STOP_REASONS: frozenset[StopReason] = frozenset(
    {StopReason.END_TURN, StopReason.STOP_SEQUENCE}
)
"""Stop reasons that produce a usable response; the others are reported as errors."""


class LLMMessage(_LLMModel):
    """One message in the conversation sent to the model."""

    role: MessageRole
    content: MessageText


class LLMRequest(_LLMModel):
    """One logical request to a model: a system prompt and a conversation.

    The conversation must start with a user message, alternate between user and assistant,
    and end with a user message. Ending with an assistant message ("prefill") is rejected
    because current models refuse it, and catching it here avoids a wasted network call.
    """

    model: ModelId
    system: SystemText
    messages: tuple[LLMMessage, ...] = Field(min_length=1, max_length=MAX_MESSAGES)
    max_tokens: int = Field(ge=1, le=MAX_OUTPUT_TOKENS)
    effort: ReasoningEffort | None = None  # None: use the provider's default

    @model_validator(mode="after")
    def _check_role_order(self) -> Self:
        if self.messages[0].role is not MessageRole.USER:
            raise ValueError("the first message must come from the user")
        for previous, current in zip(self.messages, self.messages[1:], strict=False):
            if previous.role is current.role:
                raise ValueError("messages must alternate between user and assistant")
        if self.messages[-1].role is not MessageRole.USER:
            raise ValueError("the last message must come from the user")
        return self


class TokenUsage(_LLMModel):
    """Tokens counted by the provider for one logical request."""

    input_tokens: TokenCount
    output_tokens: TokenCount  # includes any reasoning ("thinking") tokens
    cache_read_input_tokens: TokenCount = 0
    cache_creation_input_tokens: TokenCount = 0

    @property
    def total_tokens(self) -> int:
        """All tokens counted for the request: input, output and both cache counts."""
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_input_tokens
            + self.cache_creation_input_tokens
        )


class LLMResponse(_LLMModel):
    """A usable answer from the model.

    Only normal completions are responses. A refusal or a truncated answer is raised as an
    error instead (see ``errors.py``), so callers never use partial or declined output by
    mistake.
    """

    text: ResponseText  # kept exactly as the model wrote it; only all-blank text is rejected
    model: ModelId
    stop_reason: StopReason
    usage: TokenUsage
    request_id: str | None = None  # the provider's request ID, for logs and support

    @model_validator(mode="after")
    def _check_stop_reason(self) -> Self:
        if self.stop_reason not in USABLE_STOP_REASONS:
            raise ValueError(
                f"stop reason {self.stop_reason.value!r} must be raised as an error, "
                "not returned as a response"
            )
        return self
