"""Data models shared by all agents: the model options an agent uses and the result it returns.

Agents work only with these models and the provider-neutral ``agentic_sdlc.llm`` models
(ADR-0008), never with a provider's types. Validation reuses the LLM models' own types and
limits, so an agent accepts exactly what an ``LLMRequest`` accepts and returns only what a
usable ``LLMResponse`` contains.

Conventions, shared with the LLM and domain models:
- Models are immutable (``frozen``) and reject unknown fields (``extra="forbid"``).
- Every limit is validated when a model is created.
"""

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentic_sdlc.domain.models import AgentRole
from agentic_sdlc.llm.models import (
    MAX_OUTPUT_TOKENS,
    USABLE_STOP_REASONS,
    ModelId,
    ReasoningEffort,
    ResponseText,
    StopReason,
    TokenUsage,
)

MAX_PROMPT_VERSION_CHARS = 50

PromptVersion = Annotated[
    str,
    Field(min_length=1, max_length=MAX_PROMPT_VERSION_CHARS, pattern=r"^\S+$"),
]
"""A short label such as ``requirements-v1``: no whitespace, so it reads cleanly in logs."""


class _AgentModel(BaseModel):
    """Base class for the agent models: immutable and strict about unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class ModelOptions(_AgentModel):
    """Which model an agent calls, and how much output and reasoning it asks for.

    Supplied by the caller (later, the CLI fills it from the LLM settings), so agents never
    hard-code a model or a token limit. The limits match ``LLMRequest``, so options that
    pass here can never make an agent's request invalid.
    """

    model: ModelId
    max_tokens: int = Field(ge=1, le=MAX_OUTPUT_TOKENS)
    effort: ReasoningEffort | None = None  # None: use the provider's default


class AgentResult(_AgentModel):
    """What one agent run produced: the answer, plus where it came from and what it cost.

    Built from a usable ``LLMResponse``. ``role`` and ``prompt_version`` record which agent
    and which prompt produced the text, so results can be compared when a prompt changes.
    """

    role: AgentRole
    prompt_version: PromptVersion
    text: ResponseText  # kept exactly as the model wrote it; only all-blank text is rejected
    model: ModelId  # the model that answered, as reported by the provider
    stop_reason: StopReason  # why the model stopped: only a usable reason (see below)
    usage: TokenUsage
    request_id: str | None = None  # the provider's request ID, for logs and support

    @model_validator(mode="after")
    def _check_stop_reason(self) -> Self:
        # The same rule as LLMResponse: a refusal or truncated answer is an error, never a result.
        if self.stop_reason not in USABLE_STOP_REASONS:
            raise ValueError(
                f"stop reason {self.stop_reason.value!r} must be raised as an error, "
                "not returned as a result"
            )
        return self
