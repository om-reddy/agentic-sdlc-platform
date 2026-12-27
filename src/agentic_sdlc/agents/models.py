"""Data models shared by all agents: the model options an agent uses and its prompt version.

Agents work only with these models and the provider-neutral ``agentic_sdlc.llm`` models
(ADR-0008), never with a provider's types. Validation reuses the LLM models' own types and
limits, so an agent accepts exactly what an ``LLMRequest`` accepts. What a run returns is
``BoundedResult``, in ``runs.py``.

Conventions, shared with the LLM and domain models:
- Models are immutable (``frozen``) and reject unknown fields (``extra="forbid"``).
- Every limit is validated when a model is created.
"""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from agentic_sdlc.llm.models import MAX_OUTPUT_TOKENS, ModelId, ReasoningEffort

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
