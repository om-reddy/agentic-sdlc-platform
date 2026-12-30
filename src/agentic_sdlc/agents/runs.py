"""What a bounded run is limited by, what it reports while it runs, and what it returns (ADR-0009).

Events are safe to log. They hold only numbers, fixed codes, registered tool names, the model ID,
the provider's request ID and exception class names. They never hold prompts, paths, arguments,
results, model output or exception text.
"""

from collections.abc import Callable
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, SerializeAsAny

from agentic_sdlc.agents.errors import RunLimit
from agentic_sdlc.agents.models import PromptVersion
from agentic_sdlc.domain.models import AgentRole
from agentic_sdlc.llm.models import ModelId, StopReason, TokenUsage
from agentic_sdlc.llm.settings import DEFAULT_TIMEOUT_SECONDS

MAX_BLOCKED_PATHS = 3
"""The refused path that ends a run. Fixed, not a setting (ADR-0009)."""

RESERVED_REQUESTS = 2
"""Requests at the end of a run that can never use tools: a final answer and its correction."""


class _RunModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RunLimits(_RunModel):
    """The limits of one run. The defaults are starting points from ADR-0009, not measurements."""

    max_model_requests: int = Field(default=10, ge=RESERVED_REQUESTS + 1, le=50)
    """Completion requests, including the final answer and any correction."""

    max_tool_calls: int = Field(default=20, ge=1, le=200)

    max_tool_result_bytes: int = Field(default=64 * 1024, ge=1, le=1024 * 1024)
    """All tool results sent to the model, as UTF-8, including error messages."""

    max_estimated_tokens: int = Field(default=100_000, ge=1)
    """An estimated budget that the application enforces. It is not a billing ceiling."""

    min_output_tokens: int = Field(default=2_000, ge=1)
    """A request is sent only if the budget leaves at least this many tokens for its answer."""

    max_seconds: float = Field(default=300, gt=0, allow_inf_nan=False)

    request_timeout_seconds: float = Field(
        default=DEFAULT_TIMEOUT_SECONDS, gt=0, allow_inf_nan=False
    )
    """Longest timeout for one request. A shorter remaining run time takes precedence."""


class RequestPurpose(StrEnum):
    """Why a completion request is sent. Only ``TOOLS`` allows tool calls."""

    TOOLS = "tools"
    FINAL = "final"
    CORRECTION = "correction"


class ToolCallStatus(StrEnum):
    """How a tool call ended."""

    SUCCESS = "success"
    ERROR = "error"  # expected, such as a missing file: the model is told
    BLOCKED = "blocked"  # a refused path
    FAILED = "failed"  # unexpected: the run ends


class ModelRequestEvent(_RunModel):
    """One completion request returned or failed. Token-count requests have no event."""

    sequence: int
    purpose: RequestPurpose
    estimated_input_tokens: int
    max_tokens: int
    duration_ms: int
    model: str | None = None
    stop_reason: StopReason | None = None
    usage: TokenUsage | None = None  # None: the provider reported none that can be right
    request_id: str | None = None
    error_type: str | None = None


class ToolCallEvent(_RunModel):
    """One tool call ended."""

    sequence: int
    tool: str  # a registered name, or "unknown"; never the model's text
    status: ToolCallStatus
    reason: str | None  # a fixed code
    result_bytes: int  # what was added to the conversation
    duration_ms: int


class RunSummary(_RunModel):
    """The totals of a run, however it ended."""

    model_requests: int
    tool_calls_executed: int  # handled in any way, including refused and failed calls
    tool_calls_not_executed: int  # requested, but the run ended first
    blocked_paths: int
    corrections: int  # sent, whatever the result
    usage: TokenUsage  # reported by the provider, over all requests
    budget_overrun_tokens: int  # usage above max_estimated_tokens; 0: within the budget
    unconfirmed_tokens: int  # reserved, with a margin, for a request whose usage isn't known
    duration_ms: int
    observer_failures: int  # events that the observer failed to handle
    error_type: str | None = None  # None: success
    limit: RunLimit | None = None


RunEvent = ModelRequestEvent | ToolCallEvent | RunSummary
RunObserver = Callable[[RunEvent], None]


class BoundedResult[OutputT: BaseModel](_RunModel):
    """What a successful bounded run produced, and what it used."""

    role: AgentRole
    prompt_version: PromptVersion
    model: ModelId  # the model that answered, as reported by the provider
    # SerializeAsAny writes all fields of the actual output model, not only those of BaseModel.
    output: SerializeAsAny[OutputT] = Field(repr=False)
    summary: RunSummary
