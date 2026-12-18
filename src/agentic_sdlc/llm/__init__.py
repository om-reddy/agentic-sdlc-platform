"""Provider-neutral LLM boundary: models, errors, the LLMClient protocol and a fake client.

Agents depend only on this package, never on a provider SDK (ADR-0008). It imports nothing
from other application packages or from any provider SDK; provider adapters, added in later
steps, live in their own modules and are not imported here.
"""

from agentic_sdlc.llm.client import LLMClient
from agentic_sdlc.llm.errors import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMConnectionError,
    LLMError,
    LLMModelNotFoundError,
    LLMOutputTruncatedError,
    LLMRateLimitError,
    LLMRefusalError,
    LLMRequestError,
    LLMResponseError,
    LLMServiceError,
    LLMTimeoutError,
    LLMTransientError,
)
from agentic_sdlc.llm.fake import FakeLLMClient, UnexpectedLLMCallError
from agentic_sdlc.llm.models import (
    MAX_MESSAGE_CHARS,
    MAX_MESSAGES,
    MAX_OUTPUT_TOKENS,
    MAX_SYSTEM_CHARS,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    MessageRole,
    ReasoningEffort,
    StopReason,
    TokenUsage,
)

__all__ = [
    "MAX_MESSAGES",
    "MAX_MESSAGE_CHARS",
    "MAX_OUTPUT_TOKENS",
    "MAX_SYSTEM_CHARS",
    "FakeLLMClient",
    "LLMAuthenticationError",
    "LLMClient",
    "LLMConfigurationError",
    "LLMConnectionError",
    "LLMError",
    "LLMMessage",
    "LLMModelNotFoundError",
    "LLMOutputTruncatedError",
    "LLMRateLimitError",
    "LLMRefusalError",
    "LLMRequest",
    "LLMRequestError",
    "LLMResponse",
    "LLMResponseError",
    "LLMServiceError",
    "LLMTimeoutError",
    "LLMTransientError",
    "MessageRole",
    "ReasoningEffort",
    "StopReason",
    "TokenUsage",
    "UnexpectedLLMCallError",
]
