"""Typed, provider-neutral errors for LLM requests (ADR-0008).

Every failure of ``LLMClient.complete`` is one of these classes, so agents and the CLI never
see a provider's own exceptions. A provider adapter maps its exceptions to these by class and
status code, never by message text, and keeps the original exception as ``__cause__`` for
debugging.

Messages are fixed and generic. They must never contain credentials, prompts or model output.

Hierarchy::

    LLMError
    |-- LLMConfigurationError
    |-- LLMAuthenticationError
    |-- LLMRequestError
    |   `-- LLMModelNotFoundError
    |-- LLMTransientError
    |   |-- LLMRateLimitError
    |   |-- LLMTimeoutError
    |   |-- LLMConnectionError
    |   `-- LLMServiceError
    `-- LLMResponseError
        |-- LLMRefusalError
        `-- LLMOutputTruncatedError
"""

from agentic_sdlc.llm.models import TokenUsage


class LLMError(Exception):
    """Base class for every failure of an LLM request.

    Attributes:
        request_id: the provider's request ID, when a request reached the provider.
        status_code: the HTTP status code, when the provider answered with one.
        usage: tokens the provider counted (and may bill) even though the request failed,
            for example for a refusal or a truncated answer.
    """

    def __init__(
        self,
        message: str,
        *,
        request_id: str | None = None,
        status_code: int | None = None,
        usage: TokenUsage | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.request_id = request_id
        self.status_code = status_code
        self.usage = usage


class LLMConfigurationError(LLMError):
    """The local configuration cannot be used; detected before any request is sent."""


class LLMAuthenticationError(LLMError):
    """The provider rejected the credential (missing, invalid or expired) or its permissions."""


class LLMRequestError(LLMError):
    """The request itself cannot be used, for example because of an unsupported parameter.

    Either the provider rejected it, or the adapter found before sending it that the provider
    does not support it.
    """


class LLMModelNotFoundError(LLMRequestError):
    """The requested model does not exist or is not available to this account."""


class LLMTransientError(LLMError):
    """A temporary failure that remained after the provider client's own retries.

    Trying again later may succeed. The platform adds no retry loop of its own (ADR-0008).
    """


class LLMRateLimitError(LLMTransientError):
    """The provider's rate limit was reached."""


class LLMTimeoutError(LLMTransientError):
    """An attempt did not finish within the configured timeout."""


class LLMConnectionError(LLMTransientError):
    """The provider could not be reached (network, DNS or TLS failure)."""


class LLMServiceError(LLMTransientError):
    """The provider reported an internal error or was overloaded."""


class LLMResponseError(LLMError):
    """The request succeeded, but the answer cannot be used."""


class LLMRefusalError(LLMResponseError):
    """The model declined the request (a safety classifier stopped it)."""


class LLMOutputTruncatedError(LLMResponseError):
    """The answer was cut off at ``max_tokens``; raise the limit or shorten the request."""
