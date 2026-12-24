"""``AnthropicClient``: the ``LLMClient`` implementation for the Anthropic Messages API (ADR-0008).

This is the only application module that imports the Anthropic SDK. It translates one
provider-neutral ``LLMRequest`` into one Messages API call, and the SDK's response and
exceptions back into ``LLMResponse`` and the typed errors in ``errors.py``.

- **Request values win:** model, ``max_tokens`` and effort come from the request. Settings
  supply only connection details: base URL, credentials, timeout and retry count.
- **Retries:** the SDK retries with the configured count; this module adds no retry loop.
- **Effort:** sent only to models listed in ``EFFORT_SUPPORTED_MODELS``, omitted otherwise.
- **Output schema:** converted by the SDK's ``transform_schema`` and sent as
  ``output_config.format``. Only a small subset of JSON Schema is accepted, because the SDK
  silently changes the meaning of some schemas outside it (see ``_check_supported``).
- **Not sent:** thinking configuration (the model's default applies), sampling parameters,
  tools and streaming.
- **Errors:** mapped by exception class, never by message text. Messages are fixed sentences
  that never include a credential, a header, the prompt, model output or the provider's own
  message. The SDK exception is kept as ``__cause__`` for local debugging only, except for
  schema errors, which have no cause.
"""

import os
from types import TracebackType
from typing import Any, Self

import anthropic
from anthropic.lib.credentials import CredentialsFile
from anthropic.types import (
    AssistantMessageParam,
    Message,
    MessageParam,
    OutputConfigParam,
    TextBlock,
    UserMessageParam,
)
from pydantic import ValidationError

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
)
from agentic_sdlc.llm.models import (
    LLMMessage,
    LLMRequest,
    LLMResponse,
    MessageRole,
    OutputSchema,
    StopReason,
    TokenUsage,
)
from agentic_sdlc.llm.settings import (
    EFFORT_SUPPORTED_MODELS as EFFORT_SUPPORTED_MODELS,  # defined in settings; re-exported
)
from agentic_sdlc.llm.settings import AnthropicSettings, unsupported_variables

_TRUNCATED_STOP_REASONS = frozenset({"max_tokens", "model_context_window_exceeded"})

# The supported subset of JSON Schema: what Pydantic generates for the project's models. Anything
# else is rejected, so a new keyword is a deliberate addition with its own test.
_ANNOTATION_KEYWORDS = frozenset({"title", "description", "default"})
_OBJECT_KEYWORDS = frozenset({"properties", "required", "additionalProperties"})
_STANDALONE_KEYWORDS = frozenset({"$ref", "anyOf"})
_HINT_KEYWORDS = frozenset(  # sent as text in the description, except a minItems of 0 or 1
    {"minLength", "maxLength", "pattern", "minItems", "maxItems", "uniqueItems"}
    | {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"}
)
_RULE_KEYWORDS = (
    frozenset({"type", "enum", "const", "format", "items"})
    | _OBJECT_KEYWORDS
    | _STANDALONE_KEYWORDS
    | _HINT_KEYWORDS
)

_UNSUPPORTED_SCHEMA = "The output schema uses features that the model service does not support."
_OPEN_OBJECT_SCHEMA = (
    "The output schema has an object that allows unlisted fields, which the model service does "
    "not support. List every field and forbid extra fields."
)

# (SDK status exception, our error, fixed message), checked in order.
_STATUS_ERRORS: tuple[tuple[type[anthropic.APIStatusError], type[LLMError], str], ...] = (
    (
        anthropic.AuthenticationError,
        LLMAuthenticationError,
        "The model service rejected the credentials. Check ANTHROPIC_API_KEY or sign in "
        "again with 'ant auth login'.",
    ),
    (
        anthropic.PermissionDeniedError,
        LLMAuthenticationError,
        "The credentials are not allowed to use this model or resource.",
    ),
    (
        anthropic.NotFoundError,
        LLMModelNotFoundError,
        "The model service could not find the model or endpoint. Check the model ID.",
    ),
    (
        anthropic.RateLimitError,
        LLMRateLimitError,
        "The model service's rate limit was reached. Try again later.",
    ),
    (
        anthropic.RequestTimeoutError,
        LLMTimeoutError,
        "The model service timed out while handling the request.",
    ),
    (
        anthropic.PaymentRequiredError,
        LLMRequestError,
        "The model service refused the request because of a billing problem on the account, "
        "for example no remaining credits.",
    ),
    (
        anthropic.InternalServerError,
        LLMServiceError,
        "The model service had an error or is overloaded. Try again later.",
    ),
)


class AnthropicClient:
    """Sends ``LLMRequest`` objects to the Anthropic Messages API. Satisfies ``LLMClient``."""

    def __init__(
        self,
        settings: AnthropicSettings,
        *,
        http_client: anthropic.DefaultHttpxClient | None = None,
    ) -> None:
        """Create the SDK client. Makes no network request and does not verify credentials.

        Args:
            settings: validated settings, normally from ``AnthropicSettings.from_env``.
            http_client: for tests only, an HTTP client with a mock transport.

        Raises:
            LLMConfigurationError: an unsupported credential variable is set (even alongside
                an API key), the ``ant auth login`` profile cannot be loaded, or no
                credentials are available at all.
        """
        # Checked again here because the SDK reads these variables itself.
        unsupported = unsupported_variables(os.environ)
        if unsupported:
            raise LLMConfigurationError(
                "Unsupported credential variables are set: "
                f"{', '.join(unsupported)}. Unset them for this command."
            )
        # A credential is always passed explicitly. Given none, the SDK would read
        # ANTHROPIC_API_KEY from the process environment itself, bypassing the settings.
        if settings.api_key is not None:
            self._sdk = anthropic.Anthropic(
                api_key=settings.api_key.get_secret_value(),
                base_url=settings.base_url,
                timeout=settings.timeout_seconds,
                max_retries=settings.max_retries,
                http_client=http_client,
            )
        else:
            profile, profile_headers = _load_console_profile()
            self._sdk = anthropic.Anthropic(
                credentials=profile,
                default_headers=profile_headers,
                base_url=settings.base_url,
                timeout=settings.timeout_seconds,
                max_retries=settings.max_retries,
                http_client=http_client,
            )

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Send one logical request and return the model's usable answer.

        Raises:
            LLMError: a subclass for every failure; no SDK exception escapes.
        """
        messages = [_to_message_param(message) for message in request.messages]
        output_config = _to_output_config(request)
        try:
            result = self._sdk.messages.create(
                model=request.model,
                max_tokens=request.max_tokens,
                system=request.system,
                messages=messages,
                output_config=output_config,
            )
        except anthropic.AnthropicError as error:
            raise _map_error(error) from error
        # The SDK returns the raw body instead of a Message when it is not JSON.
        if not isinstance(result, Message):
            raise LLMResponseError("The model service returned a response that could not be read.")
        return _to_response(result)

    def close(self) -> None:
        """Release the HTTP connection pool."""
        self._sdk.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def _load_console_profile() -> tuple[CredentialsFile, dict[str, str]]:
    """Load the active ``ant auth login`` profile and the headers it adds to requests.

    The profile is chosen the way the SDK chooses it: ``ANTHROPIC_PROFILE``, then the
    ``active_config`` pointer file, then ``default``. Its access token is read (and refreshed
    by the SDK if needed) only when a request is sent.
    """
    try:
        profile = CredentialsFile()
        if not profile.config_path.is_file():
            raise LLMConfigurationError(
                "No credentials found: set ANTHROPIC_API_KEY or sign in with 'ant auth login'."
            )
        # Reads the profile's config file now, so a broken profile fails here, not mid-run.
        headers = profile.extra_headers()
    except anthropic.AnthropicError as error:
        raise LLMConfigurationError(
            "Could not load the 'ant auth login' profile. Sign in again or set ANTHROPIC_API_KEY."
        ) from error
    return profile, headers


def _to_message_param(message: LLMMessage) -> MessageParam:
    if message.role is MessageRole.USER:
        return UserMessageParam(role="user", content=message.content)
    return AssistantMessageParam(role="assistant", content=message.content)


def _to_output_config(request: LLMRequest) -> OutputConfigParam | anthropic.Omit:
    """The answer's effort and format, or the SDK's ``omit`` marker when neither applies."""
    config: OutputConfigParam = {}
    if request.effort is not None and request.model in EFFORT_SUPPORTED_MODELS:
        config["effort"] = request.effort.value
    if request.output_schema is not None:
        config["format"] = {
            "type": "json_schema",
            "schema": _to_provider_schema(request.output_schema),
        }
    return config or anthropic.omit


def _to_provider_schema(output_schema: OutputSchema) -> dict[str, object]:
    """Convert a schema to the form that the Messages API accepts.

    ``transform_schema`` drops or rewrites much of what it doesn't support without an error, so
    ``_check_supported`` first limits schemas to a small subset whose conversion is known: it
    may loosen a schema, but never tightens it.

    Raises:
        LLMRequestError: the schema is outside that subset or cannot be converted. The message
            is fixed text.
    """
    try:
        schema = output_schema.to_dict()
        _check_supported(schema)
        return anthropic.transform_schema(schema)
    except (AttributeError, RecursionError, TypeError, ValueError):
        # "from None" hides the original error from tracebacks. Python still keeps it in
        # __context__, so error objects must not be inspected or logged beyond their message.
        raise LLMRequestError(_UNSUPPORTED_SCHEMA) from None


def _check_supported(schema: Any) -> None:
    """Reject a schema, or any schema nested in it, that is outside the supported subset.

    This is not a JSON Schema validator: it knows only the keywords listed above, and says
    nothing about whether a schema is otherwise correct.
    """
    if not isinstance(schema, dict):
        raise LLMRequestError(_UNSUPPORTED_SCHEMA)
    declared = schema.get("type")
    is_object = "object" in (declared if isinstance(declared, list) else [declared])
    # The SDK would close an open object without an error: a dict[str, str] field, for example,
    # could then only ever be empty.
    if is_object and (
        schema.get("additionalProperties") is not False or "properties" not in schema
    ):
        raise LLMRequestError(_OPEN_OBJECT_SCHEMA)

    rules = schema.keys() - _ANNOTATION_KEYWORDS - {"$defs"}
    if not rules <= _RULE_KEYWORDS:
        raise LLMRequestError(_UNSUPPORTED_SCHEMA)
    # Object rules without "type": "object" would be sent as a description or not at all.
    if not is_object and rules & _OBJECT_KEYWORDS:
        raise LLMRequestError(_UNSUPPORTED_SCHEMA)
    # The SDK drops the rules next to a reference, and the type next to anyOf.
    if rules & _STANDALONE_KEYWORDS and len(rules) > 1:
        raise LLMRequestError(_UNSUPPORTED_SCHEMA)
    if "$ref" in schema and not schema["$ref"].startswith("#/$defs/"):
        raise LLMRequestError(_UNSUPPORTED_SCHEMA)

    nested = [*schema.get("$defs", {}).values(), *schema.get("properties", {}).values()]
    nested.extend(schema.get("anyOf", []))
    if "items" in schema:
        nested.append(schema["items"])
    for part in nested:
        _check_supported(part)


def _to_response(message: Message) -> LLMResponse:
    request_id = message._request_id
    try:
        usage = TokenUsage(
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
            cache_read_input_tokens=message.usage.cache_read_input_tokens or 0,
            cache_creation_input_tokens=message.usage.cache_creation_input_tokens or 0,
        )
    except ValidationError:
        raise LLMResponseError(
            "The model service returned invalid token usage.", request_id=request_id
        ) from None

    reason = message.stop_reason
    if reason in _TRUNCATED_STOP_REASONS:
        raise LLMOutputTruncatedError(
            "The answer was cut off before it finished. Raise max_tokens or shorten the input.",
            request_id=request_id,
            usage=usage,
        )
    if reason == "refusal":
        raise LLMRefusalError(
            "The model declined to answer this request.", request_id=request_id, usage=usage
        )
    if reason not in ("end_turn", "stop_sequence"):
        raise LLMResponseError(
            "The model stopped for an unexpected reason.", request_id=request_id, usage=usage
        )

    # Thinking blocks are skipped: only the text blocks are the answer.
    text = "".join(block.text for block in message.content if isinstance(block, TextBlock))
    if not text.strip():
        raise LLMResponseError("The model returned no text.", request_id=request_id, usage=usage)
    try:
        return LLMResponse(
            text=text,
            model=message.model,
            stop_reason=StopReason(reason),
            usage=usage,
            request_id=request_id,
        )
    except ValidationError:
        # Not chained: the validation error would contain the model's output.
        raise LLMResponseError(
            "The model service returned a response that could not be used.",
            request_id=request_id,
            usage=usage,
        ) from None


def _map_error(error: anthropic.AnthropicError) -> LLMError:
    # APITimeoutError is a subclass of APIConnectionError, so it is checked first.
    if isinstance(error, anthropic.APITimeoutError):
        return LLMTimeoutError("The model service did not respond in time.")
    if isinstance(error, anthropic.APIConnectionError):
        return LLMConnectionError("Could not reach the model service.")
    if isinstance(error, anthropic.CredentialsError):
        return LLMAuthenticationError(
            "Could not obtain credentials from the 'ant auth login' profile. Sign in again."
        )
    if isinstance(error, anthropic.APIStatusError):
        return _map_status_error(error)
    if isinstance(error, anthropic.APIResponseValidationError):
        return LLMResponseError(
            "The model service returned a response that could not be read.",
            status_code=error.status_code,
        )
    return LLMError("The model request failed unexpectedly.")


def _map_status_error(error: anthropic.APIStatusError) -> LLMError:
    request_id, status_code = error.request_id, error.status_code
    for sdk_type, error_type, message in _STATUS_ERRORS:
        if isinstance(error, sdk_type):
            return error_type(message, request_id=request_id, status_code=status_code)
    if status_code >= 500:
        return LLMServiceError(
            "The model service had an error. Try again later.",
            request_id=request_id,
            status_code=status_code,
        )
    return LLMRequestError(
        "The model service rejected the request as invalid.",
        request_id=request_id,
        status_code=status_code,
    )
