"""Settings for the Anthropic adapter, loaded from environment variables (ADR-0008).

These settings are provider-specific, so they live in their own module, apart from the
provider-neutral request and response models. Like the rest of ``agentic_sdlc.llm`` this
module imports no provider SDK: loading and validating settings never touches the network
and never checks whether a credential works.

Environment variables (all optional; an empty value counts as unset):

- ``AGENTIC_SDLC_LLM_MODEL``: model ID. Default ``claude-haiku-5-5``.
- ``AGENTIC_SDLC_ANTHROPIC_BASE_URL``: API base URL. Default ``https://api.anthropic.com``.
- ``AGENTIC_SDLC_LLM_TIMEOUT_SECONDS``: timeout per attempt, greater than 0. Default 60.
- ``AGENTIC_SDLC_LLM_MAX_RETRIES``: SDK retries, 0 to 5. Default 2.
- ``AGENTIC_SDLC_LLM_MAX_TOKENS``: output tokens per request, 1 to 16,000. Default 8,000.
- ``AGENTIC_SDLC_LLM_EFFORT``: ``low``, ``medium``, ``high``, ``xhigh`` or ``max``.
  Default ``medium``.
- ``ANTHROPIC_API_KEY``: API key, held as a ``SecretStr``.

Credentials, in the order ADR-0008 requires:

1. ``ANTHROPIC_API_KEY``, when set, is the credential.
2. Otherwise the SDK's own Console authentication (a profile created by ``ant auth login``)
   may be used. These settings only record that choice; they do not sign in, read the
   profile or verify it.

Credential variables the project does not accept (see ``UNSUPPORTED_CREDENTIAL_VARIABLES``)
make ``from_env`` fail with an error that names the variable, never its value.
``ANTHROPIC_BASE_URL`` is ignored, because the configured base URL is always passed to the
SDK explicitly; ``ignored_variables`` reports it so ``check`` can say so.
"""

import os
from collections.abc import Mapping
from enum import StrEnum
from ipaddress import ip_address
from typing import Annotated, Any, Self
from urllib.parse import urlsplit

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, SecretStr, ValidationError

from agentic_sdlc.llm.errors import LLMConfigurationError
from agentic_sdlc.llm.models import MAX_OUTPUT_TOKENS, ModelId, ReasoningEffort

DEFAULT_MODEL = "claude-haiku-5-5"
DEFAULT_BASE_URL = "https://api.anthropic.com"
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_RETRIES = 2
MAX_RETRIES_LIMIT = 5
DEFAULT_MAX_TOKENS = 8_000
DEFAULT_EFFORT = ReasoningEffort.MEDIUM

EFFORT_SUPPORTED_MODELS: frozenset[str] = frozenset({"claude-haiku-5-5"})
"""Models verified to accept every ``ReasoningEffort`` level (``low`` to ``max``).

The Anthropic adapter sends effort only to these models. Defined here, with the other
Anthropic settings, so code that reports configuration (the CLI's ``check``) can read it
without importing the SDK.

Maintained by hand (ADR-0008). Claude Haiku 5.5 accepts ``low`` through ``max``, with
``medium`` as its default, per Anthropic's official Effort and Claude Haiku 5.5 documentation
(platform.claude.com, checked 2026-12-17).
"""

ADAPTIVE_THINKING_MODELS: frozenset[str] = frozenset({"claude-haiku-5-5"})
"""Models verified to accept adaptive thinking together with tools (ADR-0009).

The Anthropic adapter refuses requests with tools for any other model, before sending them.
Maintained by hand, from Anthropic's official thinking and tool-use documentation
(platform.claude.com, checked 2026-12-24).
"""

API_KEY_VARIABLE = "ANTHROPIC_API_KEY"

ENV_FIELDS: dict[str, str] = {
    "AGENTIC_SDLC_LLM_MODEL": "model",
    "AGENTIC_SDLC_ANTHROPIC_BASE_URL": "base_url",
    "AGENTIC_SDLC_LLM_TIMEOUT_SECONDS": "timeout_seconds",
    "AGENTIC_SDLC_LLM_MAX_RETRIES": "max_retries",
    "AGENTIC_SDLC_LLM_MAX_TOKENS": "max_tokens",
    "AGENTIC_SDLC_LLM_EFFORT": "effort",
    API_KEY_VARIABLE: "api_key",
}
"""Environment variable name -> settings field."""

UNSUPPORTED_CREDENTIAL_VARIABLES: tuple[str, ...] = (
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_CUSTOM_HEADERS",
    "ANTHROPIC_FEDERATION_RULE_ID",
    "ANTHROPIC_IDENTITY_TOKEN",
    "ANTHROPIC_IDENTITY_TOKEN_FILE",
    "ANTHROPIC_SERVICE_ACCOUNT_ID",
)
"""Variables the SDK would use but the project does not accept, because they could supply or
change a credential outside the two accepted sources: a static auth token, workload identity
federation (ADR-0008), and ``ANTHROPIC_CUSTOM_HEADERS``, whose headers the SDK adds to every
request (they could include ``Authorization`` or ``x-api-key``). Any of them set makes
``from_env`` fail."""

ALWAYS_IGNORED_VARIABLES: tuple[str, ...] = ("ANTHROPIC_BASE_URL",)
"""Ignored because the configured base URL is always passed to the SDK explicitly."""

CONSOLE_PROFILE_VARIABLES: tuple[str, ...] = (
    "ANTHROPIC_CONFIG_DIR",
    "ANTHROPIC_ORGANIZATION_ID",
    "ANTHROPIC_PROFILE",
    "ANTHROPIC_SCOPE",
    "ANTHROPIC_WORKSPACE_ID",
)
"""Variables that select or complete an ``ant auth login`` profile. They are allowed, because
Console authentication is an accepted source, but an API key takes precedence over them."""

_LOCAL_HOSTS = {"localhost"}


class CredentialSource(StrEnum):
    """Which accepted credential source the adapter will use."""

    API_KEY = "api_key"
    """``ANTHROPIC_API_KEY`` is set and is passed to the SDK explicitly."""

    CONSOLE = "console"
    """No key is set: the SDK may use an ``ant auth login`` profile. Not verified here."""


def _is_local_host(host: str) -> bool:
    if host in _LOCAL_HOSTS:
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def _check_base_url(value: str) -> str:
    # Requests and credentials go to this URL, so only plain, encrypted endpoints are
    # accepted. Plain HTTP is allowed for a local test server only, as in the SDK itself.
    # Messages never repeat the URL, because a mistyped one could contain a credential.
    try:
        parts = urlsplit(value)
        host = parts.hostname
        parts.port  # noqa: B018 - accessing .port validates it
    except ValueError:
        raise ValueError("must be a valid URL") from None
    if any(character.isspace() for character in value):
        raise ValueError("must not contain whitespace")
    if not host:
        raise ValueError("must be an absolute URL with a host")
    if parts.username is not None or parts.password is not None:
        raise ValueError("must not contain a user name or password")
    if parts.query or parts.fragment:
        raise ValueError("must not contain a query string or fragment")
    if parts.scheme == "https":
        return value
    if parts.scheme == "http" and _is_local_host(host):
        return value
    raise ValueError("must use https (http is allowed only for localhost)")


def _check_api_key(value: SecretStr) -> SecretStr:
    # Catches common copy-paste mistakes before any request. The key's format is the
    # provider's business, so nothing else about it is checked.
    secret = value.get_secret_value()
    if not secret:
        raise ValueError("must not be empty")
    if any(character.isspace() or not character.isprintable() for character in secret):
        raise ValueError("must not contain whitespace or control characters")
    return value


BaseUrl = Annotated[str, AfterValidator(_check_base_url)]
ApiKey = Annotated[SecretStr, AfterValidator(_check_api_key)]


class AnthropicSettings(BaseModel):
    """Validated settings for the Anthropic adapter.

    Immutable, and strict about unknown fields. The text of a validation error
    (``str``/``repr``) never includes input values (``hide_input_in_errors``). Pydantic still
    keeps them in ``ValidationError.errors()`` and ``.json()``, so application code loads
    settings with ``from_env``, whose ``LLMConfigurationError`` carries no input value.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    model: ModelId = DEFAULT_MODEL
    base_url: BaseUrl = DEFAULT_BASE_URL
    timeout_seconds: float = Field(default=DEFAULT_TIMEOUT_SECONDS, gt=0, allow_inf_nan=False)
    max_retries: int = Field(default=DEFAULT_MAX_RETRIES, ge=0, le=MAX_RETRIES_LIMIT)
    max_tokens: int = Field(default=DEFAULT_MAX_TOKENS, ge=1, le=MAX_OUTPUT_TOKENS)
    effort: ReasoningEffort = DEFAULT_EFFORT
    api_key: ApiKey | None = None

    @property
    def credential_source(self) -> CredentialSource:
        """The credential the adapter will use: the API key if set, else Console auth."""
        return CredentialSource.API_KEY if self.api_key is not None else CredentialSource.CONSOLE

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Self:
        """Build settings from environment variables; unset or empty ones keep their defaults.

        Raises:
            LLMConfigurationError: an unsupported credential variable is set, or a value is
                invalid. The message names the variables, never their values.
        """
        env = os.environ if environ is None else environ
        unsupported = unsupported_variables(env)
        if unsupported:
            raise LLMConfigurationError(
                "Unsupported credential variables are set: "
                f"{', '.join(unsupported)}. Unset them for this command; this project accepts "
                f"only {API_KEY_VARIABLE} or an 'ant auth login' profile."
            )
        values: dict[str, Any] = {
            field: env[name] for name, field in ENV_FIELDS.items() if env.get(name)
        }
        try:
            return cls.model_validate(values)
        except ValidationError as error:
            raise LLMConfigurationError(_describe(error)) from None


def unsupported_variables(environ: Mapping[str, str]) -> tuple[str, ...]:
    """Names of unsupported credential variables that are set (non-empty), sorted."""
    return tuple(name for name in UNSUPPORTED_CREDENTIAL_VARIABLES if environ.get(name))


def ignored_variables(environ: Mapping[str, str]) -> tuple[str, ...]:
    """Names of set variables the adapter will not use, sorted.

    ``ANTHROPIC_BASE_URL`` is always ignored. Console profile variables are ignored when
    ``ANTHROPIC_API_KEY`` is set, because the key takes precedence.
    """
    candidates = list(ALWAYS_IGNORED_VARIABLES)
    if environ.get(API_KEY_VARIABLE):
        candidates.extend(CONSOLE_PROFILE_VARIABLES)
    return tuple(sorted(name for name in candidates if environ.get(name)))


def _describe(error: ValidationError) -> str:
    # Built from each error's location and message only. Pydantic's own text is not used,
    # because it can include the rejected input value.
    variable_for_field = {field: name for name, field in ENV_FIELDS.items()}
    problems = []
    for detail in error.errors(include_input=False, include_url=False):
        field = str(detail["loc"][0]) if detail["loc"] else ""
        problems.append(f"{variable_for_field.get(field, field)}: {detail['msg']}")
    return "Invalid LLM settings. " + "; ".join(problems)
