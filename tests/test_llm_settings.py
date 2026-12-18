"""Tests for AnthropicSettings: defaults, overrides, validation, environment and redaction.

Every test passes an explicit environment mapping, except the one that checks the default
of reading ``os.environ``. No test uses the network, a real credential or the SDK.
"""

import pickle

import pytest
from pydantic import SecretStr, ValidationError

from agentic_sdlc.llm.errors import LLMConfigurationError
from agentic_sdlc.llm.models import MAX_OUTPUT_TOKENS, ReasoningEffort
from agentic_sdlc.llm.settings import (
    CONSOLE_PROFILE_VARIABLES,
    ENV_FIELDS,
    UNSUPPORTED_CREDENTIAL_VARIABLES,
    AnthropicSettings,
    CredentialSource,
    ignored_variables,
    unsupported_variables,
)

PLANTED_KEY = "sk-ant-test-PLANTED-not-real-0000"
"""A fake key. Tests prove it never appears in any representation or error."""

PLANTED_TOKEN = "PLANTED-auth-token-not-real"

PLANTED_HEADERS = "Authorization: Bearer PLANTED-header-token\nx-api-key: PLANTED-header-key"
"""Fake ANTHROPIC_CUSTOM_HEADERS contents, in the SDK's "Name: value" per-line format."""


def load(**env: str) -> AnthropicSettings:
    return AnthropicSettings.from_env(env)


class TestDefaults:
    def test_match_adr_0008(self) -> None:
        settings = load()
        assert settings.model == "claude-haiku-5-5"
        assert settings.base_url == "https://api.anthropic.com"
        assert settings.timeout_seconds == 60.0
        assert settings.max_retries == 2
        assert settings.max_tokens == 8_000
        assert settings.effort is ReasoningEffort.MEDIUM
        assert settings.api_key is None

    def test_direct_construction_has_the_same_defaults(self) -> None:
        assert AnthropicSettings() == load()

    def test_are_immutable(self) -> None:
        settings = load()
        with pytest.raises(ValidationError):
            settings.max_tokens = 1  # type: ignore[misc]

    def test_reject_unknown_fields(self) -> None:
        with pytest.raises(ValidationError, match="temperature"):
            AnthropicSettings.model_validate({"temperature": 0.5})


class TestOverrides:
    def test_every_setting_can_be_set_from_the_environment(self) -> None:
        settings = load(
            AGENTIC_SDLC_LLM_MODEL="claude-sonnet-5-5",
            AGENTIC_SDLC_ANTHROPIC_BASE_URL="https://llm-proxy.acme-bookstore.test",
            AGENTIC_SDLC_LLM_TIMEOUT_SECONDS="12.5",
            AGENTIC_SDLC_LLM_MAX_RETRIES="0",
            AGENTIC_SDLC_LLM_MAX_TOKENS="1024",
            AGENTIC_SDLC_LLM_EFFORT="high",
            ANTHROPIC_API_KEY=PLANTED_KEY,
        )
        assert settings.model == "claude-sonnet-5-5"
        assert settings.base_url == "https://llm-proxy.acme-bookstore.test"
        assert settings.timeout_seconds == 12.5
        assert settings.max_retries == 0
        assert settings.max_tokens == 1024
        assert settings.effort is ReasoningEffort.HIGH
        assert settings.api_key is not None
        assert settings.api_key.get_secret_value() == PLANTED_KEY

    def test_every_field_has_one_environment_variable(self) -> None:
        assert sorted(ENV_FIELDS.values()) == sorted(AnthropicSettings.model_fields)

    @pytest.mark.parametrize("name", sorted(ENV_FIELDS))
    def test_empty_values_count_as_unset(self, name: str) -> None:
        assert AnthropicSettings.from_env({name: ""}) == load()

    def test_unrelated_variables_are_ignored(self) -> None:
        assert load(PATH="/usr/bin", AGENTIC_SDLC_DB_PATH="x.sqlite3") == load()

    def test_reads_os_environ_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in [*ENV_FIELDS, *UNSUPPORTED_CREDENTIAL_VARIABLES]:
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("AGENTIC_SDLC_LLM_MAX_TOKENS", "2000")
        assert AnthropicSettings.from_env().max_tokens == 2000


class TestLimits:
    @pytest.mark.parametrize("value", ["1", str(MAX_OUTPUT_TOKENS)])
    def test_max_tokens_accepts_the_range(self, value: str) -> None:
        assert load(AGENTIC_SDLC_LLM_MAX_TOKENS=value).max_tokens == int(value)

    @pytest.mark.parametrize("value", ["0", "-1", str(MAX_OUTPUT_TOKENS + 1), "lots", "1.5"])
    def test_max_tokens_rejects_values_outside_the_range(self, value: str) -> None:
        with pytest.raises(LLMConfigurationError, match="AGENTIC_SDLC_LLM_MAX_TOKENS"):
            load(AGENTIC_SDLC_LLM_MAX_TOKENS=value)

    @pytest.mark.parametrize("value", ["0", "5"])
    def test_max_retries_accepts_the_range(self, value: str) -> None:
        assert load(AGENTIC_SDLC_LLM_MAX_RETRIES=value).max_retries == int(value)

    @pytest.mark.parametrize("value", ["-1", "6", "two"])
    def test_max_retries_rejects_values_outside_the_range(self, value: str) -> None:
        with pytest.raises(LLMConfigurationError, match="AGENTIC_SDLC_LLM_MAX_RETRIES"):
            load(AGENTIC_SDLC_LLM_MAX_RETRIES=value)

    @pytest.mark.parametrize("value", ["0.001", "60", "600"])
    def test_timeout_accepts_positive_values(self, value: str) -> None:
        assert load(AGENTIC_SDLC_LLM_TIMEOUT_SECONDS=value).timeout_seconds == float(value)

    @pytest.mark.parametrize("value", ["0", "-5", "inf", "nan", "soon"])
    def test_timeout_rejects_zero_negative_and_non_finite_values(self, value: str) -> None:
        with pytest.raises(LLMConfigurationError, match="AGENTIC_SDLC_LLM_TIMEOUT_SECONDS"):
            load(AGENTIC_SDLC_LLM_TIMEOUT_SECONDS=value)

    @pytest.mark.parametrize("value", [level.value for level in ReasoningEffort])
    def test_effort_accepts_every_level(self, value: str) -> None:
        assert load(AGENTIC_SDLC_LLM_EFFORT=value).effort == value

    @pytest.mark.parametrize("value", ["HIGH", "extreme", "none"])
    def test_effort_rejects_unknown_levels(self, value: str) -> None:
        with pytest.raises(LLMConfigurationError, match="AGENTIC_SDLC_LLM_EFFORT"):
            load(AGENTIC_SDLC_LLM_EFFORT=value)

    @pytest.mark.parametrize("value", ["claude haiku", "x" * 101])
    def test_model_rejects_invalid_ids(self, value: str) -> None:
        with pytest.raises(LLMConfigurationError, match="AGENTIC_SDLC_LLM_MODEL"):
            load(AGENTIC_SDLC_LLM_MODEL=value)

    def test_reports_every_invalid_variable_at_once(self) -> None:
        with pytest.raises(LLMConfigurationError) as caught:
            load(AGENTIC_SDLC_LLM_MAX_TOKENS="0", AGENTIC_SDLC_LLM_MAX_RETRIES="9")
        assert "AGENTIC_SDLC_LLM_MAX_TOKENS" in caught.value.message
        assert "AGENTIC_SDLC_LLM_MAX_RETRIES" in caught.value.message


class TestBaseUrl:
    @pytest.mark.parametrize(
        "url",
        [
            "https://api.anthropic.com",
            "https://llm-proxy.acme-bookstore.test:8443/anthropic",
            "http://localhost:8080",
            "http://127.0.0.1:9000",
            "http://[::1]:9000",
        ],
    )
    def test_accepts_https_and_local_http(self, url: str) -> None:
        assert load(AGENTIC_SDLC_ANTHROPIC_BASE_URL=url).base_url == url

    @pytest.mark.parametrize(
        ("url", "reason"),
        [
            ("http://api.anthropic.com", "https"),
            ("ftp://api.anthropic.com", "https"),
            ("api.anthropic.com", "host"),
            ("https://", "host"),
            ("https://api.anthropic.com?key=x", "query"),
            ("https://api.anthropic.com#top", "fragment"),
            ("https://user:pass@api.anthropic.com", "user name or password"),
            ("https://api.anthropic.com:99999", "valid URL"),
            ("https://api.anthropic.com /v1", "whitespace"),
        ],
    )
    def test_rejects_unsafe_or_malformed_urls(self, url: str, reason: str) -> None:
        with pytest.raises(LLMConfigurationError, match=reason):
            load(AGENTIC_SDLC_ANTHROPIC_BASE_URL=url)

    def test_anthropic_base_url_is_ignored(self) -> None:
        settings = load(ANTHROPIC_BASE_URL="https://elsewhere.example.test")
        assert settings.base_url == "https://api.anthropic.com"


class TestCredentials:
    def test_api_key_is_the_source_when_set(self) -> None:
        settings = load(ANTHROPIC_API_KEY=PLANTED_KEY)
        assert settings.credential_source is CredentialSource.API_KEY
        assert isinstance(settings.api_key, SecretStr)

    def test_console_authentication_is_the_source_without_a_key(self) -> None:
        # Settings only record the choice; they never sign in or read a profile.
        assert load().credential_source is CredentialSource.CONSOLE

    @pytest.mark.parametrize("name", CONSOLE_PROFILE_VARIABLES)
    def test_console_profile_variables_are_allowed(self, name: str) -> None:
        assert load(**{name: "acme"}).credential_source is CredentialSource.CONSOLE

    @pytest.mark.parametrize(
        "key", [" " + PLANTED_KEY, PLANTED_KEY + "\n", "sk-ant key", "sk-ant\x00key"]
    )
    def test_api_key_rejects_whitespace_and_control_characters(self, key: str) -> None:
        with pytest.raises(LLMConfigurationError, match="ANTHROPIC_API_KEY") as caught:
            load(ANTHROPIC_API_KEY=key)
        assert key.strip() not in caught.value.message

    def test_api_key_cannot_be_empty_when_built_directly(self) -> None:
        with pytest.raises(ValidationError, match="must not be empty"):
            AnthropicSettings(api_key=SecretStr(""))

    @pytest.mark.parametrize("name", UNSUPPORTED_CREDENTIAL_VARIABLES)
    def test_unsupported_credential_variables_are_rejected_by_name(self, name: str) -> None:
        with pytest.raises(LLMConfigurationError, match=name) as caught:
            load(**{name: PLANTED_TOKEN})
        assert PLANTED_TOKEN not in caught.value.message
        assert caught.value.__cause__ is None

    def test_unsupported_variables_are_rejected_even_with_an_api_key(self) -> None:
        with pytest.raises(LLMConfigurationError, match="ANTHROPIC_AUTH_TOKEN"):
            load(ANTHROPIC_API_KEY=PLANTED_KEY, ANTHROPIC_AUTH_TOKEN=PLANTED_TOKEN)

    def test_all_unsupported_variables_are_named_together(self) -> None:
        env = dict.fromkeys(UNSUPPORTED_CREDENTIAL_VARIABLES, PLANTED_TOKEN)
        with pytest.raises(LLMConfigurationError) as caught:
            AnthropicSettings.from_env(env)
        for name in UNSUPPORTED_CREDENTIAL_VARIABLES:
            assert name in caught.value.message

    def test_empty_unsupported_variables_count_as_unset(self) -> None:
        assert load(ANTHROPIC_AUTH_TOKEN="").credential_source is CredentialSource.CONSOLE


class TestCustomHeaders:
    """ANTHROPIC_CUSTOM_HEADERS is rejected: the SDK adds its headers to every request."""

    def test_is_rejected_when_set_by_itself(self) -> None:
        with pytest.raises(LLMConfigurationError, match="ANTHROPIC_CUSTOM_HEADERS"):
            load(ANTHROPIC_CUSTOM_HEADERS=PLANTED_HEADERS)

    def test_is_rejected_even_with_an_api_key(self) -> None:
        with pytest.raises(LLMConfigurationError, match="ANTHROPIC_CUSTOM_HEADERS") as caught:
            load(ANTHROPIC_API_KEY=PLANTED_KEY, ANTHROPIC_CUSTOM_HEADERS=PLANTED_HEADERS)
        assert PLANTED_KEY not in str(caught.value)

    def test_errors_never_contain_the_header_contents(self) -> None:
        with pytest.raises(LLMConfigurationError) as caught:
            load(ANTHROPIC_API_KEY=PLANTED_KEY, ANTHROPIC_CUSTOM_HEADERS=PLANTED_HEADERS)
        error = caught.value
        for text in (str(error), repr(error), error.message):
            assert "PLANTED-header" not in text
            assert "Bearer" not in text
        assert error.__cause__ is None

    def test_is_listed_as_unsupported(self) -> None:
        env = {"ANTHROPIC_CUSTOM_HEADERS": PLANTED_HEADERS}
        assert unsupported_variables(env) == ("ANTHROPIC_CUSTOM_HEADERS",)

    def test_an_empty_value_counts_as_unset(self) -> None:
        assert load(ANTHROPIC_CUSTOM_HEADERS="") == load()


class TestEnvironmentReport:
    def test_nothing_is_reported_for_a_clean_environment(self) -> None:
        assert unsupported_variables({}) == ()
        assert ignored_variables({}) == ()

    def test_unsupported_variables_are_listed_without_values(self) -> None:
        env = {"ANTHROPIC_IDENTITY_TOKEN": PLANTED_TOKEN, "ANTHROPIC_AUTH_TOKEN": PLANTED_TOKEN}
        assert unsupported_variables(env) == ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_IDENTITY_TOKEN")

    def test_anthropic_base_url_is_always_reported_as_ignored(self) -> None:
        assert ignored_variables({"ANTHROPIC_BASE_URL": "https://x.test"}) == (
            "ANTHROPIC_BASE_URL",
        )

    def test_console_profile_variables_are_ignored_only_when_a_key_is_set(self) -> None:
        env = {"ANTHROPIC_PROFILE": "acme", "ANTHROPIC_WORKSPACE_ID": "wrk_1"}
        assert ignored_variables(env) == ()
        with_key = {**env, "ANTHROPIC_API_KEY": PLANTED_KEY}
        assert ignored_variables(with_key) == ("ANTHROPIC_PROFILE", "ANTHROPIC_WORKSPACE_ID")


class TestSecretRedaction:
    @pytest.fixture
    def settings(self) -> AnthropicSettings:
        return load(ANTHROPIC_API_KEY=PLANTED_KEY)

    def test_repr_and_str_hide_the_key(self, settings: AnthropicSettings) -> None:
        for text in (repr(settings), str(settings), repr(settings.api_key), f"{settings}"):
            assert PLANTED_KEY not in text
            assert "**********" in text

    def test_serialization_hides_the_key(self, settings: AnthropicSettings) -> None:
        assert PLANTED_KEY not in settings.model_dump_json()
        assert PLANTED_KEY not in str(settings.model_dump())
        assert PLANTED_KEY not in str(settings.model_dump(mode="json"))

    def test_the_key_is_available_only_on_explicit_request(
        self, settings: AnthropicSettings
    ) -> None:
        assert settings.api_key is not None
        assert settings.api_key.get_secret_value() == PLANTED_KEY

    def test_validation_error_text_never_includes_input_values(self) -> None:
        # Only str/repr are covered: Pydantic keeps inputs in .errors() and .json() by design,
        # which is why application code uses from_env (next test).
        bad = {
            "api_key": PLANTED_KEY + " trailing",
            "base_url": f"https://user:{PLANTED_KEY}@api.anthropic.com",
        }
        with pytest.raises(ValidationError) as caught:
            AnthropicSettings.model_validate(bad)
        for text in (str(caught.value), repr(caught.value)):
            assert PLANTED_KEY not in text

    def test_configuration_errors_never_include_values_or_chain_pydantic(self) -> None:
        with pytest.raises(LLMConfigurationError) as caught:
            load(
                ANTHROPIC_API_KEY=PLANTED_KEY + "\t",
                AGENTIC_SDLC_ANTHROPIC_BASE_URL=f"https://u:{PLANTED_KEY}@x.test",
            )
        assert PLANTED_KEY not in str(caught.value)
        # The ValidationError is not kept as the cause, so a traceback cannot show its input.
        assert caught.value.__cause__ is None
        assert caught.value.__suppress_context__ is True

    def test_pickling_round_trip_keeps_the_key_hidden(self, settings: AnthropicSettings) -> None:
        restored = pickle.loads(pickle.dumps(settings))
        assert restored == settings
        assert PLANTED_KEY not in repr(restored)
