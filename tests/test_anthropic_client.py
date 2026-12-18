"""Offline tests for AnthropicClient, the Anthropic Messages API adapter (ADR-0008).

Every request goes to an ``httpx2.MockTransport``: a local function that records the request
and returns a canned response, so nothing leaves the process. The conftest fixtures remove
ANTHROPIC_* variables and block non-local connections; ``HOME`` is also pointed at an empty
folder so the SDK cannot find a real ``ant auth login`` profile.
"""

import json
import os
import socket
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anthropic
import httpx2
import pytest
from pydantic import SecretStr

from agentic_sdlc.llm.anthropic_client import EFFORT_SUPPORTED_MODELS, AnthropicClient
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
)
from agentic_sdlc.llm.models import (
    LLMMessage,
    LLMRequest,
    MessageRole,
    ReasoningEffort,
    StopReason,
    TokenUsage,
)
from agentic_sdlc.llm.settings import UNSUPPORTED_CREDENTIAL_VARIABLES, AnthropicSettings
from conftest import NetworkAccessBlockedError

PLANTED_KEY = "sk-ant-test-PLANTED-not-real-0000"
ENVIRONMENT_KEY = "sk-ant-test-PLANTED-environment-only-1111"
"""Planted in the process environment; the adapter must only ever use the settings' key."""
CONSOLE_TOKEN = "PLANTED-console-access-token"
PROMPT_TEXT = "Acme Bookstore needs a wishlist feature"
SECRET_DETAIL = "PLANTED-provider-detail"
"""Text placed in provider error bodies; it must never reach our error messages."""

Handler = Callable[[httpx2.Request], httpx2.Response]


@pytest.fixture(autouse=True)
def no_real_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point HOME at an empty folder, so the SDK finds no ``ant auth login`` profile."""
    monkeypatch.setenv("HOME", str(tmp_path))


class Recorder:
    """A mock transport handler that replays responses in order and records requests."""

    def __init__(self, *responses: httpx2.Response) -> None:
        self.responses = list(responses)
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.responses.pop(0)

    @property
    def body(self) -> dict[str, Any]:
        """The JSON body of the only request sent."""
        assert len(self.requests) == 1
        body: dict[str, Any] = json.loads(self.requests[0].content)
        return body


def message_json(
    *,
    content: list[dict[str, Any]] | None = None,
    stop_reason: str | None = "end_turn",
    model: str = "claude-haiku-5-5",
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": "msg_test_0001",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content if content is not None else [{"type": "text", "text": "Stories."}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": usage if usage is not None else {"input_tokens": 12, "output_tokens": 7},
    }


def ok(**kwargs: Any) -> httpx2.Response:
    return httpx2.Response(200, json=message_json(**kwargs), headers={"request-id": "req_ok_1"})


def failure(status: int, *, retry: bool = False) -> httpx2.Response:
    headers = {"request-id": f"req_err_{status}"}
    if retry:
        headers["retry-after-ms"] = "1"  # keeps SDK retries from sleeping in tests
    body = {"type": "error", "error": {"type": "api_error", "message": SECRET_DETAIL}}
    return httpx2.Response(status, json=body, headers=headers)


def write_console_profile(
    home: Path,
    *,
    config: str | None = None,
    name: str = "default",
    token: str = CONSOLE_TOKEN,
    config_dir: Path | None = None,
) -> Path:
    """Write a fake ``ant auth login`` profile and return its configuration directory.

    The profile goes in ``config_dir``, or the SDK's default location under ``home``. It has
    no ``client_id``, so the SDK reads the access token from the file and never tries to
    refresh it over the network.
    """
    config_dir = config_dir or home / ".config" / "anthropic"
    (config_dir / "configs").mkdir(parents=True, exist_ok=True)
    (config_dir / "credentials").mkdir(exist_ok=True)
    profile_config = config or json.dumps(
        {"authentication": {"type": "user_oauth"}, "workspace_id": "wrkspc_acme_test"}
    )
    config_file = config_dir / "configs" / f"{name}.json"
    config_file.write_text(profile_config, encoding="utf-8")
    config_file.chmod(0o644)
    credentials_file = config_dir / "credentials" / f"{name}.json"
    credentials_file.write_text(json.dumps({"access_token": token}), encoding="utf-8")
    credentials_file.chmod(0o600)
    return config_dir


def make_client(
    handler: Handler, *, api_key: str | None = PLANTED_KEY, **settings: Any
) -> AnthropicClient:
    settings.setdefault("max_retries", 0)
    config = AnthropicSettings(
        api_key=SecretStr(api_key) if api_key is not None else None, **settings
    )
    transport = httpx2.MockTransport(handler)
    return AnthropicClient(config, http_client=anthropic.DefaultHttpxClient(transport=transport))


def ask(
    *,
    model: str = "claude-haiku-5-5",
    effort: ReasoningEffort | None = None,
    messages: tuple[LLMMessage, ...] | None = None,
) -> LLMRequest:
    return LLMRequest(
        model=model,
        system="You write user stories.",
        messages=messages or (LLMMessage(role=MessageRole.USER, content=PROMPT_TEXT),),
        max_tokens=500,
        effort=effort,
    )


def assert_safe(error: BaseException) -> None:
    """The error text contains no credential, provider detail or prompt."""
    for text in (str(error), repr(error)):
        assert PLANTED_KEY not in text
        assert "Bearer" not in text
        assert SECRET_DETAIL not in text
        assert PROMPT_TEXT not in text


class TestRequest:
    def test_sends_one_messages_request_to_the_configured_url(self) -> None:
        recorder = Recorder(ok())
        make_client(recorder).complete(ask())
        assert len(recorder.requests) == 1
        assert recorder.requests[0].method == "POST"
        assert str(recorder.requests[0].url) == "https://api.anthropic.com/v1/messages"

    def test_uses_the_request_values(self) -> None:
        recorder = Recorder(ok())
        make_client(recorder, model="claude-other", max_tokens=9_000).complete(ask())
        assert recorder.body["model"] == "claude-haiku-5-5"
        assert recorder.body["max_tokens"] == 500
        assert recorder.body["system"] == "You write user stories."
        assert recorder.body["messages"] == [{"role": "user", "content": PROMPT_TEXT}]

    def test_sends_a_whole_conversation_in_order(self) -> None:
        recorder = Recorder(ok())
        conversation = (
            LLMMessage(role=MessageRole.USER, content="first"),
            LLMMessage(role=MessageRole.ASSISTANT, content="reply"),
            LLMMessage(role=MessageRole.USER, content="second"),
        )
        make_client(recorder).complete(ask(messages=conversation))
        assert [m["role"] for m in recorder.body["messages"]] == ["user", "assistant", "user"]

    def test_sends_no_thinking_sampling_tools_or_streaming(self) -> None:
        recorder = Recorder(ok())
        make_client(recorder).complete(ask(effort=ReasoningEffort.LOW))
        for field in ("thinking", "temperature", "top_p", "top_k", "tools", "stream"):
            assert field not in recorder.body

    def test_uses_a_custom_base_url(self) -> None:
        recorder = Recorder(ok())
        client = make_client(recorder, base_url="https://llm-proxy.acme-bookstore.test")
        client.complete(ask())
        assert recorder.requests[0].url.host == "llm-proxy.acme-bookstore.test"

    def test_ignores_anthropic_base_url(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://elsewhere.example.test")
        recorder = Recorder(ok())
        make_client(recorder).complete(ask())
        assert recorder.requests[0].url.host == "api.anthropic.com"


class TestEffort:
    @pytest.mark.parametrize("level", list(ReasoningEffort))
    def test_is_sent_to_a_supported_model(self, level: ReasoningEffort) -> None:
        recorder = Recorder(ok())
        make_client(recorder).complete(ask(effort=level))
        assert recorder.body["output_config"] == {"effort": level.value}

    def test_is_omitted_for_an_unlisted_model(self) -> None:
        recorder = Recorder(ok(model="claude-unlisted"))
        make_client(recorder).complete(ask(model="claude-unlisted", effort=ReasoningEffort.HIGH))
        assert "output_config" not in recorder.body

    def test_is_omitted_when_the_request_has_none(self) -> None:
        recorder = Recorder(ok())
        make_client(recorder).complete(ask(effort=None))
        assert "output_config" not in recorder.body

    def test_supported_models_list_starts_with_haiku_5_5(self) -> None:
        assert frozenset({"claude-haiku-5-5"}) == EFFORT_SUPPORTED_MODELS


class TestCredentials:
    def test_the_api_key_is_sent_as_the_only_credential(self) -> None:
        recorder = Recorder(ok())
        make_client(recorder).complete(ask())
        headers = recorder.requests[0].headers
        assert headers["authorization"] == f"Bearer {PLANTED_KEY}"
        assert "x-api-key" not in headers

    @pytest.mark.parametrize("name", UNSUPPORTED_CREDENTIAL_VARIABLES)
    def test_unsupported_variables_are_rejected_at_construction(
        self, name: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(name, "PLANTED-unsupported-value")
        recorder = Recorder()
        with pytest.raises(LLMConfigurationError, match=name) as caught:
            make_client(recorder)
        assert "PLANTED-unsupported-value" not in str(caught.value)
        assert_safe(caught.value)
        assert recorder.requests == []

    def test_no_key_and_no_profile_is_a_configuration_error(self) -> None:
        recorder = Recorder()
        with pytest.raises(LLMConfigurationError, match="No credentials"):
            make_client(recorder, api_key=None)
        assert recorder.requests == []

    def test_construction_makes_no_request(self) -> None:
        recorder = Recorder()
        make_client(recorder)
        assert recorder.requests == []

    def test_the_settings_key_is_used_rather_than_an_environment_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", ENVIRONMENT_KEY)
        recorder = Recorder(ok())
        make_client(recorder).complete(ask())
        assert recorder.requests[0].headers["authorization"] == f"Bearer {PLANTED_KEY}"
        assert ENVIRONMENT_KEY not in str(recorder.requests[0].headers)

    def test_an_environment_key_is_not_used_when_settings_have_no_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Regression: the SDK reads ANTHROPIC_API_KEY itself when it is given no credential.
        monkeypatch.setenv("ANTHROPIC_API_KEY", ENVIRONMENT_KEY)
        recorder = Recorder(ok())
        with pytest.raises(LLMConfigurationError, match="No credentials") as caught:
            make_client(recorder, api_key=None).complete(ask())
        assert recorder.requests == []
        assert ENVIRONMENT_KEY not in str(caught.value)
        assert ENVIRONMENT_KEY not in repr(caught.value)


class TestConsoleAuthentication:
    """The ``ant auth login`` path: settings have no key and a profile exists on disk."""

    def test_the_profile_token_is_sent(self, tmp_path: Path) -> None:
        write_console_profile(tmp_path)
        recorder = Recorder(ok())
        make_client(recorder, api_key=None).complete(ask())
        headers = recorder.requests[0].headers
        assert headers["authorization"] == f"Bearer {CONSOLE_TOKEN}"
        assert headers["anthropic-workspace-id"] == "wrkspc_acme_test"
        assert "oauth-2025-04-20" in headers["anthropic-beta"]
        assert "x-api-key" not in headers

    def test_an_environment_key_is_ignored_in_favour_of_the_profile(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        write_console_profile(tmp_path)
        monkeypatch.setenv("ANTHROPIC_API_KEY", ENVIRONMENT_KEY)
        recorder = Recorder(ok())
        make_client(recorder, api_key=None).complete(ask())
        headers = recorder.requests[0].headers
        assert headers["authorization"] == f"Bearer {CONSOLE_TOKEN}"
        assert ENVIRONMENT_KEY not in str(headers)

    def test_the_configured_base_url_wins_over_the_profile_base_url(self, tmp_path: Path) -> None:
        config = json.dumps(
            {"authentication": {"type": "user_oauth"}, "base_url": "https://profile.example.test"}
        )
        write_console_profile(tmp_path, config=config)
        recorder = Recorder(ok())
        make_client(recorder, api_key=None).complete(ask())
        assert recorder.requests[0].url.host == "api.anthropic.com"

    def test_anthropic_profile_selects_a_named_profile(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config_dir = write_console_profile(tmp_path, token="PLANTED-default-token")
        write_console_profile(tmp_path, name="work", token="PLANTED-work-token")
        write_console_profile(tmp_path, name="team", token="PLANTED-team-token")
        # The variable wins over the active_config pointer file.
        (config_dir / "active_config").write_text("team\n", encoding="utf-8")
        monkeypatch.setenv("ANTHROPIC_PROFILE", "work")
        recorder = Recorder(ok())
        make_client(recorder, api_key=None).complete(ask())
        assert recorder.requests[0].headers["authorization"] == "Bearer PLANTED-work-token"

    def test_the_active_config_pointer_selects_a_profile(self, tmp_path: Path) -> None:
        config_dir = write_console_profile(tmp_path, token="PLANTED-default-token")
        write_console_profile(tmp_path, name="team", token="PLANTED-team-token")
        (config_dir / "active_config").write_text("team\n", encoding="utf-8")
        recorder = Recorder(ok())
        make_client(recorder, api_key=None).complete(ask())
        assert recorder.requests[0].headers["authorization"] == "Bearer PLANTED-team-token"

    def test_anthropic_config_dir_selects_a_non_default_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        write_console_profile(tmp_path, token="PLANTED-home-token")
        custom_dir = write_console_profile(
            tmp_path, token="PLANTED-custom-dir-token", config_dir=tmp_path / "custom-config"
        )
        monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(custom_dir))
        recorder = Recorder(ok())
        make_client(recorder, api_key=None).complete(ask())
        assert recorder.requests[0].headers["authorization"] == "Bearer PLANTED-custom-dir-token"

    def test_a_broken_profile_is_a_configuration_error(self, tmp_path: Path) -> None:
        write_console_profile(tmp_path, config="not json")
        recorder = Recorder()
        with pytest.raises(LLMConfigurationError, match="Could not load") as caught:
            make_client(recorder, api_key=None)
        assert recorder.requests == []
        assert str(tmp_path) not in str(caught.value)


class TestResponse:
    def test_maps_text_model_stop_reason_and_request_id(self) -> None:
        response = make_client(Recorder(ok())).complete(ask())
        assert response.text == "Stories."
        assert response.model == "claude-haiku-5-5"
        assert response.stop_reason is StopReason.END_TURN
        assert response.request_id == "req_ok_1"

    def test_stop_sequence_is_usable(self) -> None:
        response = make_client(Recorder(ok(stop_reason="stop_sequence"))).complete(ask())
        assert response.stop_reason is StopReason.STOP_SEQUENCE

    def test_joins_text_blocks_and_skips_thinking_blocks(self) -> None:
        content = [
            {"type": "thinking", "thinking": "", "signature": "sig_1"},
            {"type": "text", "text": "As a reader, "},
            {"type": "text", "text": "I want a wishlist."},
        ]
        response = make_client(Recorder(ok(content=content))).complete(ask())
        assert response.text == "As a reader, I want a wishlist."

    def test_maps_all_four_usage_counts(self) -> None:
        usage = {
            "input_tokens": 100,
            "output_tokens": 40,
            "cache_read_input_tokens": 300,
            "cache_creation_input_tokens": 50,
        }
        response = make_client(Recorder(ok(usage=usage))).complete(ask())
        assert response.usage == TokenUsage(**usage)
        assert response.usage.total_tokens == 490

    def test_missing_cache_counts_become_zero(self) -> None:
        usage = {"input_tokens": 5, "output_tokens": 3, "cache_read_input_tokens": None}
        response = make_client(Recorder(ok(usage=usage))).complete(ask())
        assert response.usage == TokenUsage(input_tokens=5, output_tokens=3)

    def test_satisfies_the_llm_client_protocol(self) -> None:
        client: LLMClient = make_client(Recorder(ok()))
        assert client.complete(ask()).text == "Stories."


class TestStopReasons:
    USAGE = {"input_tokens": 20, "output_tokens": 500}

    @pytest.mark.parametrize("reason", ["max_tokens", "model_context_window_exceeded"])
    def test_truncation_is_an_error_that_keeps_usage_and_request_id(self, reason: str) -> None:
        recorder = Recorder(ok(stop_reason=reason, usage=self.USAGE))
        with pytest.raises(LLMOutputTruncatedError) as caught:
            make_client(recorder).complete(ask())
        assert caught.value.usage == TokenUsage(**self.USAGE)
        assert caught.value.request_id == "req_ok_1"

    def test_refusal_is_an_error_that_keeps_usage_and_request_id(self) -> None:
        content = [{"type": "text", "text": "PLANTED-refusal-text"}]
        recorder = Recorder(ok(stop_reason="refusal", content=content, usage=self.USAGE))
        with pytest.raises(LLMRefusalError) as caught:
            make_client(recorder).complete(ask())
        assert caught.value.usage == TokenUsage(**self.USAGE)
        assert caught.value.request_id == "req_ok_1"
        assert "PLANTED-refusal-text" not in str(caught.value)

    @pytest.mark.parametrize("reason", ["tool_use", "pause_turn", None, "brand_new_reason"])
    def test_other_stop_reasons_are_response_errors(self, reason: str | None) -> None:
        with pytest.raises(LLMResponseError, match="unexpected reason") as caught:
            make_client(Recorder(ok(stop_reason=reason))).complete(ask())
        assert not isinstance(caught.value, LLMRefusalError | LLMOutputTruncatedError)

    @pytest.mark.parametrize(
        "content",
        [
            [],
            [{"type": "text", "text": "  \n"}],
            [{"type": "thinking", "thinking": "", "signature": "s"}],
        ],
    )
    def test_no_usable_text_is_a_response_error(self, content: list[dict[str, Any]]) -> None:
        with pytest.raises(LLMResponseError, match="no text"):
            make_client(Recorder(ok(content=content))).complete(ask())

    def test_an_invalid_model_id_in_the_response_is_not_echoed(self) -> None:
        recorder = Recorder(ok(model="model with spaces PLANTED"))
        with pytest.raises(LLMResponseError) as caught:
            make_client(recorder).complete(ask())
        assert "PLANTED" not in str(caught.value)
        assert caught.value.__cause__ is None


class TestErrors:
    @pytest.mark.parametrize(
        ("status", "expected"),
        [
            (400, LLMRequestError),
            (401, LLMAuthenticationError),
            (402, LLMRequestError),
            (403, LLMAuthenticationError),
            (404, LLMModelNotFoundError),
            (408, LLMTimeoutError),
            (409, LLMRequestError),
            (413, LLMRequestError),
            (418, LLMRequestError),
            (422, LLMRequestError),
            (429, LLMRateLimitError),
            (500, LLMServiceError),
            (503, LLMServiceError),
            (529, LLMServiceError),
        ],
    )
    def test_status_codes_map_to_typed_errors(self, status: int, expected: type[LLMError]) -> None:
        with pytest.raises(LLMError) as caught:
            make_client(Recorder(failure(status))).complete(ask())
        error = caught.value
        assert type(error) is expected
        assert error.status_code == status
        assert error.request_id == f"req_err_{status}"
        assert isinstance(error.__cause__, anthropic.APIStatusError)
        assert_safe(error)

    def test_payment_required_has_a_billing_message(self) -> None:
        with pytest.raises(LLMRequestError, match="billing"):
            make_client(Recorder(failure(402))).complete(ask())

    def test_a_timeout_maps_to_a_timeout_error(self) -> None:
        def handler(request: httpx2.Request) -> httpx2.Response:
            raise httpx2.ReadTimeout(f"timed out {SECRET_DETAIL}", request=request)

        with pytest.raises(LLMTimeoutError) as caught:
            make_client(handler).complete(ask())
        assert isinstance(caught.value.__cause__, anthropic.APITimeoutError)
        assert_safe(caught.value)

    def test_a_connection_failure_maps_to_a_connection_error(self) -> None:
        def handler(request: httpx2.Request) -> httpx2.Response:
            raise httpx2.ConnectError(f"refused {SECRET_DETAIL}", request=request)

        with pytest.raises(LLMConnectionError) as caught:
            make_client(handler).complete(ask())
        assert not isinstance(caught.value, LLMTimeoutError)
        assert isinstance(caught.value.__cause__, anthropic.APIConnectionError)
        assert_safe(caught.value)

    def test_an_unreadable_body_is_never_returned_as_a_response(self) -> None:
        bad = httpx2.Response(200, content=b"not json", headers={"content-type": "text/plain"})
        with pytest.raises(LLMError) as caught:
            make_client(Recorder(bad)).complete(ask())
        assert_safe(caught.value)

    def test_no_sdk_exception_escapes(self) -> None:
        for status in (400, 401, 429, 500):
            with pytest.raises(LLMError):
                make_client(Recorder(failure(status))).complete(ask())


class TestRetries:
    def test_sdk_retries_up_to_the_configured_count_then_succeeds(self) -> None:
        recorder = Recorder(failure(529, retry=True), failure(529, retry=True), ok())
        response = make_client(recorder, max_retries=2).complete(ask())
        assert response.text == "Stories."
        assert len(recorder.requests) == 3

    def test_gives_up_after_the_configured_count(self) -> None:
        recorder = Recorder(*(failure(429, retry=True) for _ in range(3)))
        with pytest.raises(LLMRateLimitError):
            make_client(recorder, max_retries=2).complete(ask())
        assert len(recorder.requests) == 3

    def test_zero_retries_sends_one_request(self) -> None:
        recorder = Recorder(failure(503, retry=True))
        with pytest.raises(LLMServiceError):
            make_client(recorder, max_retries=0).complete(ask())
        assert len(recorder.requests) == 1

    def test_client_errors_are_not_retried(self) -> None:
        recorder = Recorder(failure(400, retry=True), ok())
        with pytest.raises(LLMRequestError):
            make_client(recorder, max_retries=2).complete(ask())
        assert len(recorder.requests) == 1


class TestLifecycle:
    def test_closing_releases_the_http_client(self) -> None:
        http_client = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(Recorder(ok())))
        settings = AnthropicSettings(api_key=SecretStr(PLANTED_KEY))
        with AnthropicClient(settings, http_client=http_client) as client:
            client.complete(ask())
        assert http_client.is_closed


class TestSafetyFixtures:
    def test_anthropic_variables_are_removed(self) -> None:
        assert not [name for name in os.environ if name.startswith("ANTHROPIC_")]

    def test_non_local_connections_are_blocked(self, network_guard: list[str]) -> None:
        with socket.socket() as sock, pytest.raises(NetworkAccessBlockedError):
            sock.connect(("192.0.2.1", 443))  # a documentation-only address
        assert network_guard
        network_guard.clear()  # the block was expected; don't fail this test at teardown

    def test_non_local_name_lookups_are_blocked(self, network_guard: list[str]) -> None:
        with pytest.raises(NetworkAccessBlockedError):
            socket.getaddrinfo("api.anthropic.com", 443)
        network_guard.clear()
