"""Tests for the ``agentic-sdlc`` command: ``ask``, ``check``, exit codes and the run log.

Every test is offline. ``ask`` tests inject a ``FakeLLMClient`` through ``client_factory``;
``check`` tests also build the real ``AnthropicClient``, which makes no request when created.
The autouse fixtures in ``conftest.py`` remove ``ANTHROPIC_*`` variables and fail any test
that opens a non-local connection.
"""

import json
import logging
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from agentic_sdlc import cli
from agentic_sdlc.agents.requirements import REQUIREMENTS_PROMPT
from agentic_sdlc.cli import ExitCode, main, safe_text
from agentic_sdlc.llm.errors import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMConnectionError,
    LLMError,
    LLMModelNotFoundError,
    LLMOutputTruncatedError,
    LLMRateLimitError,
    LLMRefusalError,
    LLMServiceError,
    LLMTimeoutError,
)
from agentic_sdlc.llm.fake import FakeLLMClient
from agentic_sdlc.llm.models import (
    LLMMessage,
    LLMRequest,
    LLMResponse,
    MessageRole,
    StopReason,
    TokenUsage,
)
from agentic_sdlc.llm.settings import AnthropicSettings

IDEA = "Acme Bookstore needs a wishlist feature"
STORIES = "## Summary\nReaders can save books to a wishlist.\n"
USAGE = TokenUsage(
    input_tokens=812, output_tokens=640, cache_read_input_tokens=5, cache_creation_input_tokens=3
)
PLANTED_KEY = "sk-ant-PLANTED-cli-key-0123456789"

LOG_FIELDS = {
    "ts",
    "level",
    "event",
    "command",
    "role",
    "prompt_version",
    "model_requested",
    "model",
    "outcome",
    "llm_request_attempted",
    "stop_reason",
    "error_type",
    "status_code",
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
    "total_tokens",
    "duration_ms",
    "request_id",
    "exit_code",
}


def response(text: str = STORIES, **overrides: Any) -> LLMResponse:
    values: dict[str, Any] = {
        "text": text,
        "model": "claude-haiku-5-5",
        "stop_reason": StopReason.END_TURN,
        "usage": USAGE,
        "request_id": "req_cli_1",
    }
    values.update(overrides)
    return LLMResponse(**values)


class ClosableFake:
    """Wraps ``FakeLLMClient`` with the ``close()`` the CLI calls, and records it."""

    def __init__(self, fake: FakeLLMClient) -> None:
        self.fake = fake
        self.closed = False

    def complete(self, request: LLMRequest) -> LLMResponse:
        return self.fake.complete(request)

    def count_input_tokens(self, request: LLMRequest) -> int:
        return self.fake.count_input_tokens(request)

    def close(self) -> None:
        self.closed = True


class Factory:
    """A ``client_factory`` that returns one ``ClosableFake`` and records the settings."""

    def __init__(self, *outcomes: LLMResponse | LLMError) -> None:
        self.client = ClosableFake(FakeLLMClient(outcomes))
        self.settings: list[AnthropicSettings] = []

    def __call__(self, settings: AnthropicSettings) -> ClosableFake:
        self.settings.append(settings)
        return self.client

    @property
    def requests(self) -> tuple[LLMRequest, ...]:
        return self.client.fake.requests


class Result:
    def __init__(self, code: int, out: str, err: str) -> None:
        self.code, self.out, self.err = code, out, err

    @property
    def records(self) -> list[dict[str, Any]]:
        """The JSON log records on stderr."""
        return [json.loads(line) for line in self.err.splitlines() if line.startswith("{")]

    @property
    def record(self) -> dict[str, Any]:
        records = self.records
        assert len(records) == 1, records
        return records[0]


@pytest.fixture(autouse=True)
def no_real_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point HOME at an empty folder, so the SDK never finds the developer's own profile."""
    monkeypatch.setenv("HOME", str(tmp_path))


@pytest.fixture
def run(capsys: pytest.CaptureFixture[str]) -> Callable[..., Result]:
    def invoke(*argv: str, factory: Any = None) -> Result:
        kwargs = {} if factory is None else {"client_factory": factory}
        code = main(list(argv), **kwargs)
        captured = capsys.readouterr()
        return Result(code, captured.out, captured.err)

    return invoke


def write_console_profile(home: Path) -> None:
    """A minimal fake ``ant auth login`` profile; it is never used to send a request."""
    config_dir = home / ".config" / "anthropic"
    (config_dir / "configs").mkdir(parents=True)
    (config_dir / "credentials").mkdir()
    (config_dir / "configs" / "default.json").write_text(
        json.dumps({"authentication": {"type": "user_oauth"}}), encoding="utf-8"
    )
    credentials = config_dir / "credentials" / "default.json"
    credentials.write_text(json.dumps({"access_token": "PLANTED-token"}), encoding="utf-8")
    credentials.chmod(0o600)


class TestParser:
    def test_help_exits_zero_and_lists_both_commands(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit) as exit_info:
            main(["--help"])
        assert exit_info.value.code == 0
        out = capsys.readouterr().out
        assert "ask" in out and "check" in out and "exit codes" in out

    def test_version(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exit_info:
            main(["--version"])
        assert exit_info.value.code == 0
        assert capsys.readouterr().out.startswith("agentic-sdlc ")

    def test_no_command_prints_help_to_stderr_and_exits_2(self, run: Any) -> None:
        result = run()
        assert result.code == ExitCode.USAGE_ERROR == 2
        assert "usage: agentic-sdlc" in result.err
        assert result.records == []

    @pytest.mark.parametrize(
        "argv",
        [["ask"], ["ask", "Acme", "wishlist"], ["deploy"], ["check", "extra"]],
        ids=["missing-idea", "unquoted-idea", "unknown-command", "extra-argument"],
    )
    def test_usage_errors_exit_2_without_a_record(
        self, argv: list[str], capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit) as exit_info:
            main(argv, client_factory=Factory())
        assert exit_info.value.code == 2
        assert not [line for line in capsys.readouterr().err.splitlines() if line.startswith("{")]


class TestAskSuccess:
    def test_prints_the_requirements_and_token_usage(self, run: Any) -> None:
        result = run("ask", IDEA, factory=Factory(response()))
        assert result.code == ExitCode.OK
        assert result.out.startswith(STORIES)
        assert (
            "Tokens: input 812, output 640, total 1,460 (cache read 5, cache write 3)" in result.out
        )
        assert "Model: claude-haiku-5-5 | Prompt: requirements-v1 | Request ID: req_cli_1" in (
            result.out
        )

    def test_sends_one_request_built_from_the_settings(
        self, run: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AGENTIC_SDLC_LLM_MODEL", "claude-test-model")
        monkeypatch.setenv("AGENTIC_SDLC_LLM_MAX_TOKENS", "1234")
        monkeypatch.setenv("AGENTIC_SDLC_LLM_EFFORT", "low")
        factory = Factory(response())
        run("ask", f"  {IDEA}  ", factory=factory)
        assert len(factory.requests) == 1
        request = factory.requests[0]
        assert (request.model, request.max_tokens, request.effort) == (
            "claude-test-model",
            1234,
            "low",
        )
        assert request.system == REQUIREMENTS_PROMPT
        idea = LLMMessage(role=MessageRole.USER, content=f"<idea>{IDEA}</idea>")
        assert request.messages == (idea,)
        assert factory.settings[0].model == "claude-test-model"

    def test_closes_the_client(self, run: Any) -> None:
        factory = Factory(response())
        run("ask", IDEA, factory=factory)
        assert factory.client.closed

    def test_writes_one_success_record(self, run: Any) -> None:
        record = run("ask", IDEA, factory=Factory(response())).record
        assert record == record | {
            "level": "INFO",
            "event": "agent_run",
            "command": "ask",
            "role": "requirements_agent",
            "prompt_version": "requirements-v1",
            "model_requested": "claude-haiku-5-5",
            "model": "claude-haiku-5-5",
            "outcome": "success",
            "llm_request_attempted": True,
            "stop_reason": "end_turn",
            "error_type": None,
            "status_code": None,
            "input_tokens": 812,
            "output_tokens": 640,
            "cache_read_input_tokens": 5,
            "cache_creation_input_tokens": 3,
            "total_tokens": USAGE.total_tokens,
            "request_id": "req_cli_1",
            "exit_code": 0,
        }
        assert isinstance(record["duration_ms"], int) and record["duration_ms"] >= 0

    def test_records_a_stop_sequence(self, run: Any) -> None:
        factory = Factory(response(stop_reason=StopReason.STOP_SEQUENCE))
        assert run("ask", IDEA, factory=factory).record["stop_reason"] == "stop_sequence"

    def test_omits_a_missing_request_id(self, run: Any) -> None:
        result = run("ask", IDEA, factory=Factory(response(request_id=None)))
        assert "Request ID" not in result.out
        assert result.record["request_id"] is None


class TestAskInputAndConfigurationErrors:
    def test_an_invalid_idea_exits_4_and_sends_no_request(self, run: Any) -> None:
        factory = Factory(response())
        result = run("ask", "PLANTED-idea\nwith a line break", factory=factory)
        assert result.code == ExitCode.INVALID_INPUT == 4
        assert factory.requests == ()
        assert factory.client.closed
        assert "Error: The feature idea must be 3 to 500 characters" in result.err
        assert "PLANTED" not in result.out + result.err
        record = result.record
        assert (record["outcome"], record["llm_request_attempted"]) == ("input_error", False)
        assert (record["error_type"], record["exit_code"]) == ("InvalidIdeaError", 4)
        assert record["role"] == "requirements_agent"
        assert record["input_tokens"] is None and record["stop_reason"] is None

    def test_invalid_settings_exit_3_before_any_client_is_created(
        self, run: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AGENTIC_SDLC_LLM_MAX_TOKENS", "999999")
        factory = Factory(response())
        result = run("ask", IDEA, factory=factory)
        assert result.code == ExitCode.CONFIGURATION_ERROR == 3
        assert factory.settings == []
        assert "AGENTIC_SDLC_LLM_MAX_TOKENS" in result.err and "999999" not in result.err
        record = result.record
        assert (record["outcome"], record["llm_request_attempted"]) == (
            "configuration_error",
            False,
        )
        assert (record["role"], record["model_requested"], record["duration_ms"]) == (
            None,
            None,
            None,
        )
        assert (record["error_type"], record["exit_code"]) == ("LLMConfigurationError", 3)

    def test_an_unsupported_credential_variable_is_named_but_not_shown(
        self, run: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "PLANTED-auth-token")
        result = run("ask", IDEA, factory=Factory(response()))
        assert result.code == ExitCode.CONFIGURATION_ERROR
        assert "ANTHROPIC_AUTH_TOKEN" in result.err
        assert "PLANTED" not in result.out + result.err

    @pytest.mark.parametrize("variable", cli.CONTENT_EXPOSING_VARIABLES)
    def test_sdk_content_logging_variables_are_rejected(
        self, variable: str, run: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(variable, "debug" if variable == "ANTHROPIC_LOG" else "content")
        factory = Factory(response())
        result = run("ask", IDEA, factory=factory)
        assert result.code == ExitCode.CONFIGURATION_ERROR
        assert factory.settings == [] and factory.requests == ()
        assert f"{variable} is set" in result.err
        assert result.record["outcome"] == "configuration_error"

    def test_a_client_that_cannot_be_created_exits_3(self, run: Any) -> None:
        def failing_factory(settings: AnthropicSettings) -> ClosableFake:
            raise LLMConfigurationError("No credentials found: set ANTHROPIC_API_KEY.")

        result = run("ask", IDEA, factory=failing_factory)
        assert result.code == ExitCode.CONFIGURATION_ERROR
        assert "Error: No credentials found" in result.err
        record = result.record
        assert (record["model_requested"], record["role"]) == ("claude-haiku-5-5", None)
        assert record["llm_request_attempted"] is False


class TestAskLLMErrors:
    @pytest.mark.parametrize(
        ("error", "status_code"),
        [
            (LLMAuthenticationError("Rejected credentials.", status_code=401), 401),
            (LLMModelNotFoundError("No such model.", status_code=404), 404),
            (LLMRateLimitError("Rate limited.", request_id="req_rl", status_code=429), 429),
            (LLMServiceError("Overloaded.", status_code=529), 529),
            (LLMTimeoutError("Timed out."), None),
            (LLMConnectionError("Could not reach the service."), None),
        ],
        ids=lambda value: type(value).__name__ if isinstance(value, LLMError) else None,
    )
    def test_exit_1_with_the_fixed_message(
        self, error: LLMError, status_code: int | None, run: Any
    ) -> None:
        factory = Factory(error)
        result = run("ask", IDEA, factory=factory)
        assert result.code == ExitCode.LLM_ERROR == 1
        assert result.out == ""
        assert f"Error: {error.message}" in result.err
        assert factory.client.closed
        record = result.record
        assert record["level"] == "ERROR"
        assert (record["outcome"], record["llm_request_attempted"]) == ("llm_error", True)
        assert (record["error_type"], record["status_code"]) == (type(error).__name__, status_code)
        assert record["request_id"] == error.request_id
        assert record["stop_reason"] is None and record["input_tokens"] is None

    @pytest.mark.parametrize(
        "error_type", [LLMRefusalError, LLMOutputTruncatedError], ids=lambda t: t.__name__
    )
    def test_billed_usage_of_a_failed_request_is_shown_and_logged(
        self, error_type: type[LLMError], run: Any
    ) -> None:
        error = error_type("Not usable.", request_id="req_bill", usage=USAGE)
        result = run("ask", IDEA, factory=Factory(error))
        assert result.code == ExitCode.LLM_ERROR
        assert "Request ID: req_bill" in result.err
        assert "Tokens: input 812, output 640, total 1,460" in result.err
        assert "may still be billed" in result.err
        record = result.record
        assert (record["input_tokens"], record["total_tokens"]) == (812, USAGE.total_tokens)
        # The stop reason is not inferred from the error class; error_type says what happened.
        assert (record["stop_reason"], record["error_type"]) == (None, error_type.__name__)


class RaisingClient(ClosableFake):
    def __init__(self, error: BaseException) -> None:
        super().__init__(FakeLLMClient())
        self.error = error

    def complete(self, request: LLMRequest) -> LLMResponse:
        raise self.error


class TestAskInterruptionsAndUnexpectedErrors:
    def test_ctrl_c_during_the_request_exits_130_without_a_traceback(self, run: Any) -> None:
        client = RaisingClient(KeyboardInterrupt())
        result = run("ask", IDEA, factory=lambda settings: client)
        assert result.code == ExitCode.INTERRUPTED == 130
        assert "Cancelled." in result.err and "Traceback" not in result.err
        assert client.closed
        record = result.record
        assert (record["outcome"], record["error_type"]) == ("interrupted", "KeyboardInterrupt")
        assert record["llm_request_attempted"] is None  # unknown whether it was sent
        assert record["duration_ms"] is not None

    def test_ctrl_c_before_the_request_records_no_attempt(self, run: Any) -> None:
        def interrupted_factory(settings: AnthropicSettings) -> ClosableFake:
            raise KeyboardInterrupt

        record = run("ask", IDEA, factory=interrupted_factory).record
        assert (record["outcome"], record["llm_request_attempted"]) == ("interrupted", False)

    def test_an_unexpected_error_exits_70_with_its_type_only(self, run: Any) -> None:
        client = RaisingClient(RuntimeError("PLANTED internal detail"))
        result = run("ask", IDEA, factory=lambda settings: client)
        assert result.code == ExitCode.INTERNAL_ERROR == 70
        assert "unexpected internal error (RuntimeError)" in result.err
        assert "PLANTED" not in result.out + result.err
        assert "Traceback" not in result.err
        assert client.closed
        record = result.record
        assert (record["outcome"], record["error_type"]) == ("internal_error", "RuntimeError")
        assert record["llm_request_attempted"] is None

    def test_a_failing_close_does_not_change_the_outcome(self, run: Any) -> None:
        class BadClose(ClosableFake):
            def close(self) -> None:
                raise OSError("PLANTED close failure")

        client = BadClose(FakeLLMClient([response()]))
        result = run("ask", IDEA, factory=lambda settings: client)
        assert result.code == ExitCode.OK
        assert result.record["outcome"] == "success"
        assert "PLANTED" not in result.err


def json_handlers() -> list[logging.Handler]:
    """The CLI's own handlers still attached. pytest adds capture handlers of its own."""
    return [h for h in cli.logger.handlers if isinstance(h.formatter, cli.JsonLineFormatter)]


class TestRunLog:
    def test_the_record_has_exactly_the_allowed_fields_and_plain_values(self, run: Any) -> None:
        for factory in (Factory(response()), Factory(LLMRateLimitError("Limited."))):
            record = run("ask", IDEA, factory=factory).record
            assert set(record) == LOG_FIELDS
            assert all(isinstance(value, str | int | bool | None) for value in record.values())

    def test_the_timestamp_is_utc_iso_8601(self, run: Any) -> None:
        timestamp = run("ask", IDEA, factory=Factory(response())).record["ts"]
        assert timestamp.endswith("Z") and "T" in timestamp

    def test_each_invocation_writes_exactly_one_record(self, run: Any) -> None:
        first = run("ask", IDEA, factory=Factory(response()))
        second = run("ask", "ab", factory=Factory())
        assert len(first.records) == 1 and len(second.records) == 1
        assert not json_handlers()

    def test_check_writes_no_record(self, run: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", PLANTED_KEY)
        assert run("check").records == []

    def test_the_handler_is_removed_even_after_an_internal_error(self, run: Any) -> None:
        run("ask", IDEA, factory=lambda settings: RaisingClient(RuntimeError("x")))
        assert not json_handlers()

    def test_the_root_logger_is_left_untouched(self, run: Any) -> None:
        root = logging.getLogger()
        handlers, level = list(root.handlers), root.level
        run("ask", IDEA, factory=Factory(response()))
        assert (root.handlers, root.level) == (handlers, level)
        assert cli.logger.propagate is False

    def test_control_characters_in_values_are_escaped_on_one_ascii_line(self, run: Any) -> None:
        result = run("ask", IDEA, factory=Factory(response(request_id="req\x1b[31m\nx")))
        lines = [line for line in result.err.splitlines() if line.startswith("{")]
        assert len(lines) == 1 and lines[0].isascii() and "\x1b" not in lines[0]
        assert result.record["request_id"] == "req\x1b[31m\nx"

    def test_the_formatter_ignores_the_message_and_exception_text(self) -> None:
        record = logging.LogRecord(
            "agentic_sdlc.cli", logging.ERROR, __file__, 1, "PLANTED %s", ("message",), None
        )
        try:
            raise ValueError("PLANTED exception")
        except ValueError:
            import sys

            record.exc_info = sys.exc_info()
        line = cli.JsonLineFormatter().format(record)
        assert "PLANTED" not in line
        assert set(json.loads(line)) == {"ts", "level", "event", "command"}


class TestSensitiveData:
    """Planted markers in the key, idea, prompt and output never reach places they must not."""

    def test_success(self, run: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", PLANTED_KEY)
        idea = "PLANTEDIDEA wishlist for Acme"
        result = run("ask", idea, factory=Factory(response("PLANTEDOUTPUT stories")))
        assert "PLANTEDOUTPUT stories" in result.out  # the answer itself is the output
        for secret in (PLANTED_KEY, "PLANTEDIDEA", REQUIREMENTS_PROMPT[:60]):
            assert secret not in result.out + result.err
        assert "PLANTEDOUTPUT" not in result.err  # never in the log

    @pytest.mark.parametrize(
        "outcome",
        [
            LLMRefusalError("Declined.", usage=USAGE),
            LLMAuthenticationError("Rejected."),
        ],
        ids=["refusal", "authentication"],
    )
    def test_failures(self, outcome: LLMError, run: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", PLANTED_KEY)
        result = run("ask", "PLANTEDIDEA wishlist", factory=Factory(outcome))
        for secret in (PLANTED_KEY, "PLANTEDIDEA", REQUIREMENTS_PROMPT[:60]):
            assert secret not in result.out + result.err


class TestSafeText:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("red \x1b[31mtext\x1b[0m", "red [31mtext[0m"),
            ("bell\x07 and null\x00", "bell and null"),
            ("over\rwrite", "overwrite"),
            ("C1 \x9b31m csi", "C1 31m csi"),
            ("rtl \u202eevil\u202c", "rtl evil"),
            ("isolate \u2066x\u2069", "isolate x"),
            ("lone \ud800 surrogate", "lone  surrogate"),
        ],
    )
    def test_removes_terminal_controls(self, raw: str, expected: str) -> None:
        assert safe_text(raw) == expected

    @pytest.mark.parametrize(
        "text",
        [
            "## Summary\n- Given a reader,\twhen ...",
            "Café ñandú 你好 مرحبا",
            "Badges for 👩\u200d💻 developers ❤\ufe0f",
            "Hebrew \u200fname\u200f",
        ],
    )
    def test_keeps_ordinary_text(self, text: str) -> None:
        assert safe_text(text) == text

    def test_the_model_output_is_printed_sanitized(self, run: Any) -> None:
        result = run("ask", IDEA, factory=Factory(response("Title\x1b]0;pwned\x07\r\nBody\u202e")))
        assert result.out.startswith("Title]0;pwned\nBody\n")
        assert "\x1b" not in result.out and "\u202e" not in result.out


class TestCheck:
    def test_ready_with_an_api_key_and_no_request(
        self, run: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", PLANTED_KEY)
        result = run("check")  # the real AnthropicClient; the network guard would fail a request
        assert result.code == ExitCode.OK
        assert "Settings: valid" in result.out
        assert "ANTHROPIC_API_KEY: set (value not shown)" in result.out
        assert "Effort: medium (sent with each request)" in result.out
        assert "Requirements prompt: requirements-v1" in result.out
        assert "Result: ready" in result.out
        assert PLANTED_KEY not in result.out + result.err
        assert "PLANTED" not in result.out + result.err

    def test_not_ready_without_a_key_or_profile(self, run: Any) -> None:
        result = run("check")
        assert result.code == ExitCode.CONFIGURATION_ERROR
        assert "ANTHROPIC_API_KEY: not set" in result.out
        assert "No credentials found" in result.err
        assert "Result: not ready" in result.out

    def test_ready_with_a_console_profile_without_claiming_it_works(
        self, run: Any, tmp_path: Path
    ) -> None:
        write_console_profile(tmp_path)
        result = run("check")
        assert result.code == ExitCode.OK
        assert "Console profile: found. It is not verified" in result.out
        assert "PLANTED-token" not in result.out + result.err

    def test_reports_ignored_variables(self, run: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", PLANTED_KEY)
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://PLANTED.example")
        result = run("check")
        assert "Ignored variables: ANTHROPIC_BASE_URL" in result.out
        assert "PLANTED.example" not in result.out + result.err

    def test_notes_when_effort_is_not_sent(self, run: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", PLANTED_KEY)
        monkeypatch.setenv("AGENTIC_SDLC_LLM_MODEL", "claude-other-model")
        assert "not sent: this model is not in the verified effort list" in run("check").out

    def test_invalid_settings_are_not_ready(
        self, run: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AGENTIC_SDLC_ANTHROPIC_BASE_URL", "http://PLANTED.example")
        result = run("check")
        assert result.code == ExitCode.CONFIGURATION_ERROR
        assert "AGENTIC_SDLC_ANTHROPIC_BASE_URL" in result.err
        assert "PLANTED" not in result.out + result.err

    def test_content_logging_variables_are_not_ready(
        self, run: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", PLANTED_KEY)
        monkeypatch.setenv("ANTHROPIC_LOG", "debug")
        result = run("check")
        assert result.code == ExitCode.CONFIGURATION_ERROR
        assert "ANTHROPIC_LOG is set" in result.err

    @pytest.mark.parametrize(
        ("error", "code"),
        [(OSError("PLANTED path"), ExitCode.INTERNAL_ERROR), (KeyboardInterrupt(), 130)],
        ids=["unexpected-error", "interrupt"],
    )
    def test_unexpected_errors_show_no_details(
        self, error: BaseException, code: int, run: Any
    ) -> None:
        def failing_factory(settings: AnthropicSettings) -> ClosableFake:
            raise error

        result = run("check", factory=failing_factory)
        assert result.code == code
        assert "PLANTED" not in result.out + result.err and "Traceback" not in result.err

    def test_uses_and_closes_the_injected_client(self, run: Any) -> None:
        factory = Factory()
        result = run("check", factory=factory)
        assert result.code == ExitCode.OK
        assert factory.client.closed and factory.requests == ()


class TestEntryPoint:
    def test_the_console_script_points_at_main(self) -> None:
        import tomllib

        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        scripts = tomllib.loads(pyproject.read_text())["project"]["scripts"]
        assert scripts["agentic-sdlc"] == "agentic_sdlc.cli:main"

    def test_the_default_client_factory_is_the_lazy_anthropic_factory(self) -> None:
        assert main.__kwdefaults__ == {"client_factory": cli.anthropic_client_factory}

    def test_the_default_factory_builds_an_anthropic_client_without_a_request(self) -> None:
        from agentic_sdlc.llm.anthropic_client import AnthropicClient

        client = cli.anthropic_client_factory(AnthropicSettings(api_key=PLANTED_KEY))
        try:
            assert isinstance(client, AnthropicClient)
        finally:
            client.close()


# --- Import order: the Anthropic SDK reads ANTHROPIC_LOG when it is imported ----------------
#
# The pytest process has already imported the SDK (other test modules use the adapter), so
# these tests run the CLI in a fresh Python process and report what it imported. The
# subprocess is not covered by the network guard, so each run is one that sends no request,
# and the base URL points at a closed local port as a second safeguard.

_PROBE = """
import json, logging, sys
from agentic_sdlc import cli
from agentic_sdlc.llm.fake import FakeLLMClient

class Fake(FakeLLMClient):
    def close(self):
        pass

mode, argv = sys.argv[1], sys.argv[2:]
factory = (lambda settings: Fake.replying("## Summary\\nOK")) if mode == "fake" else None
kwargs = {} if factory is None else {"client_factory": factory}
code = cli.main(argv, **kwargs) if argv else 0
print(json.dumps({
    "code": int(code),
    "anthropic_imported": "anthropic" in sys.modules,
    "adapter_imported": "agentic_sdlc.llm.anthropic_client" in sys.modules,
    "root_handlers": len(logging.getLogger().handlers),
}))
"""


def probe(tmp_path: Path, mode: str, *argv: str, **env: str) -> dict[str, Any]:
    """Run the CLI in a fresh interpreter with a minimal environment; return what it loaded."""
    environment = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "AGENTIC_SDLC_ANTHROPIC_BASE_URL": "http://127.0.0.1:9",
        **env,
    }
    completed = subprocess.run(
        [sys.executable, "-c", _PROBE, mode, *argv],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    report: dict[str, Any] = json.loads(completed.stdout.strip().splitlines()[-1])
    report["stderr"] = completed.stderr
    return report


class TestImportOrder:
    def test_importing_the_cli_does_not_import_the_sdk(self, tmp_path: Path) -> None:
        report = probe(tmp_path, "default")
        assert (report["anthropic_imported"], report["adapter_imported"]) == (False, False)

    @pytest.mark.parametrize(
        ("variable", "value"),
        [("ANTHROPIC_LOG", "debug"), ("ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE", "content")],
    )
    @pytest.mark.parametrize("command", [["ask", IDEA], ["check"]], ids=["ask", "check"])
    def test_unsafe_variables_stop_the_command_before_the_sdk_is_imported(
        self, tmp_path: Path, variable: str, value: str, command: list[str]
    ) -> None:
        report = probe(
            tmp_path, "default", *command, **{variable: value, "ANTHROPIC_API_KEY": PLANTED_KEY}
        )
        assert report["code"] == ExitCode.CONFIGURATION_ERROR
        assert f"{variable} is set" in report["stderr"]
        assert (report["anthropic_imported"], report["adapter_imported"]) == (False, False)
        # The SDK's logging.basicConfig() never ran, so the root logger has no handler.
        assert report["root_handlers"] == 0
        assert PLANTED_KEY not in report["stderr"]

    def test_an_injected_fake_never_imports_the_sdk(self, tmp_path: Path) -> None:
        report = probe(tmp_path, "fake", "ask", IDEA)
        assert report["code"] == ExitCode.OK
        assert (report["anthropic_imported"], report["adapter_imported"]) == (False, False)

    @pytest.mark.parametrize(
        ("command", "code"),
        [(["check"], ExitCode.OK), (["ask", "ab"], ExitCode.INVALID_INPUT)],
        ids=["check", "ask-invalid-idea"],
    )
    def test_a_safe_environment_builds_the_real_client(
        self, tmp_path: Path, command: list[str], code: int
    ) -> None:
        # Both commands create AnthropicClient through the default factory and send nothing:
        # check never sends, and the idea "ab" fails validation before any request.
        report = probe(tmp_path, "default", *command, ANTHROPIC_API_KEY=PLANTED_KEY)
        assert report["code"] == code
        assert (report["anthropic_imported"], report["adapter_imported"]) == (True, True)
        assert report["root_handlers"] == 0
