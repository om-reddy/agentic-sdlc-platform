"""The ``agentic-sdlc`` command: ``ask`` and ``check`` (ADR-0008).

    uv run agentic-sdlc check
    uv run agentic-sdlc ask "Acme Bookstore needs a wishlist feature"

This module is the composition root: it loads the settings, creates the concrete
``AnthropicClient``, passes it to ``RequirementsAgent`` and presents the result. It holds no
business rules; validation, the prompt and the request live in the agent and LLM packages.

Import order matters: the Anthropic SDK reads ``ANTHROPIC_LOG`` when it is imported. This
module therefore never imports the adapter (or the SDK) at module level. The default
``client_factory`` imports it only when it is called, which is after ``_load_settings`` has
rejected the variables in ``CONTENT_EXPOSING_VARIABLES``.

Output streams:

- **stdout:** the requirements, with terminal control characters removed, then a short
  token-usage block. ``check`` writes its report here.
- **stderr:** error messages, and one JSON log record per ``ask`` (see ``RunRecord``).

Exit codes are listed in ``ExitCode``. Error messages and the log record never contain a
credential, the feature idea, the prompt, model output or an exception's own message.
"""

import argparse
import contextlib
import json
import logging
import os
import sys
import time
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import IntEnum
from typing import Any, Protocol, TextIO

from agentic_sdlc import __version__
from agentic_sdlc.agents import AgentInputError, AgentResult, ModelOptions, RequirementsAgent
from agentic_sdlc.agents.requirements import PROMPT_VERSION, REJECTED_CODE_POINTS
from agentic_sdlc.llm.client import LLMClient
from agentic_sdlc.llm.errors import LLMConfigurationError, LLMError
from agentic_sdlc.llm.models import TokenUsage
from agentic_sdlc.llm.settings import (
    API_KEY_VARIABLE,
    EFFORT_SUPPORTED_MODELS,
    AnthropicSettings,
    CredentialSource,
    ignored_variables,
)


class ExitCode(IntEnum):
    """Process exit codes. 2 is argparse's own code for command-line usage errors."""

    OK = 0
    LLM_ERROR = 1
    USAGE_ERROR = 2
    CONFIGURATION_ERROR = 3
    INVALID_INPUT = 4
    INTERNAL_ERROR = 70
    INTERRUPTED = 130


CONTENT_EXPOSING_VARIABLES: tuple[str, ...] = (
    "ANTHROPIC_LOG",
    "ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE",
)
"""Variables that make the Anthropic SDK record request contents, rejected when set.

``ANTHROPIC_LOG=debug`` makes the SDK log every request's options, including the system
prompt and the user message, to the root logger. ``..._CONTENT_MODE=content`` makes its
OpenTelemetry spans record message contents. Either would expose the prompt and the idea,
so ``ask`` and ``check`` stop with a configuration error instead of changing logging
configuration that belongs to the process.
"""


class ClosableLLMClient(LLMClient, Protocol):
    """An ``LLMClient`` the CLI can close when the command ends. ``AnthropicClient`` is one."""

    def close(self) -> None:
        """Release the client's resources, such as its HTTP connection pool."""
        ...


ClientFactory = Callable[[AnthropicSettings], ClosableLLMClient]
"""Builds the client from the settings. Production uses ``anthropic_client_factory``; tests
pass a factory that returns a fake, so they never need the Anthropic SDK."""


def anthropic_client_factory(settings: AnthropicSettings) -> ClosableLLMClient:
    """The production ``ClientFactory``: create ``AnthropicClient``, importing it only now.

    The import is deliberately inside the function. Importing the adapter imports the
    Anthropic SDK, which reads ``ANTHROPIC_LOG`` at import time, so it must happen only after
    ``_load_settings`` has checked the environment.
    """
    from agentic_sdlc.llm.anthropic_client import AnthropicClient

    return AnthropicClient(settings)


# --- Output sanitizing ---------------------------------------------------------------------

_KEPT_CONTROLS = frozenset({"\n", "\t"})


def safe_text(text: str) -> str:
    """Return untrusted text with characters that could control the terminal removed.

    Removed: control characters (including ESC, so escape sequences print as harmless text,
    and carriage return, which can overwrite a line) except line feed and tab; lone
    surrogates; and the bidirectional controls the requirements agent also rejects in input.
    Everything else, including emoji and non-Latin text, is kept.
    """
    return "".join(
        character
        for character in text
        if character in _KEPT_CONTROLS
        or not (
            unicodedata.category(character) in ("Cc", "Cs") or character in REJECTED_CODE_POINTS
        )
    )


# --- The run log ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)
logger.propagate = False  # never reaches the root logger or handlers the process configured
_RECORD_ATTRIBUTE = "agentic_sdlc_run"


@dataclass
class RunRecord:
    """The fields of the one log record written per ``ask``: an explicit allow-list.

    Only these fields, plus a timestamp, level, event and command, are ever written. Every
    value is an enum value, a number, a boolean, ``None``, an exception's class name, the
    model ID or the provider's request ID.
    """

    role: str | None = None
    prompt_version: str | None = None
    model_requested: str | None = None
    model: str | None = None
    outcome: str = "internal_error"
    llm_request_attempted: bool | None = None
    stop_reason: str | None = None
    error_type: str | None = None
    status_code: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    total_tokens: int | None = None
    duration_ms: int | None = None
    request_id: str | None = None
    exit_code: int = ExitCode.INTERNAL_ERROR

    def add_usage(self, usage: TokenUsage) -> None:
        self.input_tokens = usage.input_tokens
        self.output_tokens = usage.output_tokens
        self.cache_read_input_tokens = usage.cache_read_input_tokens
        self.cache_creation_input_tokens = usage.cache_creation_input_tokens
        self.total_tokens = usage.total_tokens


class JsonLineFormatter(logging.Formatter):
    """Formats a run record as one line of JSON.

    It reads only the ``RunRecord`` attached to the log record. The log message, its
    arguments and any exception information are ignored, so nothing else can reach the log.
    """

    def format(self, record: logging.LogRecord) -> str:
        line: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
            "level": record.levelname,
            "event": "agent_run",
            "command": "ask",
        }
        run = getattr(record, _RECORD_ATTRIBUTE, None)
        if isinstance(run, RunRecord):
            line.update(asdict(run))
        # ensure_ascii escapes every non-ASCII and control character, so one record is always
        # one line of plain ASCII.
        return json.dumps(line, ensure_ascii=True)


def _write_run_record(run: RunRecord) -> None:
    level = logging.INFO if run.outcome == "success" else logging.ERROR
    logger.log(level, "agent_run", extra={_RECORD_ATTRIBUTE: run})


# --- Commands ------------------------------------------------------------------------------


def _load_settings(environ: Mapping[str, str]) -> AnthropicSettings:
    """Load the settings and reject variables that would make the SDK record contents.

    Raises:
        LLMConfigurationError: invalid settings, an unsupported credential variable, or a
            content-exposing variable. The message names variables, never their values.
    """
    settings = AnthropicSettings.from_env(environ)
    exposing = tuple(name for name in CONTENT_EXPOSING_VARIABLES if environ.get(name))
    if exposing:
        raise LLMConfigurationError(
            f"{', '.join(exposing)} is set. Unset it for this command: it would make the "
            "Anthropic SDK record prompts and requirements in logs or traces."
        )
    return settings


def _model_options(settings: AnthropicSettings) -> ModelOptions:
    return ModelOptions(
        model=settings.model, max_tokens=settings.max_tokens, effort=settings.effort
    )


def _usage_line(usage: TokenUsage) -> str:
    return (
        f"Tokens: input {usage.input_tokens:,}, output {usage.output_tokens:,}, "
        f"total {usage.total_tokens:,} (cache read {usage.cache_read_input_tokens:,}, "
        f"cache write {usage.cache_creation_input_tokens:,})"
    )


def _print_result(result: AgentResult, out: TextIO) -> None:
    text = safe_text(result.text)
    out.write(text if text.endswith("\n") else text + "\n")
    out.write("\n---\n")
    out.write(_usage_line(result.usage) + "\n")
    details = f"Model: {result.model} | Prompt: {result.prompt_version}"
    if result.request_id:
        details += f" | Request ID: {result.request_id}"
    out.write(safe_text(details) + "\n")


def _print_error(message: str, err: TextIO, error: LLMError | None = None) -> None:
    sys.stdout.flush()  # keep the order of stdout and stderr lines when both are piped
    err.write(f"Error: {safe_text(message)}\n")
    if error is not None and error.request_id:
        err.write(f"Request ID: {safe_text(error.request_id)}\n")
    if error is not None and error.usage is not None:
        err.write(f"{_usage_line(error.usage)} (these may still be billed)\n")


def run_ask(idea: str, client_factory: ClientFactory, out: TextIO, err: TextIO) -> int:
    """Run the requirements agent once and print its result. Writes one run record.

    Every outcome, including failures before any request, ends in exactly one record.
    """
    run = RunRecord()
    client: ClosableLLMClient | None = None
    started: float | None = None
    try:
        settings = _load_settings(os.environ)
        run.model_requested = settings.model
        client = client_factory(settings)
        agent = RequirementsAgent(client, _model_options(settings))
        run.role = agent.role.value
        run.prompt_version = agent.prompt_version
        started = time.perf_counter()
        result = agent.run(idea)
    except LLMConfigurationError as error:  # before LLMError: it is a subclass
        run.outcome, run.llm_request_attempted = "configuration_error", False
        run.error_type, run.exit_code = type(error).__name__, ExitCode.CONFIGURATION_ERROR
        _print_error(error.message, err)
    except LLMError as error:
        # run() raises an LLMError only from the request itself.
        run.outcome, run.llm_request_attempted = "llm_error", started is not None
        run.error_type, run.exit_code = type(error).__name__, ExitCode.LLM_ERROR
        run.status_code, run.request_id = error.status_code, error.request_id
        if error.usage is not None:
            run.add_usage(error.usage)
        _print_error(error.message, err, error)
    except AgentInputError as error:
        run.outcome, run.llm_request_attempted = "input_error", False
        run.error_type, run.exit_code = type(error).__name__, ExitCode.INVALID_INPUT
        _print_error(error.message, err)
    except KeyboardInterrupt:
        run.outcome, run.exit_code = "interrupted", ExitCode.INTERRUPTED
        run.error_type = "KeyboardInterrupt"
        # Before run() started, no request was made; after, it is unknown.
        run.llm_request_attempted = False if started is None else None
        err.write("Cancelled.\n")
    except Exception as error:  # last resort: report the type only, never the message
        run.outcome, run.exit_code = "internal_error", ExitCode.INTERNAL_ERROR
        run.error_type = type(error).__name__
        run.llm_request_attempted = False if started is None else None
        err.write(f"Error: unexpected internal error ({type(error).__name__}). No details shown.\n")
    else:
        run.outcome, run.llm_request_attempted, run.exit_code = "success", True, ExitCode.OK
        run.model, run.stop_reason = result.model, result.stop_reason.value
        run.request_id = result.request_id
        run.add_usage(result.usage)
        _print_result(result, out)
    finally:
        if started is not None:
            run.duration_ms = round((time.perf_counter() - started) * 1000)
        if client is not None:
            # A failure to release the connection pool must not hide the command's outcome.
            with contextlib.suppress(Exception):
                client.close()
        _write_run_record(run)
    return run.exit_code


def run_check(client_factory: ClientFactory, out: TextIO, err: TextIO) -> int:
    """Report the configuration and whether ``ask`` could run. Sends no request."""
    out.write("Agentic SDLC configuration check (offline: no request is sent)\n\n")
    try:
        settings = _load_settings(os.environ)
    except LLMConfigurationError as error:
        _print_error(error.message, err)
        out.write("Result: not ready. Fix the configuration and run check again.\n")
        return ExitCode.CONFIGURATION_ERROR

    effort_note = (
        "sent with each request"
        if settings.model in EFFORT_SUPPORTED_MODELS
        else "not sent: this model is not in the verified effort list"
    )
    out.write("Settings: valid\n")
    out.write(f"  Model: {settings.model}\n")
    out.write(f"  Effort: {settings.effort.value} ({effort_note})\n")
    out.write(f"  Max output tokens: {settings.max_tokens:,}\n")
    out.write(
        f"  Timeout: {settings.timeout_seconds:g} s per attempt, retries: {settings.max_retries}\n"
    )
    out.write(f"  Base URL: {settings.base_url}\n")
    out.write(f"  Requirements prompt: {PROMPT_VERSION}\n\n")

    out.write("Credentials:\n")
    if settings.credential_source is CredentialSource.API_KEY:
        out.write(f"  {API_KEY_VARIABLE}: set (value not shown)\n")
    else:
        out.write(f"  {API_KEY_VARIABLE}: not set; looking for an 'ant auth login' profile\n")
    ignored = ignored_variables(os.environ)
    out.write(f"  Ignored variables: {', '.join(ignored) if ignored else 'none'}\n\n")

    # Creating the client makes no request: it checks for unsupported credential variables
    # and, without an API key, that an 'ant auth login' profile exists and can be read.
    try:
        client = client_factory(settings)
    except LLMConfigurationError as error:
        _print_error(error.message, err)
        out.write("Result: not ready. Fix the configuration and run check again.\n")
        return ExitCode.CONFIGURATION_ERROR
    with contextlib.suppress(Exception):
        client.close()

    if settings.credential_source is CredentialSource.CONSOLE:
        out.write(
            "Console profile: found. It is not verified until a request is made; if ask "
            "reports an authentication error, sign in again with 'ant auth login'.\n"
        )
    out.write("Result: ready. 'agentic-sdlc ask \"<idea>\"' sends one request, which is billed.\n")
    return ExitCode.OK


# --- Entry point ---------------------------------------------------------------------------

_EPILOG = """\
configuration (environment variables, all optional):
  AGENTIC_SDLC_LLM_MODEL            model ID (default claude-haiku-5-5)
  AGENTIC_SDLC_LLM_MAX_TOKENS       output tokens per request, 1 to 16,000 (default 8,000)
  AGENTIC_SDLC_LLM_EFFORT           low, medium, high, xhigh or max (default medium)
  AGENTIC_SDLC_LLM_TIMEOUT_SECONDS  timeout per attempt (default 60)
  AGENTIC_SDLC_LLM_MAX_RETRIES      SDK retries, 0 to 5 (default 2)
  AGENTIC_SDLC_ANTHROPIC_BASE_URL   API base URL (default https://api.anthropic.com)

credentials, in order of precedence:
  1. ANTHROPIC_API_KEY, for example from a git-ignored .env file:
       uv run --env-file .env agentic-sdlc ask "..."
  2. otherwise an 'ant auth login' profile (preferred for local development)

exit codes: 0 success, 1 model request failed, 2 usage error, 3 configuration error,
4 invalid idea, 70 internal error, 130 interrupted
"""


def build_parser() -> argparse.ArgumentParser:
    """The command-line parser for ``agentic-sdlc``."""
    parser = argparse.ArgumentParser(
        prog="agentic-sdlc",
        description="Agentic SDLC Platform: run the requirements agent from the command line.",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="{ask,check}")
    ask = commands.add_parser(
        "ask",
        help="turn a one-line feature idea into user stories (one model request)",
        description="Turn a one-line feature idea into user stories. Sends one model request, "
        "which is billed. Prints the requirements and the tokens used.",
    )
    ask.add_argument("idea", metavar="IDEA", help="the feature idea in quotes: 3 to 500 characters")
    commands.add_parser(
        "check",
        help="check the configuration offline (sends no request)",
        description="Check the configuration and credentials offline. Sends no request.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    client_factory: ClientFactory = anthropic_client_factory,
) -> int:
    """Run the ``agentic-sdlc`` command and return its exit code.

    Args:
        argv: the arguments, without the program name. Defaults to ``sys.argv[1:]``.
        client_factory: builds the LLM client from the settings. Tests pass a fake.
    """
    parser = build_parser()
    args = parser.parse_args(argv)  # exits with code 2 on a usage error, 0 for --help
    if args.command is None:
        parser.print_help(sys.stderr)
        return ExitCode.USAGE_ERROR
    if args.command == "check":
        try:
            return run_check(client_factory, sys.stdout, sys.stderr)
        except KeyboardInterrupt:
            sys.stderr.write("Cancelled.\n")
            return ExitCode.INTERRUPTED
        except Exception as error:  # last resort, as in ask: the type only, never the message
            sys.stderr.write(
                f"Error: unexpected internal error ({type(error).__name__}). No details shown.\n"
            )
            return ExitCode.INTERNAL_ERROR

    # The handler is attached only for this command and always removed, so repeated calls
    # (as in tests) never write a record twice. sys.stderr is read now, not at import.
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonLineFormatter())
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        return run_ask(args.idea, client_factory, sys.stdout, sys.stderr)
    finally:
        logger.removeHandler(handler)
        handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
