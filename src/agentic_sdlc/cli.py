"""The ``agentic-sdlc`` command: ``ask`` and ``check`` (ADR-0008, ADR-0009).

    uv run agentic-sdlc check
    uv run agentic-sdlc ask "Acme Bookstore needs a wishlist feature"

This module is the composition root. For ``ask``, it loads the settings, creates the LLM client and
a disposable workspace, gives ``RequirementsAgent`` its two read-only tools, saves the validated
result and presents it. It holds no business rules: those live in the packages it connects.

Import order matters: the Anthropic SDK reads ``ANTHROPIC_LOG`` when it is imported. This
module therefore never imports the adapter (or the SDK) at module level. The default
``client_factory`` imports it only when it is called, which is after ``_load_settings`` has
rejected the variables in ``CONTENT_EXPOSING_VARIABLES``.

Output streams:

- **stdout:** the requirements, with unsafe characters removed, then where they were saved and what
  the run used. ``check`` writes its report here.
- **stderr:** error messages and warnings, and the JSON log of ``ask`` (see ``run_log.py``).

Exit codes are listed in ``ExitCode``. Error messages and the log never contain a credential, the
feature idea, a prompt, a file's content, model output or an unexpected exception's message.
"""

import argparse
import contextlib
import os
import sys
import textwrap
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Protocol, TextIO

from agentic_sdlc import __version__
from agentic_sdlc.agents import (
    AgentInputError,
    AgentLimitError,
    AgentOutputError,
    BoundedResult,
    ModelOptions,
    Requirements,
    RequirementsAgent,
    RunLimit,
    RunSummary,
)
from agentic_sdlc.agents.requirements import (
    PROMPT_VERSION,
    REJECTED_CODE_POINTS,
    REJECTED_INVISIBLE_CODE_POINTS,
    ROLE,
    validate_idea,
)
from agentic_sdlc.llm.client import LLMClient
from agentic_sdlc.llm.errors import LLMConfigurationError, LLMError
from agentic_sdlc.llm.models import TokenUsage
from agentic_sdlc.llm.settings import (
    ADAPTIVE_THINKING_MODELS,
    API_KEY_VARIABLE,
    EFFORT_SUPPORTED_MODELS,
    AnthropicSettings,
    CredentialSource,
    ignored_variables,
)
from agentic_sdlc.run_log import RunLog, RunRecord, logging_to, safe_identifier
from agentic_sdlc.run_settings import RunSettings, RunSettingsError
from agentic_sdlc.tools import read_only_tools
from agentic_sdlc.workspace import (
    CleanupReport,
    OutputSaveError,
    RunWorkspace,
    SavedOutput,
    WorkspaceManager,
    WorkspaceSetupError,
    locate_project_root,
)


class ExitCode(IntEnum):
    """Process exit codes. 2 is argparse's own code for command-line usage errors."""

    OK = 0
    LLM_ERROR = 1
    USAGE_ERROR = 2
    CONFIGURATION_ERROR = 3
    INVALID_INPUT = 4
    LIMIT_REACHED = 5
    INVALID_OUTPUT = 6
    SAVE_ERROR = 7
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
_REMOVED_CODE_POINTS = REJECTED_CODE_POINTS | REJECTED_INVISIBLE_CODE_POINTS
LINE_WIDTH = 80


def safe_text(text: str) -> str:
    """Return untrusted text with characters that could control the terminal or hide text removed.

    Removed: control characters (including ESC, so escape sequences print as harmless text,
    and carriage return, which can overwrite a line) except line feed and tab; lone
    surrogates; and the bidirectional controls and invisible characters that the requirements
    agent also rejects in input. Everything else, including emoji and non-Latin text, is kept.
    """
    return "".join(
        character
        for character in text
        if character in _KEPT_CONTROLS
        or not (
            unicodedata.category(character) in ("Cc", "Cs") or character in _REMOVED_CODE_POINTS
        )
    )


def safe_line(text: str) -> str:
    """Untrusted text on one line, for a field inside a larger layout.

    Without this, a line break in a story could start a line that looks like our own output, such
    as a false "Saved:" line.
    """
    return " ".join(safe_text(" ".join(text.split())).split())


def _wrap(text: str, first: str, rest: str) -> str:
    return textwrap.fill(
        text,
        LINE_WIDTH,
        initial_indent=first,
        subsequent_indent=rest,
        break_long_words=False,
        break_on_hyphens=False,
    )


def render_requirements(requirements: Requirements) -> str:
    """Readable text for validated requirements. The wording is the model's, so it is sanitized."""
    lines = ["Summary", _wrap(safe_line(requirements.summary), "  ", "  "), "", "User stories"]
    for story in requirements.user_stories:
        text = (
            f"As a {safe_line(story.user_type)}, I want {safe_line(story.capability)}, "
            f"so that {safe_line(story.benefit)}."
        )
        lines.append(_wrap(text, f"  {story.label:<5}", " " * 7))
        for criterion in story.acceptance_criteria:
            text = (
                f"Given {safe_line(criterion.given)}, when {safe_line(criterion.when)}, "
                f"then {safe_line(criterion.then)}"
            )
            if criterion.assumption_labels:
                text += f" [{', '.join(criterion.assumption_labels)}]"
            lines.append(_wrap(text, " " * 7 + "- ", " " * 9))
    if not requirements.user_stories:
        lines.append("  None. See the open questions.")
    lines += ["", "Assumptions"]
    for assumption in requirements.assumptions:
        lines.append(_wrap(safe_line(assumption.text), f"  {assumption.label:<5}", " " * 7))
    if not requirements.assumptions:
        lines.append("  None.")
    lines += ["", "Open questions"]
    for question in requirements.open_questions:
        lines.append(_wrap(safe_line(question), "  - ", "    "))
    if not requirements.open_questions:
        lines.append("  None.")
    return "\n".join(lines) + "\n"


# --- Commands ------------------------------------------------------------------------------


def _load_settings(environ: Mapping[str, str]) -> tuple[AnthropicSettings, RunSettings]:
    """Load all settings and reject variables that would make the SDK record contents.

    Raises:
        LLMConfigurationError: invalid settings, an unsupported credential variable, or a
            content-exposing variable. The message names variables, never their values.
        RunSettingsError: an invalid limit or retention period.
    """
    settings = AnthropicSettings.from_env(environ)
    exposing = tuple(name for name in CONTENT_EXPOSING_VARIABLES if environ.get(name))
    if exposing:
        raise LLMConfigurationError(
            f"{', '.join(exposing)} is set. Unset it for this command: it would make the "
            "Anthropic SDK record prompts and requirements in logs or traces."
        )
    return settings, RunSettings.from_env(environ, request_timeout_seconds=settings.timeout_seconds)


def _check_model(settings: AnthropicSettings) -> None:
    """Refuse a model that isn't verified for tool use, before anything is created or sent."""
    if settings.model not in ADAPTIVE_THINKING_MODELS:
        raise LLMConfigurationError(
            "AGENTIC_SDLC_LLM_MODEL: this model isn't verified for tool use. "
            f"Verified models: {', '.join(sorted(ADAPTIVE_THINKING_MODELS))}."
        )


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


@dataclass
class _Attempt:
    """What one ``ask`` has achieved so far, so that every ending can be reported correctly."""

    cleanup: CleanupReport | None = None
    workspace: RunWorkspace | None = None
    result: BoundedResult[Requirements] | None = None
    saving: bool = False
    saved: SavedOutput | None = None

    @property
    def output_saved(self) -> bool | None:
        """``None`` if saving was interrupted: the result may or may not have been kept."""
        if self.saved is not None:
            return True
        return None if self.saving else False


_FAILURES: tuple[tuple[type[BaseException], str, ExitCode], ...] = (
    (LLMConfigurationError, "configuration_error", ExitCode.CONFIGURATION_ERROR),
    (RunSettingsError, "configuration_error", ExitCode.CONFIGURATION_ERROR),
    (WorkspaceSetupError, "workspace_error", ExitCode.CONFIGURATION_ERROR),
    (LLMError, "llm_error", ExitCode.LLM_ERROR),
    (AgentInputError, "input_error", ExitCode.INVALID_INPUT),
    (AgentLimitError, "limit_reached", ExitCode.LIMIT_REACHED),
    (AgentOutputError, "invalid_output", ExitCode.INVALID_OUTPUT),
    (OutputSaveError, "save_error", ExitCode.SAVE_ERROR),
)
"""Expected errors, whose messages are fixed text. The first match counts, so
``LLMConfigurationError`` comes before its base class ``LLMError``."""

_LIMIT_MESSAGES = {
    RunLimit.MODEL_REQUESTS: "model requests (AGENTIC_SDLC_RUN_MAX_MODEL_REQUESTS)",
    RunLimit.TOOL_CALLS: "tool calls (AGENTIC_SDLC_RUN_MAX_TOOL_CALLS)",
    RunLimit.TOOL_RESULTS: "tool results (AGENTIC_SDLC_RUN_MAX_TOOL_RESULT_BYTES)",
    RunLimit.BLOCKED_PATHS: "refused file paths (fixed)",
    RunLimit.TIME: "time (AGENTIC_SDLC_RUN_MAX_SECONDS)",
    RunLimit.TOKENS: "estimated tokens (AGENTIC_SDLC_RUN_MAX_ESTIMATED_TOKENS)",
}


def run_ask(
    idea: str,
    client_factory: ClientFactory,
    out: TextIO,
    err: TextIO,
    *,
    project_root: Path | None = None,
) -> int:
    """Run the requirements agent in a new workspace, save its result and print it.

    Every outcome, including a failure before any request, ends in exactly one ``agent_run`` record.
    The project copy is already deleted when the result is printed.
    """
    run, log, attempt = RunRecord(), RunLog(), _Attempt()
    llm_error: LLMError | None = None
    try:
        _execute(idea, client_factory, project_root, run, log, attempt)
        run.outcome, run.exit_code = "success", ExitCode.OK
    except KeyboardInterrupt:
        run.outcome, run.exit_code = "interrupted", ExitCode.INTERRUPTED
        run.error_type = "KeyboardInterrupt"
        _print_interruption(attempt, err)
    except Exception as error:
        run.outcome, run.exit_code = "internal_error", ExitCode.INTERNAL_ERROR
        # An unexpected error's message could contain anything, so only its type is shown.
        message = f"unexpected internal error ({type(error).__name__}). No details shown."
        for error_type, outcome, code in _FAILURES:
            if isinstance(error, error_type):
                run.outcome, run.exit_code, message = outcome, code, str(error)
                break
        if isinstance(error, AgentLimitError):
            message = f"The run was stopped. Limit reached: {_LIMIT_MESSAGES[error.limit]}."
        if isinstance(error, LLMError):
            llm_error = error
        run.error_type = type(error).__name__
        _print_error(message, err)
    try:
        _complete_record(run, log, attempt)
        if llm_error is not None:
            # Counting tokens can fail too, and has no event. The last event is then not about it.
            run.status_code, run.request_id = llm_error.status_code, llm_error.request_id
            run.stop_reason = None
        _print_warnings(attempt, err)
        if attempt.result is not None and run.outcome != "interrupted":
            _print_result(attempt.result, attempt.saved, run.request_id, out)
        elif log.summary is not None:
            _print_usage_of_failed_run(log.summary, run.request_id, err)
    except KeyboardInterrupt:
        run.outcome, run.exit_code = "interrupted", ExitCode.INTERRUPTED
        run.error_type = "KeyboardInterrupt"
        _print_interruption(attempt, err)
    except Exception as error:  # for example, a closed pipe
        run.outcome, run.exit_code = "internal_error", ExitCode.INTERNAL_ERROR
        run.error_type = type(error).__name__
        with contextlib.suppress(Exception):
            _print_error(f"the output could not be shown ({type(error).__name__}).", err)
            _print_saved_path(attempt, err)
    finally:
        log.finish(run)
    return run.exit_code


def _execute(
    idea: str,
    client_factory: ClientFactory,
    project_root: Path | None,
    run: RunRecord,
    log: RunLog,
    attempt: _Attempt,
) -> None:
    """The steps of ``ask``. Progress is kept in ``attempt``, because any step can fail."""
    settings, run_settings = _load_settings(os.environ)
    run.model_requested = settings.model
    _check_model(settings)
    client = client_factory(settings)
    try:
        run.role, run.prompt_version = ROLE.value, PROMPT_VERSION
        validate_idea(idea)  # the agent does this too, but no workspace is needed to find out
        manager = WorkspaceManager(project_root or locate_project_root(), run_settings.workspace)
        attempt.cleanup = manager.remove_expired()
        try:
            with manager.create_run() as workspace:
                attempt.workspace = workspace
                log.run_id = workspace.run_id
                agent = RequirementsAgent(
                    client,
                    _model_options(settings),
                    read_only_tools(workspace.files),
                    limits=run_settings.limits,
                    observer=log.observe,
                )
                log.cleanup(attempt.cleanup)
                attempt.result = agent.run(idea)
                attempt.saving = True
                try:
                    attempt.saved = workspace.save_requirements(attempt.result.output)
                except Exception:
                    attempt.saving = False  # it failed: no result can be relied on
                    raise
        finally:
            if attempt.workspace is None:  # no run ID to link the cleanup to
                log.cleanup(attempt.cleanup)
    finally:
        # A failure to release the connection pool must not hide the command's outcome.
        with contextlib.suppress(Exception):
            client.close()


def _complete_record(run: RunRecord, log: RunLog, attempt: _Attempt) -> None:
    if log.summary is not None:
        run.add_summary(log.summary)
    if log.last_request is not None:
        run.model = log.last_request.model
        run.stop_reason = log.last_request.stop_reason
        run.request_id = log.last_request.request_id
    run.agent_succeeded = attempt.result is not None
    run.output_saved = attempt.output_saved
    if attempt.saved is not None:
        run.output_flushed = attempt.saved.flushed
    if attempt.workspace is not None:
        run.workspace_cleanup_failed = attempt.workspace.cleanup_failed


def _print_error(message: str, err: TextIO) -> None:
    with contextlib.suppress(Exception):
        sys.stdout.flush()  # keep the order of stdout and stderr lines when both are piped
    err.write(f"Error: {safe_text(message)}\n")


def _print_interruption(attempt: _Attempt, err: TextIO) -> None:
    err.write("Cancelled.\n")
    _print_saved_path(attempt, err)
    if attempt.output_saved is None:
        err.write("Saving had started, so .workspaces may contain a complete result.\n")


def _print_saved_path(attempt: _Attempt, err: TextIO) -> None:
    if attempt.saved is not None:
        err.write(f"The result was already saved: {safe_text(str(attempt.saved.path))}\n")


def _print_warnings(attempt: _Attempt, err: TextIO) -> None:
    """Report cleanup problems. They never change the outcome or the exit code."""
    if attempt.workspace is not None and attempt.workspace.cleanup_failed:
        err.write(
            "Warning: the temporary project copy could not be deleted completely. A later ask "
            "removes it when its retention period ends.\n"
        )
    if attempt.cleanup is not None and attempt.cleanup.failed:
        err.write(f"Warning: {attempt.cleanup.failed} expired run(s) could not be deleted.\n")
    if attempt.saved is not None and not attempt.saved.flushed:
        err.write("Warning: the result was saved, but a power loss now could still undo it.\n")


def _token_notes(summary: RunSummary) -> list[str]:
    notes = []
    if summary.budget_overrun_tokens:
        notes.append(
            f"Budget: exceeded the estimated token budget by {summary.budget_overrun_tokens:,}"
        )
    if summary.unconfirmed_tokens:
        notes.append(
            f"Unconfirmed: up to {summary.unconfirmed_tokens:,} more estimated tokens, because "
            "a request ended without reporting its usage"
        )
    return notes


def _print_result(
    result: BoundedResult[Requirements],
    saved: SavedOutput | None,
    request_id: str | None,
    out: TextIO,
) -> None:
    summary = result.summary
    details = f"Model: {safe_identifier(result.model)} | Prompt: {result.prompt_version}"
    if request_id:
        details += f" | Request ID: {safe_identifier(request_id)}"
    lines = [
        "---",
        f"Saved: {safe_text(str(saved.path))}"
        if saved is not None
        else "NOT SAVED: this result exists only in this output. Copy it if you need it.",
        f"Model requests: {summary.model_requests} | Tool calls: {summary.tool_calls_executed} "
        f"| Corrections: {summary.corrections}",
        _usage_line(summary.usage),
        *_token_notes(summary),
        details,
    ]
    out.write(render_requirements(result.output) + "\n" + "\n".join(lines) + "\n")
    out.flush()  # so that a closed pipe is noticed now, not after the record is written


def _print_usage_of_failed_run(summary: RunSummary, request_id: str | None, err: TextIO) -> None:
    if request_id:
        err.write(f"Request ID: {safe_identifier(request_id)}\n")
    if summary.usage.total_tokens:
        err.write(f"{_usage_line(summary.usage)} (these may still be billed)\n")
    for note in _token_notes(summary):
        err.write(note + "\n")


def run_check(
    client_factory: ClientFactory, out: TextIO, err: TextIO, *, project_root: Path | None = None
) -> int:
    """Report whether ``ask`` could run. Sends, creates and deletes nothing."""
    out.write("Agentic SDLC configuration check (offline: no request is sent)\n\n")
    try:
        settings, run_settings = _load_settings(os.environ)
        _print_settings(settings, run_settings, out)
        _check_model(settings)
        WorkspaceManager(project_root or locate_project_root(), run_settings.workspace)
        # Creating the client makes no request: it checks for unsupported credential variables
        # and, without an API key, that an 'ant auth login' profile exists and can be read.
        client = client_factory(settings)
    except (LLMConfigurationError, RunSettingsError, WorkspaceSetupError) as error:
        _print_error(str(error), err)
        out.write("Result: not ready. Fix the configuration and run check again.\n")
        return ExitCode.CONFIGURATION_ERROR
    with contextlib.suppress(Exception):
        client.close()

    if settings.credential_source is CredentialSource.CONSOLE:
        out.write(
            "Console profile: found. It is not verified until a request is made; if ask "
            "reports an authentication error, sign in again with 'ant auth login'.\n"
        )
    out.write(
        "Result: ready. 'agentic-sdlc ask \"<idea>\"' sends up to "
        f"{run_settings.limits.max_model_requests} model requests, which are billed.\n"
    )
    return ExitCode.OK


def _print_settings(settings: AnthropicSettings, run_settings: RunSettings, out: TextIO) -> None:
    effort_note = (
        "sent with each request"
        if settings.model in EFFORT_SUPPORTED_MODELS
        else "not sent: this model is not in the verified effort list"
    )
    limits = run_settings.limits
    ignored = ignored_variables(os.environ)
    key = (
        "set (value not shown)"
        if settings.credential_source is CredentialSource.API_KEY
        else "not set; looking for an 'ant auth login' profile"
    )
    out.write(
        "Settings: valid\n"
        f"  Model: {settings.model}\n"
        f"  Effort: {settings.effort.value} ({effort_note})\n"
        f"  Max output tokens: {settings.max_tokens:,} per request\n"
        f"  Timeout: {settings.timeout_seconds:g} s per request\n"
        "  Automatic retries: off for ask (AGENTIC_SDLC_LLM_MAX_RETRIES is not used)\n"
        f"  Base URL: {settings.base_url}\n"
        f"  Requirements prompt: {PROMPT_VERSION}\n\n"
        "Limits per run:\n"
        f"  Model requests: {limits.max_model_requests}\n"
        f"  Tool calls: {limits.max_tool_calls}\n"
        f"  Tool results: {limits.max_tool_result_bytes:,} bytes\n"
        f"  Estimated tokens: {limits.max_estimated_tokens:,} (an estimate, not a billing limit)\n"
        f"  Minimum output tokens: {limits.min_output_tokens:,}\n"
        f"  Time: {limits.max_seconds:g} s\n"
        f"  Saved results are deleted after: {run_settings.workspace.retention_days} days\n\n"
        "Credentials:\n"
        f"  {API_KEY_VARIABLE}: {key}\n"
        f"  Ignored variables: {', '.join(ignored) if ignored else 'none'}\n\n"
    )


# --- Entry point ---------------------------------------------------------------------------

_EPILOG = """\
configuration (environment variables, all optional):
  AGENTIC_SDLC_LLM_MODEL            model ID (default claude-haiku-5-5)
  AGENTIC_SDLC_LLM_MAX_TOKENS       output tokens per request, 1 to 16,000 (default 8,000)
  AGENTIC_SDLC_LLM_EFFORT           low, medium, high, xhigh or max (default medium)
  AGENTIC_SDLC_LLM_TIMEOUT_SECONDS  timeout per request (default 60)
  AGENTIC_SDLC_LLM_MAX_RETRIES      not used by ask, which never retries automatically
  AGENTIC_SDLC_ANTHROPIC_BASE_URL   API base URL (default https://api.anthropic.com)

limits of one run (environment variables, all optional):
  AGENTIC_SDLC_RUN_MAX_MODEL_REQUESTS     3 to 50 (default 10)
  AGENTIC_SDLC_RUN_MAX_TOOL_CALLS         1 to 200 (default 20)
  AGENTIC_SDLC_RUN_MAX_TOOL_RESULT_BYTES  content read from the project (default 65,536)
  AGENTIC_SDLC_RUN_MAX_ESTIMATED_TOKENS   estimated budget, not a billing limit (default 100,000)
  AGENTIC_SDLC_RUN_MIN_OUTPUT_TOKENS      needed to send a request (default 2,000)
  AGENTIC_SDLC_RUN_MAX_SECONDS            time for the whole run (default 300)
  AGENTIC_SDLC_WORKSPACE_RETENTION_DAYS   days before saved results are deleted (default 30)

credentials, in order of precedence:
  1. ANTHROPIC_API_KEY, for example from a git-ignored .env file:
       uv run --env-file .env agentic-sdlc ask "..."
  2. otherwise an 'ant auth login' profile (preferred for local development)

exit codes: 0 success, 1 model request failed, 2 usage error, 3 configuration or workspace
error, 4 invalid idea, 5 limit reached, 6 no valid answer, 7 result could not be saved,
70 internal error, 130 interrupted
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
        help="turn a one-line feature idea into user stories (several model requests)",
        description="Turn a one-line feature idea into user stories. The agent reads a temporary "
        "copy of the fictional sample project, and can't change it. Sends several model requests, "
        "which are billed, within fixed limits. Prints and saves the requirements.",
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
    project_root: Path | None = None,
) -> int:
    """Run the ``agentic-sdlc`` command and return its exit code.

    Args:
        argv: the arguments, without the program name. Defaults to ``sys.argv[1:]``.
        client_factory: builds the LLM client from the settings. Tests pass a fake.
        project_root: for tests only, a folder with its own copy of the sample project. The
            command line has no such option, so a user or model can't choose another project.
    """
    parser = build_parser()
    args = parser.parse_args(argv)  # exits with code 2 on a usage error, 0 for --help
    if args.command is None:
        parser.print_help(sys.stderr)
        return ExitCode.USAGE_ERROR
    if args.command == "check":
        try:
            return run_check(client_factory, sys.stdout, sys.stderr, project_root=project_root)
        except KeyboardInterrupt:
            sys.stderr.write("Cancelled.\n")
            return ExitCode.INTERRUPTED
        except Exception as error:  # last resort, as in ask: the type only, never the message
            sys.stderr.write(
                f"Error: unexpected internal error ({type(error).__name__}). No details shown.\n"
            )
            return ExitCode.INTERNAL_ERROR

    with logging_to(sys.stderr):  # read now, not at import
        return run_ask(args.idea, client_factory, sys.stdout, sys.stderr, project_root=project_root)


if __name__ == "__main__":
    raise SystemExit(main())
