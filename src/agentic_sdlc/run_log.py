"""The JSON log of an ``ask`` run: one line per event, linked by the run ID (ADR-0009, section 8).

Every event has a fixed list of fields in ``FIELDS``. ``JsonLineFormatter`` writes those and nothing
else, so a mistake elsewhere can't add a path, an idea or model output to the log. All text values
are codes or identifiers, and are reduced to a safe set of characters.
"""

import json
import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from typing import Any, TextIO

from agentic_sdlc.agents import ModelRequestEvent, RunEvent, RunSummary, ToolCallEvent
from agentic_sdlc.llm.models import TokenUsage
from agentic_sdlc.workspace import CleanupReport

MAX_IDENTIFIER_CHARS = 200
_UNSAFE = re.compile(r"[^A-Za-z0-9._:/@+-]")

logger = logging.getLogger(__name__)
logger.propagate = False  # never reaches the root logger or handlers the process configured
_LINE_ATTRIBUTE = "agentic_sdlc_line"


def safe_identifier(value: str) -> str:
    """An identifier from outside, such as a request ID, that is safe to log and display.

    Real ones contain only these characters. Anything else becomes ``?``, so the value can't hold
    control characters, spaces that would make it look like a message, or unlimited text.
    """
    return _UNSAFE.sub("?", value[:MAX_IDENTIFIER_CHARS])


@dataclass
class RunRecord:
    """The final ``agent_run`` record: exactly one for each ``ask``, whatever happens.

    ``agent_succeeded`` and ``output_saved`` are separate on purpose. A valid answer can still fail
    to be saved. ``None`` means that it isn't known or doesn't apply.
    """

    role: str | None = None
    prompt_version: str | None = None
    model_requested: str | None = None
    model: str | None = None
    outcome: str = "internal_error"
    agent_succeeded: bool = False
    output_saved: bool | None = False  # None: interrupted while saving
    output_flushed: bool | None = None
    workspace_cleanup_failed: bool | None = None  # None: there was no workspace
    llm_request_attempted: bool = False  # completion requests only
    stop_reason: str | None = None
    error_type: str | None = None
    status_code: int | None = None
    limit: str | None = None
    model_requests: int | None = None
    tool_calls_executed: int | None = None
    tool_calls_not_executed: int | None = None
    blocked_paths: int | None = None
    corrections: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    total_tokens: int | None = None
    budget_overrun_tokens: int | None = None
    unconfirmed_tokens: int | None = None
    observer_failures: int | None = None
    duration_ms: int | None = None
    request_id: str | None = None
    exit_code: int = 70

    def add_summary(self, summary: RunSummary) -> None:
        """Copy the totals of the agent's run."""
        self.llm_request_attempted = summary.model_requests > 0
        self.limit = summary.limit
        self.model_requests = summary.model_requests
        self.tool_calls_executed = summary.tool_calls_executed
        self.tool_calls_not_executed = summary.tool_calls_not_executed
        self.blocked_paths = summary.blocked_paths
        self.corrections = summary.corrections
        for name, value in _token_fields(summary.usage).items():
            setattr(self, name, value)
        self.budget_overrun_tokens = summary.budget_overrun_tokens
        self.unconfirmed_tokens = summary.unconfirmed_tokens
        self.observer_failures = summary.observer_failures
        self.duration_ms = summary.duration_ms


_TOKENS = (
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
    "total_tokens",
)

FIELDS: dict[str, tuple[str, ...]] = {
    "workspace_cleanup": ("removed", "skipped", "failed"),
    "model_request": (
        "sequence",
        "purpose",
        "model",
        "stop_reason",
        "estimated_input_tokens",
        "max_tokens",
        *_TOKENS,
        "duration_ms",
        "request_id",
        "error_type",
    ),
    "tool_call": ("sequence", "tool", "status", "reason", "result_bytes", "duration_ms"),
    "agent_run": tuple(field.name for field in fields(RunRecord)),
}
"""Everything that can be logged, besides time, level, event, command and run ID."""


@dataclass(frozen=True)
class _Line:
    event: str
    run_id: str | None
    values: dict[str, Any]


class JsonLineFormatter(logging.Formatter):
    """Formats one event as one line of plain ASCII JSON.

    The log message, its arguments and any exception information are ignored.
    """

    def format(self, record: logging.LogRecord) -> str:
        output: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
            "level": record.levelname,
        }
        line = getattr(record, _LINE_ATTRIBUTE, None)
        if isinstance(line, _Line):
            output |= {"event": line.event, "command": "ask", "run_id": line.run_id}
            for name in FIELDS[line.event]:
                value = line.values.get(name)
                output[name] = safe_identifier(value) if isinstance(value, str) else value
        return json.dumps(output, ensure_ascii=True)


class RunLog:
    """Writes the events of one ``ask``, and keeps what the CLI needs for its own output."""

    def __init__(self) -> None:
        self.run_id: str | None = None
        self.summary: RunSummary | None = None
        self.last_request: ModelRequestEvent | None = None

    def observe(self, event: RunEvent) -> None:
        """The agent's observer. The summary isn't written yet: it becomes part of ``agent_run``."""
        if isinstance(event, ModelRequestEvent):
            self.last_request = event
            values = event.model_dump(exclude={"usage"})
            if event.usage is not None:
                values |= _token_fields(event.usage)
            level = logging.INFO if event.error_type is None else logging.ERROR
            self._write("model_request", level, values)
        elif isinstance(event, ToolCallEvent):
            levels = {"blocked": logging.WARNING, "failed": logging.ERROR}
            level = levels.get(event.status, logging.INFO)
            self._write("tool_call", level, event.model_dump())
        else:
            self.summary = event

    def cleanup(self, report: CleanupReport) -> None:
        """Record what happened to expired runs."""
        level = logging.WARNING if report.failed else logging.INFO
        self._write("workspace_cleanup", level, report.model_dump())

    def finish(self, record: RunRecord) -> None:
        """Write the final record."""
        level = logging.INFO if record.outcome == "success" else logging.ERROR
        self._write("agent_run", level, asdict(record))

    def _write(self, event: str, level: int, values: dict[str, Any]) -> None:
        logger.log(level, event, extra={_LINE_ATTRIBUTE: _Line(event, self.run_id, values)})


@contextmanager
def logging_to(stream: TextIO) -> Iterator[None]:
    """Write log lines to a stream for the duration of a command.

    The handler is always removed, so repeated calls, as in tests, never write a line twice.
    """
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonLineFormatter())
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        handler.close()


def _token_fields(usage: TokenUsage) -> dict[str, int]:
    return {name: getattr(usage, name) for name in _TOKENS}
