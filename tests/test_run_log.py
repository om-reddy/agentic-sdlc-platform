"""Tests for the JSON log: exact fields, fixed values and nothing that a model or file could add."""

import io
import json
import logging
import sys
from typing import Any

import pytest

from agentic_sdlc.agents import (
    ModelRequestEvent,
    RequestPurpose,
    RunLimit,
    RunSummary,
    ToolCallEvent,
    ToolCallStatus,
)
from agentic_sdlc.llm.models import StopReason, TokenUsage
from agentic_sdlc.run_log import (
    FIELDS,
    JsonLineFormatter,
    RunLog,
    RunRecord,
    logger,
    logging_to,
    safe_identifier,
)
from agentic_sdlc.workspace import CleanupReport

COMMON = {"ts", "level", "event", "command", "run_id"}
TOKENS = {
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
    "total_tokens",
}
# Written out here as well, so that a new field is always a deliberate, reviewed change.
EXPECTED_FIELDS = {
    "workspace_cleanup": {"removed", "skipped", "failed"},
    "model_request": TOKENS
    | {
        "sequence",
        "purpose",
        "model",
        "stop_reason",
        "estimated_input_tokens",
        "max_tokens",
        "duration_ms",
        "request_id",
        "error_type",
    },
    "tool_call": {"sequence", "tool", "status", "reason", "result_bytes", "duration_ms"},
    "agent_run": TOKENS
    | {
        "role",
        "prompt_version",
        "model_requested",
        "model",
        "outcome",
        "agent_succeeded",
        "output_saved",
        "output_flushed",
        "workspace_cleanup_failed",
        "llm_request_attempted",
        "stop_reason",
        "error_type",
        "status_code",
        "limit",
        "model_requests",
        "tool_calls_executed",
        "tool_calls_not_executed",
        "blocked_paths",
        "corrections",
        "budget_overrun_tokens",
        "unconfirmed_tokens",
        "observer_failures",
        "duration_ms",
        "request_id",
        "exit_code",
    },
}

USAGE = TokenUsage(input_tokens=812, output_tokens=640)
REQUEST = ModelRequestEvent(
    sequence=1,
    purpose=RequestPurpose.TOOLS,
    estimated_input_tokens=800,
    max_tokens=8_000,
    duration_ms=12,
    model="claude-haiku-5-5",
    stop_reason=StopReason.TOOL_USE,
    usage=USAGE,
    request_id="req_1",
)
SUMMARY = RunSummary(
    model_requests=4,
    tool_calls_executed=5,
    tool_calls_not_executed=2,
    blocked_paths=1,
    corrections=1,
    usage=USAGE,
    budget_overrun_tokens=52,
    unconfirmed_tokens=900,
    duration_ms=77,
    observer_failures=3,
    error_type="AgentLimitError",
    limit=RunLimit.TOKENS,
)


def tool_call(status: ToolCallStatus) -> ToolCallEvent:
    return ToolCallEvent(
        sequence=1, tool="read_file", status=status, reason=None, result_bytes=9, duration_ms=1
    )


def lines(write: Any, run_id: str | None = "a" * 32) -> list[dict[str, Any]]:
    """What a function writes with a new log."""
    stream = io.StringIO()
    log = RunLog()
    log.run_id = run_id
    with logging_to(stream):
        write(log)
    return [json.loads(line) for line in stream.getvalue().splitlines()]


def write_every_event(log: RunLog) -> None:
    log.cleanup(CleanupReport(removed=1, skipped=2, failed=0))
    log.observe(REQUEST)
    log.observe(tool_call(ToolCallStatus.SUCCESS))
    log.observe(SUMMARY)
    log.finish(RunRecord())


class TestFields:
    def test_the_allowed_fields_are_exactly_these(self) -> None:
        assert {event: set(names) for event, names in FIELDS.items()} == EXPECTED_FIELDS

    def test_every_event_has_exactly_its_fields_with_plain_values(self) -> None:
        records = lines(write_every_event)
        assert [record["event"] for record in records] == list(EXPECTED_FIELDS)
        for record in records:
            assert set(record) == COMMON | EXPECTED_FIELDS[record["event"]]
            assert record["command"] == "ask" and record["run_id"] == "a" * 32
            assert all(isinstance(value, str | int | None) for value in record.values())

    def test_the_timestamp_is_utc_iso_8601(self) -> None:
        for record in lines(write_every_event):
            assert record["ts"].endswith("Z") and "T" in record["ts"]


class TestEvents:
    def test_a_model_request_includes_its_token_usage(self) -> None:
        (record,) = lines(lambda log: log.observe(REQUEST))
        assert (record["purpose"], record["stop_reason"]) == ("tools", "tool_use")
        assert (record["input_tokens"], record["total_tokens"]) == (812, 1_452)

    def test_a_failed_model_request_has_unknown_usage_not_zero(self) -> None:
        failed = REQUEST.model_copy(update={"usage": None, "error_type": "LLMTimeoutError"})
        (record,) = lines(lambda log: log.observe(failed))
        assert (record["level"], record["total_tokens"]) == ("ERROR", None)

    @pytest.mark.parametrize(
        ("status", "level"),
        [
            (ToolCallStatus.SUCCESS, "INFO"),
            (ToolCallStatus.ERROR, "INFO"),
            (ToolCallStatus.BLOCKED, "WARNING"),
            (ToolCallStatus.FAILED, "ERROR"),
        ],
    )
    def test_the_level_of_a_tool_call(self, status: ToolCallStatus, level: str) -> None:
        (record,) = lines(lambda log: log.observe(tool_call(status)))
        assert (record["level"], record["status"]) == (level, status.value)

    def test_a_cleanup_with_failures_is_a_warning(self) -> None:
        report = CleanupReport(removed=0, skipped=0, failed=1)
        assert lines(lambda log: log.cleanup(report))[0]["level"] == "WARNING"

    def test_the_summary_is_kept_for_the_final_record(self) -> None:
        def write(log: RunLog) -> None:
            log.observe(SUMMARY)
            assert log.summary is SUMMARY
            record = RunRecord()
            record.add_summary(SUMMARY)
            log.finish(record)

        (record,) = lines(write)  # one line, not two
        expected = SUMMARY.model_dump(mode="json", exclude={"usage", "error_type"})
        assert record == record | expected
        assert (record["input_tokens"], record["total_tokens"]) == (812, 1_452)
        assert record["llm_request_attempted"] is True


class TestSafety:
    def test_text_values_are_reduced_to_identifier_characters(self) -> None:
        bad = REQUEST.model_copy(update={"request_id": "req\x1b[31m\nfalse line \u202e{}"})
        (record,) = lines(lambda log: log.observe(bad))
        assert record["request_id"] == "req??31m?false?line????"

    def test_identifiers_are_cut_and_ordinary_ones_kept(self) -> None:
        assert len(safe_identifier("x" * 10_000)) == 200
        for value in ("req_011CSHoEeqs5C35K2UUqR7Fy", "claude-haiku-5-5", "a/b:c@1.2+x"):
            assert safe_identifier(value) == value

    def test_each_line_is_plain_ascii(self) -> None:
        stream = io.StringIO()
        with logging_to(stream):
            RunLog().finish(RunRecord(request_id="é\u2028x"))
        assert stream.getvalue().isascii() and stream.getvalue().count("\n") == 1

    def test_the_formatter_ignores_messages_arguments_exceptions_and_other_attributes(self) -> None:
        record = logging.LogRecord(
            "x", logging.ERROR, __file__, 1, "PLANTED %s", ("PLANTED",), None
        )
        record.path = "PLANTED"
        try:
            raise ValueError("PLANTED exception")
        except ValueError:
            record.exc_info = sys.exc_info()
        line = JsonLineFormatter().format(record)
        assert "PLANTED" not in line
        assert set(json.loads(line)) == {"ts", "level"}

    def test_values_without_a_listed_field_are_dropped(self) -> None:
        (record,) = lines(lambda log: log._write("tool_call", logging.INFO, {"path": "PLANTED"}))
        assert "PLANTED" not in json.dumps(record)

    def test_the_handler_is_removed_even_after_an_error(self) -> None:
        before = list(logger.handlers)
        with pytest.raises(RuntimeError), logging_to(io.StringIO()):
            raise RuntimeError
        assert logger.handlers == before
