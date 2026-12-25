"""Tests for tool definitions, the immutable tool set and checked execution (ADR-0009)."""

import dataclasses
import json
import traceback
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import Field

from agentic_sdlc.llm.models import (
    MAX_TOOL_ARGUMENTS_CHARS,
    MAX_TOOL_NAME_CHARS,
    MAX_TOOL_RESULT_BYTES,
    ToolDefinition,
    ToolResult,
)
from agentic_sdlc.tools import (
    MAX_ARGUMENTS_CHARS,
    MAX_RESULT_BYTES,
    Tool,
    ToolArguments,
    ToolErrorReason,
    ToolExecutionError,
    ToolOutcome,
    ToolSet,
)
from agentic_sdlc.workspace import FileErrorReason, ProjectFileError, WorkspaceClosedError

MARKER = "SECRET-MARKER-7f3a"


class EchoArguments(ToolArguments):
    text: str = Field(description="Text to return.")
    times: int = 1
    ratio: float = 1.0


def echo(name: str = "echo", run: Callable[[EchoArguments], str] | None = None) -> Tool[Any]:
    return Tool(name, "Return the text.", EchoArguments, run or (lambda a: a.text * a.times))


def call(tool: Tool[Any], arguments: str = '{"text": "hi"}') -> ToolOutcome:
    return ToolSet((tool,)).run(tool.name, arguments)


def failing(error: Exception) -> Tool[Any]:
    def run(arguments: EchoArguments) -> str:
        raise error

    return echo(run=run)


class TestTool:
    @pytest.mark.parametrize("name", ["", "read file", "read.file", "a\n", "é", "n" * 129])
    def test_rejects_names_that_a_provider_would_refuse(self, name: str) -> None:
        with pytest.raises(ValueError, match="tool name"):
            echo(name)

    def test_accepts_the_longest_name_of_the_llm_contract(self) -> None:
        assert echo("n" * MAX_TOOL_NAME_CHARS).name

    @pytest.mark.parametrize("description", ["", " \n"])
    def test_needs_a_description(self, description: str) -> None:
        with pytest.raises(ValueError, match="description"):
            Tool("echo", description, EchoArguments, lambda a: a.text)

    def test_the_schema_is_generated_from_the_arguments_and_fits_the_llm_contract(self) -> None:
        tool = echo()
        schema = json.loads(tool.input_schema)
        assert schema == EchoArguments.model_json_schema()
        assert schema["additionalProperties"] is False
        assert schema["required"] == ["text"]
        assert ToolDefinition(
            name=tool.name, description=tool.description, input_schema=tool.input_schema
        )

    def test_is_immutable(self) -> None:
        with pytest.raises(dataclasses.FrozenInstanceError):
            echo().name = "other"  # type: ignore[misc]


class TestToolSetIsImmutable:
    def test_the_tools_cannot_be_reassigned_or_deleted(self) -> None:
        tools = ToolSet((echo(),))
        with pytest.raises(dataclasses.FrozenInstanceError):
            tools.tools = ()  # type: ignore[misc]
        with pytest.raises(dataclasses.FrozenInstanceError):
            del tools.tools
        assert [tool.name for tool in tools.tools] == ["echo"]

    def test_no_attribute_can_be_added(self) -> None:
        # Python 3.12 reports a new attribute on a frozen, slotted dataclass as a TypeError.
        with pytest.raises((AttributeError, TypeError)):
            ToolSet(()).extra = 1  # type: ignore[attr-defined]

    def test_changing_the_original_list_grants_nothing(self) -> None:
        source = [echo()]
        tools = ToolSet(source)  # type: ignore[arg-type]
        source.append(echo("other"))
        assert isinstance(tools.tools, tuple)
        assert tools.run("other", '{"text": "hi"}').reason is ToolErrorReason.UNKNOWN_TOOL

    def test_it_has_no_public_way_to_register_a_tool(self) -> None:
        assert {name for name in dir(ToolSet) if not name.startswith("_")} == {"run", "tools"}

    def test_order_is_kept_and_duplicate_names_are_rejected(self) -> None:
        assert [t.name for t in ToolSet((echo("b"), echo("a"))).tools] == ["b", "a"]
        with pytest.raises(ValueError, match="unique"):
            ToolSet((echo(), echo()))


class TestArguments:
    def test_valid_arguments_reach_the_tool(self) -> None:
        assert call(echo(), '{"text": "é😀", "times": 2}') == ToolOutcome(content="é😀é😀")

    @pytest.mark.parametrize(
        "arguments",
        [
            "",
            "{",
            '{"text": "a"} extra',
            "null",
            "[]",
            '"text"',
            "{}",
            '{"text": 5}',
            '{"text": null}',
            '{"text": "a", "times": "2"}',
            '{"text": "a", "times": true}',
            '{"text": "a", "unknown": 1}',
            '{"text": "a", "text": "b"}',
            '{"text": "a", "ratio": NaN}',
            '{"text": "a", "ratio": Infinity}',
            '{"text": "a", "ratio": 1e400}',
            '{"text": "\\ud800"}',
            '{"text": "\ud800"}',
            '{"text": "a", "times": ' + "9" * 5_000 + "}",
            '{"text": ' + "[" * 100_000 + "]" * 100_000 + "}",
        ],
        ids=lambda text: text[:30].encode("unicode_escape").decode(),
    )
    def test_bad_arguments_never_reach_the_tool(self, arguments: str) -> None:
        # ToolCall rejects most of these too. This boundary must not depend on that.
        outcome = call(failing(AssertionError("the tool ran")), arguments)
        assert outcome.reason is ToolErrorReason.INVALID_ARGUMENTS
        assert outcome.content == "The arguments are not valid for this tool."
        assert not outcome.is_blocked

    def test_the_length_limit_is_exact(self) -> None:
        def sized(length: int) -> str:
            return '{"text":"' + "x" * (length - len('{"text":""}')) + '"}'

        tool = echo(run=lambda arguments: "ran")
        assert call(tool, sized(MAX_ARGUMENTS_CHARS)).content == "ran"
        too_long = call(tool, sized(MAX_ARGUMENTS_CHARS + 1))
        assert too_long.reason is ToolErrorReason.INVALID_ARGUMENTS

    def test_the_same_call_always_gives_the_same_outcome(self) -> None:
        assert len({call(echo(), '{"text": 5}').model_dump_json() for _ in range(5)}) == 1


class TestResultLimit:
    def test_limits_match_the_llm_contract(self) -> None:
        # The tools package can't import the LLM package, so the values are repeated there.
        assert MAX_RESULT_BYTES == MAX_TOOL_RESULT_BYTES == 32 * 1024
        assert MAX_ARGUMENTS_CHARS == MAX_TOOL_ARGUMENTS_CHARS

    @pytest.mark.parametrize("character", ["x", "é", "€", "😀"], ids=["1", "2", "3", "4"])
    def test_the_limit_counts_utf8_bytes_not_characters(self, character: str) -> None:
        width = len(character.encode("utf-8"))
        fits = character * (MAX_RESULT_BYTES // width) + "x" * (MAX_RESULT_BYTES % width)
        assert len(fits.encode("utf-8")) == MAX_RESULT_BYTES

        outcome = call(echo(run=lambda arguments: fits))
        assert outcome.content == fits
        assert ToolResult(call_id="call_1", content=outcome.content)

        outcome = call(echo(run=lambda arguments: fits + "x"))
        assert outcome.reason is ToolErrorReason.RESULT_LIMIT
        assert outcome.content == "The result is too large. Ask for less at once."


class TestExpectedErrors:
    def test_a_tool_that_was_not_granted_looks_like_one_that_does_not_exist(self) -> None:
        tools = ToolSet((echo(),))
        outcomes = [tools.run(name, "{}") for name in ("write_file", MARKER, "", "ECHO", "echo ")]
        assert {outcome.reason for outcome in outcomes} == {ToolErrorReason.UNKNOWN_TOOL}
        assert {outcome.content for outcome in outcomes} == {"This tool is not available."}

    @pytest.mark.parametrize("reason", list(FileErrorReason))
    def test_file_errors_keep_their_reason_message_and_classification(
        self, reason: FileErrorReason
    ) -> None:
        error = ProjectFileError(reason)
        assert call(failing(error)) == ToolOutcome(
            content=str(error), reason=reason, is_blocked=error.is_blocked
        )
        assert error.is_blocked is reason.value.startswith("path_")

    def test_messages_are_short(self) -> None:
        # ADR-0009 allows at most 256 bytes for a fixed error message.
        for reason in FileErrorReason:
            assert len(str(ProjectFileError(reason)).encode()) <= 256


class TestUnexpectedFailures:
    @pytest.mark.parametrize(
        "error",
        [RuntimeError(MARKER), OSError(5, MARKER), ValueError(MARKER), WorkspaceClosedError()],
        ids=lambda error: type(error).__name__,
    )
    def test_they_are_raised_and_never_returned_to_the_model(self, error: Exception) -> None:
        with pytest.raises(ToolExecutionError) as caught:
            call(failing(error), json.dumps({"text": MARKER}))
        assert caught.value.tool_name == "echo"
        assert str(caught.value) == "A tool failed unexpectedly."
        assert caught.value.__cause__ is None
        assert MARKER not in "".join(traceback.format_exception(caught.value))

    def test_an_invalid_model_inside_a_tool_is_a_failure_not_a_bad_argument(self) -> None:
        def run(arguments: EchoArguments) -> str:
            return EchoArguments.model_validate({"text": 5}).text

        with pytest.raises(ToolExecutionError):
            call(echo(run=run))

    def test_a_result_that_could_not_be_sent_is_a_failure(self) -> None:
        with pytest.raises(ToolExecutionError):
            call(echo(run=lambda arguments: "\ud800"))

    def test_an_interruption_is_not_swallowed(self) -> None:
        def run(arguments: EchoArguments) -> str:
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            call(echo(run=run))


def test_repr_of_an_outcome_hides_its_content() -> None:
    assert MARKER not in repr(call(echo(), json.dumps({"text": MARKER})))
