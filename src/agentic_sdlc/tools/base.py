"""What a tool is, and how a granted set of tools checks and runs calls (ADR-0009).

Tool names and arguments come from a model, so they are untrusted. A call can end in three ways:

- **Success:** a ``ToolOutcome`` with the result.
- **Expected error**, such as a missing file: a ``ToolOutcome`` with a reason code and a fixed
  message that the model may see. The run can continue.
- **Unexpected failure**, meaning a bug: ``ToolExecutionError``. The caller must end the run.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agentic_sdlc.workspace import FileErrorReason, ProjectFileError

MAX_ARGUMENTS_CHARS = 250_000
"""Longest arguments text that is parsed. The same as the limit for a call in the LLM contract."""

MAX_RESULT_BYTES = 32 * 1024
"""Largest result, as UTF-8 bytes. A larger one is replaced by an error, never cut short."""

_TOOL_NAME = re.compile(r"[a-zA-Z0-9_-]{1,128}")


class ToolArguments(BaseModel):
    """Base class for a tool's arguments: immutable, no unknown fields and no type conversion.

    Don't limit the length or format of a path here. The workspace judges paths, and counts the
    refused ones as blocked attempts. A limit here would report a bad path as merely invalid
    arguments, and it would escape that count.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, hide_input_in_errors=True)


class ToolErrorReason(StrEnum):
    """Why a call failed before or after the tool ran. Safe to log."""

    UNKNOWN_TOOL = "unknown_tool"  # doesn't exist or wasn't granted: the model can't tell which
    INVALID_ARGUMENTS = "invalid_arguments"
    RESULT_LIMIT = "result_limit"


_MESSAGES = {
    ToolErrorReason.UNKNOWN_TOOL: "This tool is not available.",
    ToolErrorReason.INVALID_ARGUMENTS: "The arguments are not valid for this tool.",
    ToolErrorReason.RESULT_LIMIT: "The result is too large. Ask for less at once.",
}


class ToolExecutionError(Exception):
    """A tool failed in a way it shouldn't. The run must end.

    The message is fixed, and ``tool_name`` is a registered name, never the model's text. The
    original error is hidden from tracebacks, but Python keeps it in ``__context__``. It may
    contain arguments or file contents, so never log it.
    """

    def __init__(self, tool_name: str) -> None:
        super().__init__("A tool failed unexpectedly.")
        self.tool_name = tool_name


class ToolOutcome(BaseModel):
    """The result of a call, or an expected error. ``content`` is what the model may see."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    content: str = Field(repr=False)
    reason: ToolErrorReason | FileErrorReason | None = None  # None: success
    is_blocked: bool = False  # a refused path, which counts toward the run's limit


@dataclass(frozen=True)
class Tool[ArgsT: ToolArguments]:
    """One tool: what the model is told about it, and the function that runs it.

    ``ArgsT`` stands for the tool's own argument model. It lets mypy check that ``run`` accepts
    exactly what ``arguments`` describes.
    """

    name: str
    description: str
    arguments: type[ArgsT]
    run: Callable[[ArgsT], str] = field(repr=False)

    def __post_init__(self) -> None:
        if not _TOOL_NAME.fullmatch(self.name):
            raise ValueError("a tool name must be 1 to 128 letters, digits, '_' or '-'")
        if not self.description.strip():
            raise ValueError("a tool needs a description")

    @property
    def input_schema(self) -> str:
        """JSON Schema text for the arguments, generated from the model that validates them."""
        return json.dumps(self.arguments.model_json_schema())


@dataclass(frozen=True, slots=True)
class ToolSet:
    """The tools granted to one agent: registry, allowlist and executor in one.

    It can't be changed after construction, so permissions are fixed for the whole run. There is no
    global registry: a tool that isn't in the set can't be found, let alone run.
    """

    tools: tuple[Tool[Any], ...]  # Any: each tool has its own argument model

    def __post_init__(self) -> None:
        # Copy whatever was passed, so a caller who kept a list can't add to it later. A frozen
        # dataclass allows this assignment only through object.__setattr__.
        object.__setattr__(self, "tools", tuple(self.tools))
        if len({tool.name for tool in self.tools}) != len(self.tools):
            raise ValueError("tool names must be unique")

    def run(self, name: str, arguments: str) -> ToolOutcome:
        """Check and run one call. ``arguments`` is JSON text from the model.

        Raises:
            ToolExecutionError: the tool failed unexpectedly.
        """
        tool = next((tool for tool in self.tools if tool.name == name), None)
        if tool is None:
            return _failure(ToolErrorReason.UNKNOWN_TOOL)
        try:
            parsed = tool.arguments.model_validate_json(_strict_json(arguments))
        except (ValueError, RecursionError):  # includes Pydantic's ValidationError
            return _failure(ToolErrorReason.INVALID_ARGUMENTS)
        try:
            content = tool.run(parsed)
            size = len(content.encode("utf-8"))
        except ProjectFileError as error:
            return ToolOutcome(content=str(error), reason=error.reason, is_blocked=error.is_blocked)
        except Exception:
            raise ToolExecutionError(tool.name) from None
        if size > MAX_RESULT_BYTES:
            return _failure(ToolErrorReason.RESULT_LIMIT)
        return ToolOutcome(content=content)


def _failure(reason: ToolErrorReason) -> ToolOutcome:
    return ToolOutcome(content=_MESSAGES[reason], reason=reason)


def _strict_json(text: str) -> str:
    """Check JSON text more strictly than Python or Pydantic does, and return it rewritten.

    The LLM contract applies the same rules to a ``ToolCall``. They are repeated because this is
    where a call takes effect, and this package can't import that one.

    Raises:
        ValueError: too long, malformed, duplicate keys, a non-finite number or invalid Unicode.
        RecursionError: nested too deeply.
    """
    if len(text) > MAX_ARGUMENTS_CHARS:
        raise ValueError("too long")
    parsed = json.loads(text, object_pairs_hook=_unique_keys)
    # allow_nan=False rejects NaN and infinities, which json.loads accepts.
    normalized = json.dumps(parsed, ensure_ascii=False, allow_nan=False)
    normalized.encode("utf-8")  # raises a ValueError for lone surrogates
    return normalized


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result
