"""Tools that an agent can be granted: definitions, checked execution and file tools (ADR-0009).

``ToolSet`` holds exactly the tools granted to one agent and runs them. ``read_only_tools`` builds
the only set intended for an agent today. ``write_file`` is left out of this package's public names
on purpose: no agent may have it until a further ADR allows write access.

The package imports only the workspace, Pydantic and a few standard modules. It knows nothing about
models, providers or agents, and can't open files itself.
"""

from agentic_sdlc.tools.base import (
    MAX_ARGUMENTS_CHARS,
    MAX_RESULT_BYTES,
    Tool,
    ToolArguments,
    ToolErrorReason,
    ToolExecutionError,
    ToolOutcome,
    ToolSet,
)
from agentic_sdlc.tools.files import read_only_tools

__all__ = [
    "MAX_ARGUMENTS_CHARS",
    "MAX_RESULT_BYTES",
    "Tool",
    "ToolArguments",
    "ToolErrorReason",
    "ToolExecutionError",
    "ToolOutcome",
    "ToolSet",
    "read_only_tools",
]
