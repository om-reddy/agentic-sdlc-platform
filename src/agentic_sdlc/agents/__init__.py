"""Agents: each turns one input into one result.

``SDLCBaseAgent`` sends one logical LLM request (ADR-0008). ``BoundedAgent`` may use tools and send
several requests, within limits (ADR-0009).

Agents depend on the provider-neutral ``agentic_sdlc.llm`` package, on ``agentic_sdlc.tools`` and,
for ``AgentRole`` and ``Requirements`` only, on ``agentic_sdlc.domain``. They never import a
provider SDK, the web application, services or storage.
"""

from agentic_sdlc.agents.base import SDLCBaseAgent
from agentic_sdlc.agents.bounded import BoundedAgent
from agentic_sdlc.agents.errors import (
    AgentInputError,
    AgentLimitError,
    AgentOutputError,
    RunLimit,
)
from agentic_sdlc.agents.models import AgentResult, ModelOptions
from agentic_sdlc.agents.requirements import InvalidIdeaError, RequirementsAgent
from agentic_sdlc.agents.runs import (
    BoundedResult,
    ModelRequestEvent,
    RequestPurpose,
    RunEvent,
    RunLimits,
    RunObserver,
    RunSummary,
    ToolCallEvent,
    ToolCallStatus,
)
from agentic_sdlc.domain.requirements import Requirements

__all__ = [
    "AgentInputError",
    "AgentLimitError",
    "AgentOutputError",
    "AgentResult",
    "BoundedAgent",
    "BoundedResult",
    "InvalidIdeaError",
    "ModelOptions",
    "ModelRequestEvent",
    "RequestPurpose",
    "Requirements",
    "RequirementsAgent",
    "RunEvent",
    "RunLimit",
    "RunLimits",
    "RunObserver",
    "RunSummary",
    "SDLCBaseAgent",
    "ToolCallEvent",
    "ToolCallStatus",
]
