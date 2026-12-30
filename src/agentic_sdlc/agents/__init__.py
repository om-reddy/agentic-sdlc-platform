"""Agents: each turns one input into one result.

``BoundedAgent`` is the base class of every agent (ADR-0011). It may use tools and send several
requests, within limits (ADR-0009).

Agents depend on the provider-neutral ``agentic_sdlc.llm`` package, on ``agentic_sdlc.tools`` and,
for ``AgentRole`` and ``Requirements`` only, on ``agentic_sdlc.domain``. They never import a
provider SDK, the web application, services or storage.
"""

from agentic_sdlc.agents.bounded import BoundedAgent
from agentic_sdlc.agents.errors import (
    AgentInputError,
    AgentLimitError,
    AgentOutputError,
    RunLimit,
)
from agentic_sdlc.agents.ledger import LedgerError, LedgerState, TokenLedger
from agentic_sdlc.agents.models import ModelOptions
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
    "BoundedAgent",
    "BoundedResult",
    "InvalidIdeaError",
    "LedgerError",
    "LedgerState",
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
    "TokenLedger",
    "ToolCallEvent",
    "ToolCallStatus",
]
