"""Agent Activity: how each agent performs across all workflow runs.

All numbers are calculated from stored stage executions and agent events. Only the agents'
display names and one-line responsibilities are fixed text: they describe each role.

Metric definitions:
- **Executions:** stage executions the agent started (every attempt counts, rework included).
- **Success rate:** succeeded / (succeeded + failed); running executions are left out.
- **Average duration:** mean time of finished executions.
- **Tokens:** model tokens recorded on the agent's events. The orchestrator makes no model
  calls, so it uses none.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from agentic_sdlc.domain.models import (
    STAGE_ORDER,
    AgentEvent,
    AgentRole,
    Stage,
    StageExecution,
    StageStatus,
)
from agentic_sdlc.services.executions import execution_duration
from agentic_sdlc.storage.repository import WorkflowRepository


@dataclass(frozen=True)
class AgentProfile:
    """How an agent is presented: its display name and what it is responsible for."""

    name: str
    responsibility: str


AGENT_PROFILES: dict[AgentRole, AgentProfile] = {
    AgentRole.ORCHESTRATOR: AgentProfile(
        "Orchestrator",
        "Validates incoming requests, routes work between agents, requests human approvals "
        "and coordinates the release.",
    ),
    AgentRole.REQUIREMENTS: AgentProfile(
        "Requirements Agent",
        "Turns a feature request into user stories and testable acceptance criteria.",
    ),
    AgentRole.ARCHITECTURE: AgentProfile(
        "Architecture Agent",
        "Proposes the technical design, affected components, risks and mitigations.",
    ),
    AgentRole.CODING: AgentProfile(
        "Coding Agent",
        "Implements the approved design as a code change with tests, and revises it when "
        "review requests changes.",
    ),
    AgentRole.REVIEW: AgentProfile(
        "Review Agent",
        "Reviews code changes for correctness, security and maintainability; approves or "
        "requests rework.",
    ),
    AgentRole.TEST: AgentProfile(
        "Test Agent",
        "Runs the automated test suite and reports results before release.",
    ),
}


def agent_name(role: AgentRole) -> str:
    """Display name of an agent role."""
    return AGENT_PROFILES[role].name


@dataclass(frozen=True)
class AgentSummary:
    """Performance of one agent."""

    role: AgentRole
    name: str
    responsibility: str
    stages: tuple[Stage, ...]
    executions: int
    succeeded: int
    failed: int
    running: int
    rework_executions: int
    success_rate: float | None
    average_duration: timedelta | None
    input_tokens: int
    output_tokens: int
    last_active: datetime | None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


def summarize_agent(
    role: AgentRole, executions: Sequence[StageExecution], events: Sequence[AgentEvent]
) -> AgentSummary:
    """Summarize one agent from its own executions and events (other agents' are ignored)."""
    own = [e for e in executions if e.agent_role is role and e.started_at is not None]
    own_events = [e for e in events if e.agent_role is role]

    def count(status: StageStatus) -> int:
        return sum(e.status is status for e in own)

    succeeded, failed = count(StageStatus.SUCCEEDED), count(StageStatus.FAILED)
    durations = [d for d in map(execution_duration, own) if d is not None]
    profile = AGENT_PROFILES[role]
    return AgentSummary(
        role=role,
        name=profile.name,
        responsibility=profile.responsibility,
        stages=tuple(s for s in STAGE_ORDER if any(e.stage is s for e in own)),
        executions=len(own),
        succeeded=succeeded,
        failed=failed,
        running=count(StageStatus.RUNNING),
        rework_executions=sum(e.attempt > 1 for e in own),
        success_rate=succeeded / (succeeded + failed) if succeeded + failed else None,
        average_duration=sum(durations, timedelta()) / len(durations) if durations else None,
        input_tokens=sum(e.input_tokens for e in own_events),
        output_tokens=sum(e.output_tokens for e in own_events),
        last_active=max((e.occurred_at for e in own_events), default=None),
    )


def summarize_agents(
    executions: Sequence[StageExecution], events: Sequence[AgentEvent]
) -> tuple[AgentSummary, ...]:
    """A summary for every agent role, in a fixed order, including agents with no activity."""
    return tuple(summarize_agent(role, executions, events) for role in AgentRole)


def load_agent_summaries(repo: WorkflowRepository) -> tuple[AgentSummary, ...]:
    """Read executions and events, and summarize every agent."""
    return summarize_agents(repo.list_executions(), repo.list_agent_events())
