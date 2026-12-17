"""Agent Activity page."""

from typing import Annotated

from fastapi import APIRouter, Query, Request
from starlette.responses import HTMLResponse

from agentic_sdlc.domain.models import AgentRole
from agentic_sdlc.services.agents import load_agent_summaries
from agentic_sdlc.services.executions import (
    EXECUTION_STATUSES,
    ExecutionFilters,
    load_executions_page,
)
from agentic_sdlc.web.dependencies import Repository
from agentic_sdlc.web.htmx import is_partial_request, vary_on_htmx
from agentic_sdlc.web.templating import render

router = APIRouter()

RESULTS_TARGET = "agent-executions"
"""HTML id of the executions table container that htmx replaces when filters change."""


@router.get("/agents", response_class=HTMLResponse)
def agent_activity(
    request: Request, repo: Repository, filters: Annotated[ExecutionFilters, Query()]
) -> HTMLResponse:
    """Per-agent performance cards and a filterable list of agent executions."""
    page = load_executions_page(repo, filters)
    context: dict[str, object] = {
        "page_title": "Agent activity",
        "active_nav": "agents",
        "page": page,
        "results_target": RESULTS_TARGET,
        "base_path": "/agents",
    }
    if is_partial_request(request, RESULTS_TARGET):
        return vary_on_htmx(render(request, "partials/executions_results.html", context))

    context |= {
        "agents": load_agent_summaries(repo),
        "agent_roles": list(AgentRole),
        "statuses": EXECUTION_STATUSES,
    }
    return vary_on_htmx(render(request, "agents.html", context))
