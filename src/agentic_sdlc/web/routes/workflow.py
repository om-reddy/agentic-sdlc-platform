"""Workflow visualization page."""

from typing import Annotated

from fastapi import APIRouter, Query, Request
from starlette.responses import HTMLResponse

from agentic_sdlc.services.executions import ExecutionFilters, load_executions_page
from agentic_sdlc.services.workflow import WorkflowFilters, load_workflow
from agentic_sdlc.web.charts import stacked_segments
from agentic_sdlc.web.dependencies import Repository
from agentic_sdlc.web.htmx import is_partial_request, vary_on_htmx
from agentic_sdlc.web.templating import render

router = APIRouter()

DETAIL_TARGET = "workflow-explorer"
"""HTML id of the pipeline and stage panel, which htmx replaces when a stage is selected."""

ACTIVITY_ROWS = 10


@router.get("/workflow", response_class=HTMLResponse)
def workflow(
    request: Request, repo: Repository, filters: Annotated[WorkflowFilters, Query()]
) -> HTMLResponse:
    """The seven-stage SDLC pipeline with per-stage results; select a stage for detail."""
    summary = load_workflow(repo)
    selected = summary.stage(filters.stage) if filters.stage else None
    activity = load_executions_page(
        repo, ExecutionFilters(stage=filters.stage), page_size=ACTIVITY_ROWS
    )
    context: dict[str, object] = {
        "page_title": "Workflow",
        "active_nav": "workflow",
        "summary": summary,
        "selected": selected,
        "activity": activity,
        "status_bars": {
            s.stage: stacked_segments([(status.value, n) for status, n in s.status_counts])
            for s in summary.stages
        },
        "detail_target": DETAIL_TARGET,
    }
    template = (
        "partials/workflow_detail.html"
        if is_partial_request(request, DETAIL_TARGET)
        else "workflow.html"
    )
    return vary_on_htmx(render(request, template, context))
