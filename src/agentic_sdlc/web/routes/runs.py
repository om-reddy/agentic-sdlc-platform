"""Workflow runs list and run details pages."""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Query, Request
from starlette.responses import HTMLResponse

from agentic_sdlc.domain.models import RunStatus
from agentic_sdlc.services.listing import ID_MAX_LENGTH, ID_PATTERN
from agentic_sdlc.services.runs import RunFilters, load_run_view, load_runs_page
from agentic_sdlc.web.dependencies import Repository
from agentic_sdlc.web.htmx import is_partial_request, vary_on_htmx
from agentic_sdlc.web.templating import render

router = APIRouter()

RESULTS_TARGET = "runs-results"
"""HTML id of the runs table container that HTMX replaces when filters change."""

RunId = Annotated[str, Path(max_length=ID_MAX_LENGTH, pattern=ID_PATTERN)]


@router.get("/runs", response_class=HTMLResponse)
def runs_list(
    request: Request, repo: Repository, filters: Annotated[RunFilters, Query()]
) -> HTMLResponse:
    """All workflow runs, newest first, with status and date filters and pagination."""
    page = load_runs_page(repo, filters)
    partial = is_partial_request(request, RESULTS_TARGET)
    template = "partials/runs_results.html" if partial else "runs.html"
    response = render(
        request,
        template,
        {
            "page_title": "Workflow runs",
            "active_nav": "runs",
            "page": page,
            # Only live runs can be paused, and this dashboard shows simulated ones.
            "statuses": [s for s in RunStatus if s is not RunStatus.PAUSED],
            "results_target": RESULTS_TARGET,
        },
    )
    return vary_on_htmx(response)


@router.get("/runs/{run_id}", response_class=HTMLResponse)
def run_details(request: Request, repo: Repository, run_id: RunId) -> HTMLResponse:
    """One run: feature request, summary, stage timeline, approvals, artifacts and events."""
    view = load_run_view(repo, run_id)
    if view is None:
        raise HTTPException(status_code=404)
    return render(
        request,
        "run_detail.html",
        {
            "page_title": view.detail.feature_request.title,
            "active_nav": "runs",
            "view": view,
            "detail": view.detail,
            "run": view.detail.run,
        },
    )
