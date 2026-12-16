"""Workflow runs list and run details pages."""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Query, Request
from starlette.responses import HTMLResponse

from agentic_sdlc.domain.models import RunStatus
from agentic_sdlc.services.runs import RunFilters, load_run_view, load_runs_page
from agentic_sdlc.web.dependencies import Repository
from agentic_sdlc.web.templating import render

router = APIRouter()

RESULTS_TARGET = "runs-results"
"""HTML id of the runs table container that HTMX replaces when filters change."""

RunId = Annotated[str, Path(max_length=64, pattern=r"^[A-Za-z0-9_-]+$")]


def _is_results_request(request: Request) -> bool:
    """True for an HTMX request that only needs the results section, not the full page.

    History-restore requests (browser back button) always get the full page.
    """
    headers = request.headers
    return (
        headers.get("HX-Request") == "true"
        and headers.get("HX-History-Restore-Request") != "true"
        and headers.get("HX-Target") == RESULTS_TARGET
    )


@router.get("/runs", response_class=HTMLResponse)
def runs_list(
    request: Request, repo: Repository, filters: Annotated[RunFilters, Query()]
) -> HTMLResponse:
    """All workflow runs, newest first, with status and date filters and pagination."""
    page = load_runs_page(repo, filters)
    template = "partials/runs_results.html" if _is_results_request(request) else "runs.html"
    response = render(
        request,
        template,
        {
            "page_title": "Workflow runs",
            "active_nav": "runs",
            "page": page,
            "statuses": list(RunStatus),
            "results_target": RESULTS_TARGET,
        },
    )
    # The same URL returns a full page or a fragment depending on this header, so caches
    # must keep the two apart.
    response.headers["Vary"] = "HX-Request"
    return response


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
