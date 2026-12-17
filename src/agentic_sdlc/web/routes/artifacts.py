"""Artifact list and Artifact Viewer pages."""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Query, Request
from starlette.responses import HTMLResponse

from agentic_sdlc.domain.models import ArtifactType
from agentic_sdlc.services.artifacts import (
    ArtifactFilters,
    load_artifact_view,
    load_artifacts_page,
)
from agentic_sdlc.services.listing import ID_MAX_LENGTH, ID_PATTERN
from agentic_sdlc.web.dependencies import Repository
from agentic_sdlc.web.htmx import is_partial_request, vary_on_htmx
from agentic_sdlc.web.templating import render

router = APIRouter()

RESULTS_TARGET = "artifacts-results"
"""HTML id of the artifacts table container that htmx replaces when filters change."""

ArtifactId = Annotated[str, Path(max_length=ID_MAX_LENGTH, pattern=ID_PATTERN)]


@router.get("/artifacts", response_class=HTMLResponse)
def artifacts_list(
    request: Request, repo: Repository, filters: Annotated[ArtifactFilters, Query()]
) -> HTMLResponse:
    """All artifacts, newest first, filterable by type and by run."""
    page = load_artifacts_page(repo, filters)
    partial = is_partial_request(request, RESULTS_TARGET)
    return vary_on_htmx(
        render(
            request,
            "partials/artifacts_results.html" if partial else "artifacts.html",
            {
                "page_title": "Artifacts",
                "active_nav": "artifacts",
                "page": page,
                "artifact_types": list(ArtifactType),
                "results_target": RESULTS_TARGET,
                "base_path": "/artifacts",
            },
        )
    )


@router.get("/artifacts/{artifact_id}", response_class=HTMLResponse)
def artifact_viewer(request: Request, repo: Repository, artifact_id: ArtifactId) -> HTMLResponse:
    """One artifact's full content, with its run, feature and the agent that produced it."""
    view = load_artifact_view(repo, artifact_id)
    if view is None:
        raise HTTPException(status_code=404)
    return render(
        request,
        "artifact_detail.html",
        {
            "page_title": view.artifact.title,
            "active_nav": "artifacts",
            "view": view,
            "artifact": view.artifact,
            "run": view.detail.run,
            "feature": view.detail.feature_request,
        },
    )
