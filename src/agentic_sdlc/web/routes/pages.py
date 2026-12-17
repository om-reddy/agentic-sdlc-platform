"""Executive overview and About pages."""

from datetime import date, timedelta

from fastapi import APIRouter, Request
from starlette.responses import HTMLResponse

from agentic_sdlc.domain.models import STAGE_ORDER
from agentic_sdlc.services.agents import AGENT_PROFILES
from agentic_sdlc.services.metrics import load_overview
from agentic_sdlc.services.runs import load_recent_runs
from agentic_sdlc.web.charts import activity_chart, share_bar
from agentic_sdlc.web.dependencies import Repository
from agentic_sdlc.web.templating import render

router = APIRouter()


@router.get("/", response_class=HTMLResponse)
def overview(request: Request, repo: Repository) -> HTMLResponse:
    """Executive overview: delivery metrics, trend, status breakdown and recent runs."""
    reference_date: date = request.app.state.demo_reference_date
    # Demo data ends at midnight on the reference date, so the trend ends on the day before.
    last_day = reference_date - timedelta(days=1)
    metrics = load_overview(repo, last_day=last_day)
    return render(
        request,
        "overview.html",
        {
            "page_title": "Overview",
            "active_nav": "overview",
            "metrics": metrics,
            "last_day": last_day,
            "chart": activity_chart(metrics.daily_activity),
            "share_segments": share_bar(metrics.status_breakdown),
            "recent_runs": load_recent_runs(repo),
        },
    )


@router.get("/about", response_class=HTMLResponse)
def about(request: Request) -> HTMLResponse:
    """What the platform is, how it is built, and what is implemented versus planned."""
    return render(
        request,
        "about.html",
        {
            "page_title": "About",
            "active_nav": "about",
            "stages": STAGE_ORDER,
            "agent_profiles": AGENT_PROFILES,
        },
    )
