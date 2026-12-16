"""Jinja2 template setup shared by all pages.

Autoescaping is switched on explicitly for every template: any value inserted with
``{{ ... }}`` is HTML-escaped, so text such as ``<script>`` is displayed, never executed.
``StrictUndefined`` makes a misspelled template variable an error instead of blank output.
"""

from pathlib import Path
from typing import Any

from fastapi import Request
from fastapi.templating import Jinja2Templates
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from starlette.responses import HTMLResponse

from agentic_sdlc import __version__
from agentic_sdlc.web.formatting import FILTERS
from agentic_sdlc.web.navigation import NAV_ITEMS

WEB_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"


def static_url(path: str) -> str:
    """URL of a static file, with the app version appended so browsers refetch on upgrade."""
    return f"/static/{path}?v={__version__}"


environment = Environment(
    loader=FileSystemLoader(TEMPLATES_DIR),
    autoescape=True,
    undefined=StrictUndefined,
)
environment.globals.update(static_url=static_url, nav_items=NAV_ITEMS, app_version=__version__)
environment.filters.update(FILTERS)

templates = Jinja2Templates(env=environment)


def render(
    request: Request,
    template: str,
    context: dict[str, Any] | None = None,
    *,
    status_code: int = 200,
) -> HTMLResponse:
    """Render a page template. Every page must provide ``page_title`` and ``active_nav``."""
    return templates.TemplateResponse(request, template, context or {}, status_code=status_code)
