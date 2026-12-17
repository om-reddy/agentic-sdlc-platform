"""The FastAPI application: assembled by ``create_app()``.

Run locally:
    uv run agentic-sdlc-web
or, with auto-reload while developing:
    uv run uvicorn agentic_sdlc.web.app:create_app --factory --reload
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import HTMLResponse

from agentic_sdlc import __version__
from agentic_sdlc.demo.seed import prepare_database
from agentic_sdlc.web.routes import agents, artifacts, health, pages, runs, workflow
from agentic_sdlc.web.security import SecurityHeadersMiddleware
from agentic_sdlc.web.settings import WebSettings
from agentic_sdlc.web.templating import STATIC_DIR, render

logger = logging.getLogger(__name__)

_ERROR_MESSAGES: dict[int, str] = {
    400: "Some of the filter values or link parameters are not valid.",
    404: "The page you are looking for does not exist.",
    405: "This dashboard is read-only. That action is not allowed.",
}


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup: create the schema and refresh the simulated demo data for today's date."""
    settings: WebSettings = app.state.settings
    reference_date = settings.demo_reference_date or datetime.now(UTC).date()
    app.state.demo_reference_date = reference_date
    summary = prepare_database(
        settings.database_path, seed_demo=settings.seed_demo_data, reference_date=reference_date
    )
    if summary is not None:
        logger.info("Demo data refreshed: %d simulated runs (%s)", summary.runs, reference_date)
    yield


async def _http_error(request: Request, exc: Exception) -> HTMLResponse:
    """Friendly error page for 404, 405 and similar errors."""
    status_code = exc.status_code if isinstance(exc, StarletteHTTPException) else 500
    message = _ERROR_MESSAGES.get(status_code, "The request could not be completed.")
    return render(
        request,
        "error.html",
        {"page_title": "Error", "active_nav": "", "status_code": status_code, "message": message},
        status_code=status_code,
    )


async def _invalid_request(request: Request, exc: Exception) -> HTMLResponse:
    """Invalid query or path parameters: a friendly 400 page.

    FastAPI's default response echoes the submitted input and validation internals; this
    shows a short, generic message instead.
    """
    return render(
        request,
        "error.html",
        {
            "page_title": "Error",
            "active_nav": "",
            "status_code": 400,
            "message": _ERROR_MESSAGES[400],
        },
        status_code=400,
    )


async def _unexpected_error(request: Request, exc: Exception) -> HTMLResponse:
    """Last-resort handler: log the details server-side, show the visitor nothing internal."""
    logger.exception("Unhandled error while serving %s", request.url.path)
    return render(
        request,
        "error.html",
        {
            "page_title": "Error",
            "active_nav": "",
            "status_code": 500,
            "message": "Something went wrong on our side. Please try again later.",
        },
        status_code=500,
    )


def create_app(settings: WebSettings | None = None) -> FastAPI:
    """Build the application. Tests pass their own settings; production reads the environment."""
    app = FastAPI(
        title="Agentic SDLC Platform",
        version=__version__,
        lifespan=_lifespan,
        # The automatic API documentation pages load scripts from external CDNs (blocked by our
        # Content-Security-Policy) and are not needed for a read-only dashboard.
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.settings = settings or WebSettings.from_env()

    app.add_middleware(SecurityHeadersMiddleware)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    app.add_exception_handler(RequestValidationError, _invalid_request)
    app.add_exception_handler(Exception, _unexpected_error)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.include_router(health.router)
    app.include_router(pages.router)
    app.include_router(runs.router)
    app.include_router(agents.router)
    app.include_router(workflow.router)
    app.include_router(artifacts.router)
    return app
