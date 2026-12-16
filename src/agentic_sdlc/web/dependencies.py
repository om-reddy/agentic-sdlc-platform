"""FastAPI dependencies: shared building blocks injected into route functions."""

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Request

from agentic_sdlc.storage.database import connect
from agentic_sdlc.storage.repository import WorkflowRepository
from agentic_sdlc.web.settings import WebSettings


def get_settings(request: Request) -> WebSettings:
    """The settings the application was created with."""
    settings: WebSettings = request.app.state.settings
    return settings


def get_repository(
    settings: Annotated[WebSettings, Depends(get_settings)],
) -> Iterator[WorkflowRepository]:
    """Open one read-only SQLite connection for this request, and always close it afterwards.

    FastAPI may run this function, the route and the clean-up in different worker threads,
    so the connection is opened with ``check_same_thread=False``. It is still never shared:
    each request gets its own connection, used by one thread at a time, then closed.
    """
    conn = connect(settings.database_path, read_only=True, check_same_thread=False)
    try:
        yield WorkflowRepository(conn)
    finally:
        conn.close()


Repository = Annotated[WorkflowRepository, Depends(get_repository)]
"""Type to use in route signatures: ``def page(repo: Repository) -> ...``."""
