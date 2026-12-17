"""Command-line entry point that runs the dashboard with uvicorn.

    uv run agentic-sdlc-web

Environment variables (both optional):
- ``HOST``: network interface. Default ``127.0.0.1``; use ``0.0.0.0`` in a hosted container.
- ``PORT``: port to listen on (most hosting platforms set this). Default ``8000``.

The server always runs a single worker process: every worker would re-seed the same SQLite
file at startup, and one worker is enough for a read-only demo.

Application settings (database path, demo date) are described in ``web/settings.py``.
"""

import os

import uvicorn


def main() -> None:
    """Start the web server."""
    uvicorn.run(
        "agentic_sdlc.web.app:create_app",
        factory=True,
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
        # Explicit, because uvicorn otherwise reads WEB_CONCURRENCY, which hosts such as
        # Render set to their recommended process count.
        workers=1,
        server_header=False,  # do not advertise the server software in responses
        proxy_headers=True,  # trust X-Forwarded-* from the hosting platform's proxy
    )
