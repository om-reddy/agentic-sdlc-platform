"""Health check used by hosting platforms and monitoring to see that the app is up."""

from fastapi import APIRouter

from agentic_sdlc import __version__

router = APIRouter()


@router.get("/healthz")
def healthz() -> dict[str, str]:
    """Report that the application is running. Deliberately reveals no internal details."""
    return {"status": "ok", "version": __version__}
