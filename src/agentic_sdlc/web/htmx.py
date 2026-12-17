"""Helpers for htmx requests.

htmx adds request headers that say which part of the page it will replace. A list page uses
them to return just the results section instead of the whole page.
"""

from starlette.requests import Request
from starlette.responses import Response


def is_partial_request(request: Request, target: str) -> bool:
    """True for an htmx request that only needs the element with id ``target``.

    History-restore requests (browser back button with an empty history cache) always get
    the full page.
    """
    headers = request.headers
    return (
        headers.get("HX-Request") == "true"
        and headers.get("HX-History-Restore-Request") != "true"
        and headers.get("HX-Target") == target
    )


def vary_on_htmx[R: Response](response: R) -> R:
    """Mark a response that differs for htmx requests, so caches keep the versions apart."""
    response.headers["Vary"] = "HX-Request"
    return response
