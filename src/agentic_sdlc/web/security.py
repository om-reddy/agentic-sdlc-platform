"""HTTP security headers added to every response.

The Content-Security-Policy (CSP) tells the browser exactly which resources the page may
load. Scripts and styles may come only from this application ('self'): no inline scripts,
no inline styles, no third-party CDNs and no ``eval``. This blocks most cross-site scripting
attacks even if malicious text were ever displayed on a page.
"""

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

CONTENT_SECURITY_POLICY = "; ".join(
    [
        "default-src 'none'",  # deny everything not explicitly allowed below
        "script-src 'self'",  # our own scripts only (vendored htmx)
        "style-src 'self'",  # our own stylesheet only
        "img-src 'self' data:",
        "font-src 'self'",
        "connect-src 'self'",  # htmx requests go to this application only
        "base-uri 'none'",
        "form-action 'self'",
        "frame-ancestors 'none'",  # never display this site inside another site's frame
    ]
)

SECURITY_HEADERS: dict[str, str] = {
    "Content-Security-Policy": CONTENT_SECURITY_POLICY,
    "X-Frame-Options": "DENY",  # clickjacking protection for older browsers
    "X-Content-Type-Options": "nosniff",  # browsers must trust our declared content types
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=()",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
}


class SecurityHeadersMiddleware:
    """Adds ``SECURITY_HEADERS`` to every HTTP response, including errors and static files.

    Written as plain ASGI middleware: it only edits response headers as they are sent, and
    never buffers or reads the response body.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in SECURITY_HEADERS.items():
                    headers[name] = value
            await send(message)

        await self.app(scope, receive, send_with_headers)
