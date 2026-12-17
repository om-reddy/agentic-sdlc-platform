"""HTTP security headers added to every response.

The Content-Security-Policy (CSP) tells the browser exactly which resources the page may
load. Scripts and styles may come only from this application ('self'): no inline scripts,
no inline styles, no third-party CDNs and no ``eval``. This blocks most cross-site scripting
attacks even if malicious text were ever displayed on a page.

Strict-Transport-Security (HSTS) is added only to responses served over HTTPS, as the HSTS
standard (RFC 6797) requires. Behind a hosting proxy, uvicorn sets the request scheme from the
proxy's ``X-Forwarded-Proto`` header when it trusts that proxy (``FORWARDED_ALLOW_IPS``).
Local development over plain HTTP never receives it.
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

# One year; no includeSubDomains or preload, because the demo is served from a single host
# name on a domain this project does not own.
STRICT_TRANSPORT_SECURITY = "max-age=31536000"


class SecurityHeadersMiddleware:
    """Adds ``SECURITY_HEADERS`` to every HTTP response, including errors and static files,
    and ``Strict-Transport-Security`` to responses served over HTTPS.

    Written as plain ASGI middleware: it only edits response headers as they are sent, and
    never buffers or reads the response body.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        is_https = scope.get("scheme") == "https"

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in SECURITY_HEADERS.items():
                    headers[name] = value
                if is_https:
                    headers["Strict-Transport-Security"] = STRICT_TRANSPORT_SECURITY
            await send(message)

        await self.app(scope, receive, send_with_headers)
