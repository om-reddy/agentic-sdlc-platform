# ADR-0004: Read-only public dashboard and its security posture

- **Status:** Accepted
- **Date:** 2026-12-15

## Context

The dashboard is intended to be publicly reachable without sign-in, so that anyone can
explore it. It displays text that will eventually be produced by LLMs (artifacts, review
findings, event messages), which must be treated as untrusted. The public demo must not need
or expose any API key.

## Decision

- **Read-only by construction.** The application registers only `GET` routes; other methods
  return `405`. Each request uses a read-only SQLite connection. There are no forms that
  change data and no sign-in.
- **No secrets required.** The demo reads only its own database. Settings contain no
  secrets and are validated with Pydantic.
- **Strict HTTP security headers** on every response, including errors and static files:
  a Content-Security-Policy that allows scripts, styles, fonts and connections only from the
  application itself (`default-src 'none'`, no inline scripts or styles, no `eval`), plus
  `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy`,
  `Permissions-Policy`, `Cross-Origin-Opener-Policy` and `Cross-Origin-Resource-Policy`.
- **Untrusted text is always escaped.** Jinja2 auto-escaping is on; templates do not use
  `|safe`. Artifact content is shown as plain text and never rendered as Markdown or HTML.
  Code diffs are only split into lines and labelled by their first character for colouring.
- **htmx is hardened:** vendored locally, with `allowEval`, `allowScriptTags` and injected
  indicator styles disabled.
- **Validated input.** Query parameters and path IDs are parsed by Pydantic and FastAPI
  (enums, dates, page bounds, an ID pattern and length limit). Invalid input returns a
  generic `400` page that does not echo the input; unknown records return `404`; unexpected
  errors return a generic `500` page and are logged server-side.
- **Less surface:** the automatic OpenAPI and documentation pages are disabled, and the
  server does not send a `Server` header.

## Alternatives considered

- **Sign-in for the demo.** Unnecessary for synthetic data and a barrier for visitors.
- **Rendering artifacts as Markdown.** Better formatting, but introduces an HTML rendering
  path for untrusted content and a sanitizer dependency.
- **A relaxed CSP with inline styles** for charts. Simpler templates, but weakens the main
  defence against injected content. Charts use SVG attributes instead.

## Consequences

- A visitor cannot change any data through the application.
- Tests verify the security headers, `GET`-only routes, the read-only connection, `405`
  for write methods, generic error pages, and that hostile artifact content (script tags,
  event handlers, `javascript:` links) is rendered as escaped text.
- Approval actions planned for the dashboard (roadmap Stage 9) will require authentication,
  CSRF protection and a writable path; that change needs its own ADR.
- HTTP Strict Transport Security (HSTS) and other deployment-level headers are deferred to
  the deployment work.
