# ADR-0007: Public demo on a Render Free web service

- **Status:** Accepted (the first deployment succeeded; see [Outcome](#outcome))
- **Date:** 2026-12-17

## Context

The read-only dashboard ([ADR-0004](0004-read-only-dashboard-security.md)) needs a public
URL so it can be evaluated without a local setup. It needs no secrets, keeps no state worth
preserving (its data is regenerated at startup, [ADR-0005](0005-deterministic-synthetic-data.md)),
and serves very little traffic. The host should therefore be free, deploy from GitHub, and
need no database service or persistent storage.

## Decision

Deploy to a **Render Free web service** described by a Blueprint (`render.yaml`) in the
repository root.

- **Native Python runtime, not Docker.** Render's Python runtime installs uv automatically
  when `uv.lock` is present and reads `.python-version`. A Dockerfile would add a second
  build definition to maintain without changing the result.
- **Build:** `uv sync --locked --no-dev`: exactly the locked runtime dependencies; fails if
  the lockfile is stale. `UV_VERSION` pins uv to the version used locally and in CI.
- **Python:** the system Python that Render installs from `.python-version`, selected with
  `UV_NO_MANAGED_PYTHON=1`. Locally the project prefers a uv-managed Python
  (`python-preference = "only-managed"` in `pyproject.toml`), which uv installs under the
  home directory; Render does not document that build-time files outside the project
  directory exist at runtime. The environment variable overrides the `pyproject.toml`
  setting on Render only, so local development and CI are unchanged.
  - Render's build environment sets `UV_NO_MANAGED_PYTHON` itself, although its
    documentation does not mention it. The first deploy set `UV_PYTHON_PREFERENCE=only-system`
    instead, and `uv sync` failed with "the argument `UV_NO_MANAGED_PYTHON` (environment
    variable) cannot be used with `--python-preference`": uv treats the two as mutually
    exclusive command-line options, even though they ask for the same thing. Setting both
    reproduces the error locally; setting only `UV_NO_MANAGED_PYTHON` builds successfully.
  - The Blueprint therefore sets `UV_NO_MANAGED_PYTHON=1` (the same variable Render sets, so
    nothing conflicts, and the behaviour does not depend on an undocumented default) and
    must never set `UV_PYTHON_PREFERENCE`. A test in `tests/test_deployment.py` enforces this.
- **Start:** the project's own entry point, `.venv/bin/agentic-sdlc-web`, with `HOST=0.0.0.0`
  and Render's `PORT`. The entry point now fixes **one worker** explicitly, because uvicorn
  otherwise reads Render's `WEB_CONCURRENCY`, and several workers would each re-seed the same
  SQLite file.
- **Storage:** the SQLite file lives on the instance's ephemeral filesystem and is recreated
  and re-seeded on every start. No persistent disk or database service.
- **Health check:** `healthCheckPath: /healthz`, which reveals only status and version.
- **Deploys:** `autoDeployTrigger: checksPass`, so a commit on `main` is deployed only after
  its CI checks pass.
- **HTTPS headers:** Render terminates TLS and redirects HTTP to HTTPS. The application adds
  `Strict-Transport-Security: max-age=31536000` only to responses whose scheme is HTTPS. It
  has no `includeSubDomains` or `preload`, because the demo uses a single `onrender.com`
  host name.
- **Proxy headers:** no extra configuration. Render sets `FORWARDED_ALLOW_IPS=*` for Python
  services, so uvicorn trusts the forwarded headers from Render's proxy. When the proxy
  supplies `X-Forwarded-Proto: https`, uvicorn recognizes the request scheme as `https` and
  the security middleware adds HSTS. Render does not document this header, so it was to be
  verified after the first deployment (it was; see [Outcome](#outcome)); without it, HSTS
  would simply not be sent and Render's HTTP-to-HTTPS redirect would still apply. The
  application is reachable only through that proxy, uses the forwarded scheme only to decide
  whether to send HSTS, and does not rely on forwarded client addresses.

## Alternatives considered

- **Docker on Render:** more control, but a second build definition and slower builds, with
  no requirement that needs it.
- **Other free hosts or a container platform:** comparable, but Render supports uv natively,
  deploys from GitHub after checks pass, and describes the service in a reviewed file.
- **Persistent disk or a managed database:** not available on the Free plan and not needed:
  the data is synthetic and regenerated.
- **Restricting `FORWARDED_ALLOW_IPS` to Render's proxy addresses:** Render does not publish
  them, and the application does not rely on client addresses.

## Consequences

- No secrets are configured anywhere; the deployment can be reproduced from the repository.
- Free services spin down after 15 minutes without traffic, and the first request after that
  takes about a minute. Every start regenerates the demo data dated relative to that day.
- Render may restart a Free service at any time; this is harmless because nothing is stored.
- Free services count against the workspace's monthly instance hours and build minutes.
- Whether Render sends `X-Forwarded-Proto` (and so whether HSTS is sent) is not documented;
  the first deployment confirmed that it does (see [Outcome](#outcome)).
- One-time migration for services created from the earlier Blueprint: Render keeps existing
  environment variables when they are removed from `render.yaml` ("Render preserves existing
  environment variables, even if you omit them from the Blueprint file",
  https://render.com/docs/blueprint-spec). A service that was created with
  `UV_PYTHON_PREFERENCE=only-system` keeps that variable, and its builds keep failing, until
  it is deleted manually from the service's Environment settings in the Render Dashboard.
  Services created from the current `render.yaml` never have it.

## Outcome

Accepted on 2026-12-17, after the first successful deployment from this Blueprint (the build
fix in PR #7 included). The service is live at
<https://agentic-sdlc-platform-abjd.onrender.com/>. Verified on the live service:

- `GET /healthz` returns `{"status":"ok","version":"0.1.0"}`.
- Plain HTTP requests receive a `301` redirect to the HTTPS URL from Render's proxy.
- HTTPS responses carry `Strict-Transport-Security: max-age=31536000`, along with the
  Content-Security-Policy and the other security headers. Because the application sends
  HSTS only when it sees the request scheme as `https`, this confirms that Render supplies
  the forwarded scheme and that no extra proxy configuration is needed.
- The deployed About page still states that all data is synthetic and that no AI agents are
  running behind the dashboard.
