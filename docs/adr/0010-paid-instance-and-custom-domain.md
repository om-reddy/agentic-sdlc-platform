# ADR-0010: Paid Render instance and a custom domain for the public demo

- **Status:** Accepted (HTTPS verified on the custom domain; see [Verification](#verification))
- **Date:** 2026-12-24
- **Changes:** the Free plan and the single `onrender.com` address of
  [ADR-0007](0007-render-free-web-service-deployment.md). Its other decisions stay in force.

## Context

The public demo is the first thing a reviewer sees. On the Free plan, Render stopped the service after 15
minutes without traffic, and the next visitor waited about a minute or briefly saw an error page. The
address also contained a generated suffix, which is hard to remember.

## Decision

- **Plan:** the smallest paid plan, `0.5c-512mb` (0.5 CPU, 512 MB, $7 per month in December 2026). It
  doesn't stop when idle.
- **Main address:** `https://agentic-sdlc.arekuti.com`, a subdomain that points to the service with a
  CNAME record. Render issues and renews its TLS certificate and redirects HTTP to HTTPS.
- **Fallback:** the `onrender.com` address stays enabled.
- **Configuration:** the plan and the domain are declared in `render.yaml`. When that file changes on
  `main`, Render overwrites conflicting settings, so leaving `plan: free` there would undo the upgrade at
  the next change.

## Alternatives considered

- **Stay on the Free plan:** no cost, but the first impression is a slow or failing page.
- **Send regular requests to keep a Free service awake:** works around the plan's limits, and depends on
  another service.
- **A larger plan:** not needed. The demo serves small pages from a small database.
- **Redirect or disable the `onrender.com` address:** one address is tidier, but it would remove the
  fallback. It can be reconsidered when the domain has proved reliable.

## Consequences

- The demo costs $7 per month, plus the domain registration.
- Visitors no longer wait for a cold start.
- The demo data is dated at startup. Without idle restarts, its dates get older until the next deploy.
  Refreshing it daily would need a code change.
- The demo now also depends on the domain's registration and DNS. If either fails, the fallback still works.
- The application sends `Strict-Transport-Security` for one year, so a browser that has visited the domain
  refuses plain HTTP there. The header has no `includeSubDomains`, so other names under `arekuti.com`
  aren't affected.
- The same pages are available at two addresses. A canonical link could tell search engines which one to
  prefer.
- Anyone who reproduces the deployment must remove the `domains` entry from their copy.

## Verification

Checked on 2026-12-24, before documents named the domain as the main address:

- `https://agentic-sdlc.arekuti.com/healthz` returns `200` over HTTPS with a valid certificate for that name.
- Plain HTTP receives a `301` redirect to HTTPS.
- The security headers and the content of every main page are identical at both addresses.

To check after `render.yaml` is merged: the service still has the paid plan and both addresses.
