# ADR-0001: Python application stack

- **Status:** Accepted
- **Date:** 2026-12-15

## Context

The platform will orchestrate LLM-based agents, store workflow state and present results in a
web dashboard. It needs a mature LLM SDK, strong data validation, fast feedback from tests and
static checks, and a web layer that is small enough to audit. The first deliverable is a
read-only dashboard served publicly, so the frontend must work under a strict
Content-Security-Policy without third-party scripts.

## Decision

| Concern | Choice |
|---|---|
| Language | Python 3.12+ |
| Environment and dependencies | `uv`, with a committed lockfile (`uv.lock`) and uv-managed Python |
| Data models and validation | Pydantic v2 |
| Web framework | FastAPI, served by uvicorn |
| Templates | Jinja2, server-rendered, with auto-escaping and `StrictUndefined` |
| Interactivity | htmx, vendored as a local file with its license |
| Styling | Tailwind CSS, built with the standalone CLI (no Node.js); the minified output is committed |
| Testing | pytest, offline by default |
| Linting and formatting | Ruff |
| Type checking | mypy, adopted gradually |
| LLM provider (planned) | Official Anthropic Python SDK behind a thin client interface |

## Alternatives considered

- **Single-page application (React or similar) with a JSON API.** More moving parts (a
  Node.js toolchain, client-side state, a larger dependency tree) for pages that are mostly
  tables and summaries. Rejected for this stage.
- **Django.** Full-featured, but its ORM, admin and auth are unnecessary for a read-only
  dashboard over a small schema.
- **Streamlit or similar dashboard frameworks.** Fast to start, but limited control over
  routing, HTTP security headers and the Content-Security-Policy.
- **Tailwind via CDN.** Simple, but loads third-party code at runtime and conflicts with the
  strict CSP.

## Consequences

- One language across agents, storage and web; every layer can be unit-tested with pytest.
- Server-rendered HTML keeps the attack surface small and the pages usable without
  JavaScript; htmx adds partial page updates where they help.
- The committed CSS must be rebuilt (`scripts/build_css.sh`) whenever templates change; a CI
  check for a stale build is a planned follow-up.
- The project depends on four runtime packages (FastAPI, Jinja2, Pydantic, uvicorn) and
  their transitive dependencies, all pinned in `uv.lock`.
