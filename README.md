# Agentic SDLC Platform

[![CI](https://github.com/om-reddy/agentic-sdlc-platform/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/om-reddy/agentic-sdlc-platform/actions/workflows/ci.yml)

An engineering command center for AI-assisted software delivery. The goal is a platform in which
specialized agents take a feature request through requirements, design, code, review, test
and release, with human approval at key decisions and full visibility into every step, token
and cost.

| Today | What it is |
|---|---|
| **Implemented** | A requirements agent that runs from the command line on a real AI model, and a read-only dashboard |
| **Demonstrated with synthetic data** | The complete seven-stage workflow, as shown in the dashboard |
| **Planned** | The orchestrator, the other agents, approval actions, and live runs in the dashboard |

> **Live demo:** <https://agentic-sdlc.arekuti.com/>, a read-only dashboard with no sign-in
> ([deployment details](#deployment)).
>
> **Current status:** the read-only dashboard is implemented and deployed, and runs on
> **deterministic synthetic data** for Acme Bookstore, a fictional company. **Live AI agents
> are not part of the dashboard yet.** The first agent, which turns a one-line feature idea
> into validated user stories, runs from the [command line](#command-line-requirements-agent) and has been
> [validated with a real model](#measured-results); the rest are the next stages of the
> [roadmap](docs/roadmap.md).

## Contents

- [Problem and vision](#problem-and-vision)
- [What is implemented](#what-is-implemented)
- [Measured results](#measured-results)
- [Requirements traceability](#requirements-traceability)
- [Screenshots](#screenshots)
- [Architecture](#architecture)
- [Technology stack](#technology-stack)
- [Getting started](#getting-started)
- [Quality checks](#quality-checks)
- [Continuous integration](#continuous-integration)
- [Deployment](#deployment)
- [Demo data and limitations](#demo-data-and-limitations)
- [Security and design principles](#security-and-design-principles)
- [Status and roadmap](#status-and-roadmap)
- [Documentation](#documentation)
- [License](#license)

## Problem and vision

AI coding agents can produce requirements, designs, code and tests, but using them in a real
delivery process raises engineering questions: Which agent did what, and why? Where does work
get stuck or repeated? Which changes did a human approve? What did each feature cost? Can
agents be prevented from touching anything outside their task?

This project explores those questions by building, stage by stage, a multi-agent SDLC platform. Its
target design has:

- a fixed, auditable **seven-stage workflow**: Intake → Requirements → Design → Code →
  Review → Test → Release
- **specialized agents** with least-privilege tools, and **human approval gates** for
  high-risk decisions
- **end-to-end requirements traceability**: every design decision, code change, test, review
  and approval linked to the requirement that caused it ([status](#requirements-traceability))
- **observability**: every agent step, tool call, token count and estimated cost recorded
- a **dashboard** that makes delivery performance and agent behaviour visible.

The dashboard was built first, on synthetic data that uses the same domain model and database
schema that live runs will use ([ADR-0006](docs/adr/0006-dashboard-first-sequence.md)).

## What is implemented

**Requirements agent** (command line): turns a one-line feature idea into validated user stories, after
reading a copy of the sample project. See [Command line](#command-line-requirements-agent) and
[Measured results](#measured-results).

**Dashboard:** seven read-only pages. The runs, agents and results they show are synthetic.

| Page | What it shows |
|---|---|
| **Overview** | Total runs, success rate, average cycle time, rework rate, approval outcomes, estimated cost per run, 14-day activity chart, status breakdown and recent runs |
| **Runs** | All workflow runs with status and date filters and pagination |
| **Run details** | Feature request, run summary, SDLC stage timeline with attempts and rework, human approval decisions, artifacts, agent event log, token usage and illustrative cost |
| **Agent activity** | Per-agent responsibility, executions, success rate, average duration, tokens, rework and recent activity, filterable by agent and status |
| **Workflow** | Interactive seven-stage pipeline with status counts, stage success rates, average durations, rework, runs reaching each stage, and per-stage drill-down |
| **Artifacts** | Requirements, designs, code diffs, review reports, test reports and release notes, filterable by type and run, with a full-content viewer |
| **About** | Project purpose, workflow, architecture, and implemented versus planned capabilities |

All metrics are calculated from the database by tested service functions; none are
hardcoded. Every page labels its data as simulated.

## Measured results

The first agent reads the sample project through two read-only tools and returns validated requirements.
Results as of 2026-12-24:

| Question | Result |
|---|---|
| Does it work with a real model? | Two live runs of the wishlist idea succeeded, including a test that the answer uses a rule found only in the project's files |
| What does a run cost? | **Estimate from one measured run:** about $0.004, for 22,932 tokens in 19 seconds. Calculated from list prices on that day, not from a bill; other runs will differ |
| Is it safe if the model misbehaves? | Blocked paths, planted instructions, failures and interruptions are tested offline; no agent can write files |
| How is the code checked? | About 2,000 offline tests, Ruff, mypy and a dependency audit, on every pull request |
| How good are the answers? | Not measured yet. A review of one answer found correct facts and [five gaps](docs/architecture.md#live-validation), which start the planned evaluation set |

## Requirements traceability

A core objective of the platform is to answer two questions for any feature: *what was built
and tested for this requirement?* and *which requirement justifies this change?*

| Capability | Status |
|---|---|
| Validated requirements model: labelled user stories (`US1`), acceptance criteria and assumptions (`A1`), with checked references from criteria to assumptions | **Implemented** |
| Requirements agent that reads the sample project and returns this model | **Implemented**, tested offline and validated live once |
| Stored, versioned requirements that keep their identity across runs | Planned (Stage 4) |
| Designs, code changes, tests, reviews and approvals linked to stories | Planned (Stages 5 to 7) |
| Requirements Traceability Matrix in the dashboard | Planned (Stage 9) |

See [Requirements traceability](docs/architecture.md#requirements-traceability) in the
architecture document for the design and its current limits.

## Screenshots

These are the real dashboard pages with **synthetic demonstration data**. No AI agent produced the runs or
artifacts shown, and their costs use illustrative prices.

**Overview:** delivery metrics, run activity and status breakdown

![Dashboard overview with simulated metrics, a 14-day run activity chart and a status breakdown](docs/images/overview.png)

**Run details:** one simulated feature request through all seven stages, with rework and approvals

![Details of a simulated run: feature request, summary, seven-stage progress, timeline and human approvals](docs/images/run-details.png)

**Artifact details:** simulated requirements, shown as plain text and linked to their run

![A simulated requirements artifact with user stories, acceptance criteria and links to its run](docs/images/artifact-details.png)

## Architecture

```mermaid
flowchart LR
    browser["Browser"] -->|"GET only"| web["Web layer<br/>FastAPI routes, Jinja2 templates,<br/>security headers"]
    web --> services["Service layer<br/>metrics and page data"]
    services --> repo["Repository<br/>all SQL"]
    web -->|"read-only connection"| repo
    repo --> db[("SQLite")]
    seed["Synthetic data generator"] -->|"at startup"| repo
    agents["Orchestrator and more agents<br/>(planned)"] -.->|"live runs"| repo
    cli["Requirements agent<br/>(command line)"] -->|"read-only tools"| sample["Temporary copy of<br/>the sample project"]
    cli --> result["requirements.json<br/>(local file)"]
```

- **Domain** (`agentic_sdlc.domain`): immutable Pydantic models shared by every layer. Each
  record carries an `execution_mode` of `simulated` or `live`.
- **Storage** (`agentic_sdlc.storage`): SQLite schema and `WorkflowRepository`, the only
  module that contains SQL.
- **Services** (`agentic_sdlc.services`): metrics and page data as testable functions.
- **Web** (`agentic_sdlc.web`): routes, templates, security headers and static assets; no SQL
  and no business rules.
- **Demo** (`agentic_sdlc.demo`): deterministic synthetic data for Acme Bookstore.

See [docs/architecture.md](docs/architecture.md) for layers, request flow, database design,
page data sources and the security model.

## Technology stack

| Concern | Choice |
|---|---|
| Language | Python 3.12 |
| Environment and dependencies | [uv](https://docs.astral.sh/uv/), with a committed lockfile |
| Web | FastAPI, uvicorn, Jinja2 (server-rendered) |
| Interactivity | htmx 2.0.11, vendored locally |
| Styling | Tailwind CSS v4 (standalone CLI, no Node.js) and inline SVG charts |
| Data | SQLite (standard library) and Pydantic v2 |
| Quality | pytest, Ruff, mypy |
| LLM provider | Anthropic Python SDK behind a provider-neutral client interface (Stage 2, command line only) |

The reasons for each choice are recorded in [ADR-0001](docs/adr/0001-python-application-stack.md).

## Getting started

**Prerequisites:** [git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/getting-started/installation/).
uv installs the correct Python version (3.12) automatically. No API key is needed.

```bash
git clone https://github.com/om-reddy/agentic-sdlc-platform.git
cd agentic-sdlc-platform
uv sync                  # create .venv and install the locked dependencies
uv run agentic-sdlc-web  # start the dashboard
```

Open <http://127.0.0.1:8000>. On startup the application creates `data/demo.sqlite3` and
fills it with fresh synthetic data dated relative to today.

### Configuration

All settings are optional environment variables. None are secrets.

| Variable | Default | Purpose |
|---|---|---|
| `AGENTIC_SDLC_DB_PATH` | `data/demo.sqlite3` | SQLite database file |
| `AGENTIC_SDLC_SEED_DEMO` | `true` | Replace simulated data at startup |
| `AGENTIC_SDLC_DEMO_DATE` | today (UTC) | Fixed reference date for the demo data, `YYYY-MM-DD` |
| `HOST` | `127.0.0.1` | Network interface to listen on |
| `PORT` | `8000` | Port to listen on |

### Command line: requirements agent

The `agentic-sdlc` command runs the first agent. It turns a one-line feature idea into a summary, user
stories with acceptance criteria, assumptions and open questions. To fit them to the existing product, the
agent reads a temporary copy of the fictional [sample project](examples/acme-bookstore/README.md). It can't
change anything.

`ask` sends **several requests to the Anthropic API, which are billed**, within fixed limits. `check` is
offline.

> **Status:** tested offline, and validated once with a real model on 2026-12-24. Results still need a
> person's review (see [Live validation](docs/architecture.md#live-validation)).

**Credentials** (one of):
1. **Preferred:** sign in with the Anthropic CLI, `ant auth login`. Installing the `ant` CLI
   is a separate step.
2. **Or** an API key in a git-ignored `.env` file. Copy `.env.example` to `.env`, set
   `ANTHROPIC_API_KEY`, and add `--env-file .env` to each command:
   `uv run --env-file .env agentic-sdlc check`.

```bash
uv run agentic-sdlc check   # offline: validates settings and credentials, sends no request
uv run agentic-sdlc ask "Acme Bookstore needs a wishlist feature"
```

`ask` prints the requirements, where it saved them, and what the run used:

```text
---
Saved: /path/to/agentic-sdlc-platform/.workspaces/<run ID>/output/requirements.json
Model requests: 3 | Tool calls: 6 | Corrections: 0
Tokens: input 9,214, output 2,020, total 11,234 (cache read 0, cache write 0)
Model: claude-haiku-5-5 | Prompt: requirements-v2 | Request ID: req_...
```

(Illustrative numbers.) A person must review the result: it has a valid structure, but its content can be
wrong.

`ask` also writes a JSON log to stderr: one line for each request and tool call, and a final one with the
outcome and totals. It never contains the idea, the prompt, file paths or contents, the model's output or a
credential. Add `2>/dev/null` to hide it, along with any error messages.

The settings are optional environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `AGENTIC_SDLC_LLM_MODEL` | `claude-haiku-5-5` | Must be verified for tool use |
| `AGENTIC_SDLC_LLM_MAX_TOKENS` | 8,000 | Output tokens per request |
| `AGENTIC_SDLC_LLM_EFFORT` | `medium` | How much the model thinks |
| `AGENTIC_SDLC_LLM_TIMEOUT_SECONDS` | 60 | Per request |
| `AGENTIC_SDLC_LLM_MAX_RETRIES` | 2 | Not used by `ask`, which never retries automatically |
| `AGENTIC_SDLC_ANTHROPIC_BASE_URL` | `https://api.anthropic.com` | |
| `AGENTIC_SDLC_RUN_MAX_MODEL_REQUESTS` | 10 | Per run |
| `AGENTIC_SDLC_RUN_MAX_TOOL_CALLS` | 20 | Per run |
| `AGENTIC_SDLC_RUN_MAX_TOOL_RESULT_BYTES` | 65,536 | Content read from the project, per run |
| `AGENTIC_SDLC_RUN_MAX_ESTIMATED_TOKENS` | 100,000 | Per run. An estimate, **not a billing limit** |
| `AGENTIC_SDLC_RUN_MIN_OUTPUT_TOKENS` | 2,000 | Budget that must be left to send a request |
| `AGENTIC_SDLC_RUN_MAX_SECONDS` | 300 | Per run |
| `AGENTIC_SDLC_WORKSPACE_RETENTION_DAYS` | 30 | Older saved results are deleted by the next `ask` |

`uv run agentic-sdlc --help` lists them, with the exit codes: 0 success, 1 model request
failed, 2 usage error, 3 configuration or workspace error, 4 invalid idea, 5 limit reached,
6 no valid answer, 7 result not saved, 70 internal error, 130 interrupted. Results aren't stored in
the database or shown in the dashboard yet. Details are in
[architecture: CLI](docs/architecture.md#cli-stage-2).

### Development

```bash
# Auto-reload on code changes
uv run uvicorn agentic_sdlc.web.app:create_app --factory --reload

# Seed a database file without starting the server (optional; the app seeds at startup)
uv run python -m agentic_sdlc.demo.seed --db data/demo.sqlite3

# Rebuild the CSS after changing templates or styles (macOS and Linux)
scripts/build_css.sh
```

`scripts/build_css.sh` downloads a pinned Tailwind CSS standalone binary into `.tools/`
(ignored by git), verifies its checksum and writes the minified stylesheet that is committed
to the repository. See [src/agentic_sdlc/web/styles/README.md](src/agentic_sdlc/web/styles/README.md).

## Quality checks

```bash
uv run pytest              # tests: offline, no network or API key needed
uv run ruff format --check # formatting
uv run ruff check          # linting
uv run mypy                # type checking
```

One further test runs `ask` against the real Anthropic API, with at most four **billed** completion
requests and a budget of 30,000 estimated tokens. It checks tool use, structure, saving and grounding
([details](docs/architecture.md#live-validation)). It's skipped unless you opt in, and CI never runs it. It
uses the same credentials as the [command line](#command-line-requirements-agent):

```bash
AGENTIC_SDLC_RUN_INTEGRATION=1 uv run pytest tests/test_live_requirements_agent.py -v
```

The tests cover domain validation, the repository, the synthetic data generator, every
metric (against hand-built data and against known values from the default demo data), every
page, input validation, security headers, read-only behaviour and escaping of untrusted
artifact content.

## Continuous integration

GitHub Actions runs the [CI workflow](.github/workflows/ci.yml) on every pull request into
`main`, on every push to `main`, and on demand. It has two independent jobs:

| Job | What it checks |
|---|---|
| **Quality checks** | Installs Python 3.12 and the exact dependencies in `uv.lock` (`uv sync --locked`, which fails if the lockfile is out of date), then runs the four commands above: formatting, linting, type checking and tests |
| **Dependency audit** | Checks every package in `uv.lock` against the [OSV](https://osv.dev/) vulnerability database with `uv audit`, and fails on any known vulnerability |

The workflow needs no secrets or API keys, has read-only access to the repository, and pins
each third-party action to a full commit SHA.

## Deployment

> **Status: deployed.** The public demo is live at
> <https://agentic-sdlc.arekuti.com/>. The original address,
> <https://agentic-sdlc-platform-abjd.onrender.com/> (first deployed 2026-12-17), stays available
> as a fallback.

**What the demo is:** the same read-only dashboard you get locally, showing deterministic
synthetic data for the fictional Acme Bookstore. It needs no sign-in and no API key, accepts
only read requests, and stores nothing between restarts. No AI agents run behind it: every
run, agent event, artifact and cost is simulated, and every page says so.

The demo runs on a **paid Render web service** ($7 per month), described by
[`render.yaml`](render.yaml) ([ADR-0007](docs/adr/0007-render-free-web-service-deployment.md),
[ADR-0010](docs/adr/0010-paid-instance-and-custom-domain.md)):

```mermaid
flowchart LR
    visitor["Visitor"] -->|HTTPS| proxy["Render proxy<br/>TLS, HTTP to HTTPS redirect"]
    proxy -->|"HTTP on PORT"| app["agentic-sdlc-web<br/>one uvicorn worker"]
    app --> sqlite[("SQLite on the instance's<br/>ephemeral filesystem")]
    github["GitHub main<br/>after CI passes"] -->|"build: uv sync --locked --no-dev"| app
```

| Setting | Value |
|---|---|
| Runtime and plan | Native Python runtime, plan `0.5c-512mb` (0.5 CPU, 512 MB), one instance |
| Python | From `.python-version` (3.12), installed by Render |
| Build | `uv sync --locked --no-dev` (uv 0.13.15, exactly the locked runtime dependencies) |
| Start | `.venv/bin/agentic-sdlc-web` (the same entry point as `uv run agentic-sdlc-web`) |
| Health check | `GET /healthz` returns `{"status": "ok", "version": ...}` |
| Deploys | Automatic for commits on `main`, after their CI checks pass |
| Secrets, disks, databases | None |

**Local and production differ in a few environment variables, and in how dependencies are
installed and the server is started.** Production installs only the runtime dependencies
(`uv sync --locked --no-dev`, without test and lint tools) and starts the entry point directly
from the virtual environment (`.venv/bin/agentic-sdlc-web`); locally, `uv run agentic-sdlc-web`
uses the full development environment. The environment variables:

| Variable | Local default | On Render |
|---|---|---|
| `HOST` | `127.0.0.1` | `0.0.0.0` (set in `render.yaml`) |
| `PORT` | `8000` | Set by Render (default `10000`) |
| `UV_NO_MANAGED_PYTHON` | Not set (uv-managed Python) | `1` (Render's system Python) |
| `UV_VERSION` | Not used | `0.13.15` |
| `FORWARDED_ALLOW_IPS` | Not set (uvicorn trusts only `127.0.0.1`) | `*`, set by Render by default |

**Behaviour on Render:**

- **Ephemeral storage:** the SQLite database is created at startup and filled with fresh
  synthetic data. Every deploy or restart starts from an empty filesystem and regenerates the
  same data, dated relative to that day. Nothing needs to be preserved.
- **No cold starts:** only Free services stop when they are idle. Until the upgrade to a paid plan,
  the first visit after a quiet period could take about a minute.
- **Demo dates:** the data is dated relative to the last start. The service no longer restarts when
  idle, so the dates get older until the next deploy or restart. The charts stay complete.
- **Plan changes belong in `render.yaml`:** when that file changes on `main`, Render applies it and
  overwrites conflicting changes made in its dashboard.
- **HTTPS:** Render terminates TLS and redirects HTTP to HTTPS (`301`). The application adds
  `Strict-Transport-Security: max-age=31536000` to responses it serves over HTTPS; this was
  verified on the live service after the first deployment.

**To reproduce the deployment:**

1. Fork or push this repository to GitHub.
2. In the Render Dashboard, choose **New > Blueprint** and connect the repository.
3. In your copy of `render.yaml`, remove the `domains` entry, which belongs to this project's own
   service. Set `plan: free` if you don't want a paid service.
4. Render reads `render.yaml` and proposes one web service. No values need to be entered; apply it.
5. When the deploy finishes and the health check passes, open the service's
   `onrender.com` URL.

**Migrating a service created from an earlier Blueprint:** an earlier version of
`render.yaml` set `UV_PYTHON_PREFERENCE=only-system`, which makes the build fail with
"the argument `UV_NO_MANAGED_PYTHON` (environment variable) cannot be used with
`--python-preference`". Render keeps existing environment variables when they are removed
from `render.yaml`, so if you applied that earlier Blueprint, delete `UV_PYTHON_PREFERENCE`
from the service's **Environment** settings in the Render Dashboard before retrying the
deployment. This is a one-time cleanup; services created from the current `render.yaml` are
not affected.

## Demo data and limitations

- **Synthetic:** all runs, agent events, approvals, artifacts and metrics are generated for
  **Acme Bookstore, a fictional company**. Feature requests, people and results are invented.
- **Deterministic:** a fixed random seed produces the same 32 runs over the 30 days before the
  reference date: succeeded runs (some with a review-and-rework loop), runs that failed
  testing, runs rejected at design approval, one running and one awaiting approval
  ([ADR-0005](docs/adr/0005-deterministic-synthetic-data.md)).
- **Illustrative costs:** token counts are simulated, and costs use illustrative prices of
  $3 per million input tokens and $15 per million output tokens. They are not billing data.
- **No live agents in the dashboard:** nothing on the dashboard is produced by an AI model
  yet. The command-line requirements agent saves its results as local files only.
- **Read-only:** approvals are displayed, not actionable.
- **Demo scale:** metrics are aggregated in Python, which suits the demo dataset; larger
  live datasets will need SQL aggregation and additional indexes.

## Security and design principles

- **Read-only by construction:** only `GET` routes; every request uses a read-only database
  connection; write methods return `405`.
- **No secrets:** the demo needs no API key or credentials. The command-line agent reads
  its credential from `ant auth login` or a git-ignored `.env`, and never prints or logs it.
- **Strict Content-Security-Policy:** scripts and styles only from the application itself; no
  inline scripts or styles, no third-party CDNs, no `eval`; framing denied. Additional
  security headers on every response.
- **Untrusted content is escaped:** artifact content (which will come from LLMs) is shown as
  plain text and never rendered as HTML or Markdown.
- **Validated input:** filters and IDs are validated; errors return generic pages without
  internal details.
- **Clear boundaries:** domain, storage, services and web are separate, independently tested
  modules; all SQL is in one repository class with parameterized queries.
- **Simulated and live share one model:** the dashboard is built on the data model that live
  runs will use, so it is not a mock-up.
- **Least privilege for agents:** the requirements agent has two read-only tools, limited to a
  disposable copy of the sample project, and fixed limits per run. No agent can write files.
- **Agent output is untrusted:** it is validated against a strict model and printed without terminal
  controls. Text in project files can still influence it, so a person must review it.
- **Supply chain:** dependencies pinned in `uv.lock`; htmx vendored with its license and
  checksum; the Tailwind binary verified against its published checksum.

Planned agent-side controls (permissions enforced by an orchestrator, secret redaction, a wider set of
prompt-injection tests, human approval gates and cost tracking) are described in the
[roadmap](docs/roadmap.md).

## Status and roadmap

| Area | Status |
|---|---|
| Project foundation: tooling, package layout, ADRs, CLI `check`, settings | Implemented |
| Demo dashboard (Stage 1B): overview, runs, run details, agents, workflow, artifacts, about | Implemented |
| Documentation: README, architecture, ADRs | Implemented |
| Continuous integration: quality checks and dependency audit (GitHub Actions) | Implemented |
| Public deployment (Render) | Deployed: <https://agentic-sdlc.arekuti.com/> (synthetic data only) |
| First agent (Stage 2): LLM client, requirements agent, CLI `ask` and `check` | Implemented (tested offline and live; its plain-text agent was extended in Stage 3) |
| Tools and structured outputs (Stage 3): [workspace](docs/architecture.md#workspace-stage-3), read-only [tools](docs/architecture.md#tools-stage-3), [bounded runs](docs/architecture.md#bounded-agent-runs-stage-3) and a requirements agent that uses them | Implemented (tested offline and in CI on Linux; validated live on 2026-12-24) |
| Live agents: orchestration, specialized agents, review and testing, approval gates, observability and cost tracking | Planned (roadmap Stages 4–8) |
| Dashboard approval actions | Planned (roadmap Stage 9) |

The full plan, with objectives and definitions of done for each stage, is in
[docs/roadmap.md](docs/roadmap.md).

## Documentation

- [Architecture](docs/architecture.md)
- [Architecture Decision Records](docs/adr/README.md)
- [Roadmap](docs/roadmap.md)
- [Vendored htmx](src/agentic_sdlc/web/static/vendor/htmx/README.md)

## License

This project is released under the [MIT License](LICENSE): you may use, copy, modify, merge,
publish, distribute, sublicense and sell copies of it, provided the copyright notice and
permission notice are included. It is provided without warranty.

Third-party components keep their own licenses: the vendored htmx library is distributed under
its [0BSD license](src/agentic_sdlc/web/static/vendor/htmx/LICENSE), and the generated
stylesheet includes the Tailwind CSS MIT notice. Python dependencies are installed separately
and are not part of this repository.
