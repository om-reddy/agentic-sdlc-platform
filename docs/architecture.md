# Architecture

This document describes the platform as it is implemented today: a read-only engineering
dashboard over workflow data stored in SQLite, populated with deterministic synthetic runs
for the fictional company Acme Bookstore. Live agent execution is **planned, not
implemented**; the sections on live runs describe how it will plug into the existing design.

Decisions referenced here are recorded in [`docs/adr/`](adr/README.md).

## High-level architecture

```mermaid
flowchart LR
    browser["Browser<br/>(HTML + vendored htmx)"]

    subgraph web["Web layer: agentic_sdlc.web"]
        mw["Security headers middleware"]
        routes["Routes<br/>overview, runs, agents,<br/>workflow, artifacts, about, health"]
        tpl["Jinja2 templates<br/>auto-escaped"]
        deps["Per-request repository<br/>read-only connection"]
    end

    subgraph services["Service layer: agentic_sdlc.services"]
        svc["metrics, runs, agents,<br/>workflow, executions, artifacts"]
    end

    subgraph storage["Storage layer: agentic_sdlc.storage"]
        repo["WorkflowRepository<br/>all SQL"]
        schema["Schema and connections"]
    end

    db[("SQLite file<br/>data/demo.sqlite3")]
    domain["Domain models<br/>agentic_sdlc.domain"]
    seed["Demo data generator<br/>agentic_sdlc.demo"]
    live["Orchestrator and agents<br/>(planned)"]

    browser -->|GET| mw --> routes
    routes --> deps --> repo
    routes --> svc --> repo
    routes --> tpl
    repo --> schema --> db
    seed -->|"replace simulated records at startup"| repo
    live -.->|"live records (planned)"| repo
    domain -.- svc
    domain -.- repo
```

Solid arrows are implemented. The dashed arrow from the orchestrator is planned. Domain
models are shared by every layer.

## Layers and responsibilities

| Layer | Package | Responsibility |
|---|---|---|
| Domain | `agentic_sdlc.domain` | Immutable Pydantic models and enums for feature requests, runs, stage executions, agent events, approval decisions and artifacts. No I/O. |
| Storage | `agentic_sdlc.storage` | SQLite connections (`database.py`), schema and versioning (`schema.py`), and `WorkflowRepository` (`repository.py`), the only module that contains SQL. |
| Demo data | `agentic_sdlc.demo` | Deterministic generator of simulated runs for Acme Bookstore (`seed.py`, `scenarios.py`), plus a command-line seeder. |
| Services | `agentic_sdlc.services` | Business calculations and page data: overview metrics, run lists and details, agent summaries, workflow stage aggregation, execution lists and artifact views. Pure functions over domain models, plus thin `load_*` functions that call the repository. |
| Web | `agentic_sdlc.web` | FastAPI application factory, routes, settings, security headers, htmx helpers, display formatting, SVG chart geometry, Jinja2 templates and static assets. No SQL and no business rules. |
| LLM (Stage 2, in progress) | `agentic_sdlc.llm` | Provider-neutral boundary for model requests ([ADR-0008](adr/0008-llm-client-without-agent-framework.md)): request and response models with validated limits (`models.py`), a typed error hierarchy (`errors.py`), the `LLMClient` protocol (`client.py`), `FakeLLMClient`, a deterministic offline client for tests (`fake.py`), the Anthropic adapter's validated settings (`settings.py`), and `AnthropicClient`, the Anthropic adapter (`anthropic_client.py`), the only application module that imports the Anthropic SDK. Not yet used by any agent. |

Dependencies point inwards: web → services → storage → domain. Templates receive service
results and domain models; they never query the database. The LLM package imports only the
standard library and Pydantic: no provider SDK and no other application package, which tests
enforce.

## Request and response flow

1. The browser sends a `GET` request. All other HTTP methods return `405`.
2. `SecurityHeadersMiddleware` (pure ASGI) adds the Content-Security-Policy and other
   security headers to the response, including error pages and static files.
3. FastAPI validates query parameters and path IDs. List pages read their filters into
   Pydantic models (`RunFilters`, `ExecutionFilters`, `ArtifactFilters`, `WorkflowFilters`)
   built on a shared `ListFilters` base. Invalid input returns a generic `400` page.
4. The `get_repository` dependency opens a **read-only** SQLite connection for this request
   only and closes it when the response is complete.
5. The route calls one or more service functions, which call repository methods and return
   domain models or small result objects.
6. The route renders a Jinja2 template. For htmx requests that target a results section
   (identified by the `HX-Request` and `HX-Target` headers), only that partial template is
   rendered. These responses set `Vary: HX-Request`.
7. Unknown records return a friendly `404` page; unexpected errors return a generic `500`
   page and are logged on the server.

At startup, the application's lifespan handler creates the schema if needed and, unless
disabled, replaces all simulated records with freshly generated data dated relative to the
current UTC date. Live records are never touched.

## Database and repository design

Six tables mirror the domain models, with column names equal to model field names:

| Table | Holds | Key relationships |
|---|---|---|
| `feature_requests` | The request a run implements | Referenced by runs |
| `workflow_runs` | One run of the workflow: status, timing, tokens, estimated cost | `feature_request_id` |
| `stage_executions` | One stage of one run (one row per attempt) | `run_id`, cascade delete |
| `agent_events` | Activity log entries, with tokens and durations | `run_id`, cascade delete |
| `approval_decisions` | Human approval gate outcomes | `run_id`, cascade delete |
| `artifacts` | Documents and code changes produced during a run | `run_id`, cascade delete |

- Enum columns have `CHECK` constraints generated from the domain enums.
- Timestamps are stored as ISO 8601 text in UTC, so text comparison matches time order
  (used by date filters).
- The schema version is stored in `PRAGMA user_version`; an unknown version is refused.
- Indexes cover run start time and status, and child records by run.
- Repository writes are atomic (`with conn:`). `replace_simulated_data` deletes and
  re-inserts all simulated records in one transaction.
- Every value is passed as a query parameter. `IN (...)` lists are built from one placeholder
  per value.

The web application only reads. Writes happen at startup (seeding) and, in the future, from
the orchestrator.

## Domain models and service layer

`RunDetail` groups a run with its feature request, stage executions, events, approvals and
artifacts, and validates that they all belong to the same run and execution mode. Stage
executions record `attempt`, so rework (for example code changed after a review requested
changes) appears as additional executions of the same stage.

Service modules and what they calculate:

| Module | Provides |
|---|---|
| `metrics.py` | Overview metrics: total runs, success rate (succeeded ÷ finished), average cycle time of succeeded runs, rework rate (runs that repeated a stage ÷ runs that reached review), approvals, average estimated cost per finished run, status breakdown, 14-day activity |
| `runs.py` | Run list with status and date filters and pagination; run detail view with per-stage progress |
| `executions.py` | Stage executions (newest first) with feature titles and token usage; shared by Agent Activity and Workflow |
| `agents.py` | Per-agent summaries: executions, outcomes, success rate, average duration, tokens, rework, last activity |
| `workflow.py` | Per-stage aggregation: status counts, runs reached, success rate, average duration, rework |
| `artifacts.py` | Artifact list with type and run filters; artifact view with originating run, feature, producing agent and diff line classification |
| `listing.py` | Shared list building blocks: query-string filters, pagination and page clamping |

Calculations are pure functions tested with small hand-built inputs and with known values
from the default demo data.

## LLM boundary contract (Stage 2)

The `agentic_sdlc.llm` package
([ADR-0008](adr/0008-llm-client-without-agent-framework.md)) defines the provider-neutral
contract that every LLM client follows: `FakeLLMClient` for tests and `AnthropicClient` for
the Anthropic Messages API. The adapter translates its provider's data into this contract;
agents never see provider types.

**Token usage.** `TokenUsage` holds four separate counts that never overlap:

| Field | Counts |
|---|---|
| `input_tokens` | Input tokens processed without the prompt cache |
| `cache_read_input_tokens` | Input tokens read from the prompt cache |
| `cache_creation_input_tokens` | Input tokens written to the prompt cache |
| `output_tokens` | All generated tokens, including reasoning ("thinking") tokens |

- No count includes another. The full input size is `input_tokens +
  cache_read_input_tokens + cache_creation_input_tokens`, and `total_tokens` is the sum of
  all four fields.
- These are token counts, not costs. Uncached input, cache reads and cache writes are priced
  differently, so cost estimation (Stage 8) must price each count separately, never
  `total_tokens` as one number.
- Every adapter must map its provider's usage fields to this convention. Current Anthropic
  documentation states that the Messages API's `input_tokens` already excludes cache reads
  and writes, which it reports in their own fields. `AnthropicClient` therefore copies the
  four fields directly, with a missing cache count becoming 0, and a test confirms this. A
  provider whose input count includes cached tokens would have to subtract them.

**Stop reasons.**
- `StopReason` has four values:
  - `end_turn` and `stop_sequence` produce an `LLMResponse`.
  - `max_tokens` is raised as `LLMOutputTruncatedError`.
  - `refusal` is raised as `LLMRefusalError`.
- Providers report other outcomes as well. The installed Anthropic SDK (2.22) also lists
  `tool_use`, `pause_turn` and `model_context_window_exceeded`. Tool execution (Stage 3) is
  expected to add stop reasons to this contract.
- Until then, the adapter maps every provider outcome explicitly, either to one of the four
  values or to a typed error. It never passes a provider's raw value through. An outcome the
  adapter does not recognize is raised as an `LLMResponseError`, not returned as a response.
- Adding a stop reason is a deliberate change to `StopReason` and its tests.

**Errors and sensitive data.** Every failure of `LLMClient.complete` reaches agents and the
CLI as an `LLMError` subclass, never as a provider exception.

- Error messages are fixed, generic text written by the platform. They never contain a
  provider's exception message or response body, a prompt, model output, an API key or
  other credential, or request headers.
- The adapter maps provider exceptions by class and status code, never by message text. It
  keeps the original exception as `__cause__`, only for local debugging.
- User-facing output and logs show only the `LLMError` message and its safe fields: the error
  class, status code, request ID and token usage. They never show the chained provider
  exception, its message or a traceback that includes it.
- Prompts and generated output are not logged (ADR-0008).

**Settings.** `AnthropicSettings` (`settings.py`) holds the Anthropic adapter's configuration.
It's provider-specific, so it's kept apart from the provider-neutral models; like them, it
imports no SDK. Loading it needs no network and never checks whether a credential works.

| Environment variable | Setting | Default | Allowed |
|---|---|---|---|
| `AGENTIC_SDLC_LLM_MODEL` | model ID | `claude-haiku-5-5` | 1 to 100 characters, no whitespace |
| `AGENTIC_SDLC_ANTHROPIC_BASE_URL` | API base URL | `https://api.anthropic.com` | `https`, or `http` for localhost only; no user name, password, query or fragment |
| `AGENTIC_SDLC_LLM_TIMEOUT_SECONDS` | timeout per attempt | 60 | greater than 0, finite |
| `AGENTIC_SDLC_LLM_MAX_RETRIES` | SDK retries | 2 | 0 to 5 |
| `AGENTIC_SDLC_LLM_MAX_TOKENS` | output tokens per request | 8,000 | 1 to 16,000 |
| `AGENTIC_SDLC_LLM_EFFORT` | reasoning effort | `medium` | `low`, `medium`, `high`, `xhigh`, `max` |
| `ANTHROPIC_API_KEY` | API key (`SecretStr`) | not set | no whitespace or control characters |

- An empty variable counts as unset.
- **Credentials:** the API key, if set, is used. Otherwise SDK-managed Console
  authentication (`ant auth login`) may be used; settings record that choice and don't
  verify it.
- **Rejected variables:** if any of these is set, loading fails with an error that names the
  variable but not its value.
  - `ANTHROPIC_AUTH_TOKEN` and the workload identity federation variables
    (`ANTHROPIC_IDENTITY_TOKEN`, `ANTHROPIC_IDENTITY_TOKEN_FILE`,
    `ANTHROPIC_FEDERATION_RULE_ID` and `ANTHROPIC_SERVICE_ACCOUNT_ID`): credential sources
    the project doesn't accept.
  - `ANTHROPIC_CUSTOM_HEADERS`: the SDK silently adds every header listed in it to each
    request. A header such as `Authorization` or `x-api-key` would send a credential outside
    the two accepted sources, and any header would change requests without appearing in our
    settings. Its contents may themselves be secret, so they're never shown.
- **Ignored variables:**
  - `ANTHROPIC_BASE_URL` is always ignored.
  - Console profile variables (`ANTHROPIC_PROFILE`, `ANTHROPIC_CONFIG_DIR`,
    `ANTHROPIC_ORGANIZATION_ID`, `ANTHROPIC_WORKSPACE_ID`, `ANTHROPIC_SCOPE`) are allowed, but
    are ignored when a key is set.
  - Both groups are reported so that `check` can show them.
- **Redaction:** the key is hidden in `repr`, `str` and serialized output. Errors from
  `from_env` name variables and problems, never values.

**Anthropic adapter.** `AnthropicClient` (`anthropic_client.py`) implements `LLMClient` for
the Anthropic Messages API. It's the only application module that imports the Anthropic SDK;
a boundary test enforces this across all of `src/`. Importing `agentic_sdlc.llm` doesn't load
the SDK.

- **Construction:** checks the environment again for the rejected variables, because the SDK
  reads them itself; they are rejected even when an API key is set. It passes the base URL,
  timeout and retry count from `AnthropicSettings` explicitly, and the API key only when one
  is set. It fails with `LLMConfigurationError` if no credentials are available. It sends no
  request and doesn't check that a credential works.
- **Request:** model, `max_tokens`, system prompt and messages come from the `LLMRequest`,
  which takes precedence over settings. Effort is sent as `output_config.effort` only for
  models on a verified list, currently `claude-haiku-5-5`. No thinking setting (the model's
  default applies), no sampling parameters, no tools and no streaming are sent.
- **Retries and timeouts:** handled by the SDK with the configured values; the adapter adds no
  retry loop. The SDK retries connection errors and status codes 408, 409, 429 and 500 and
  above. Each retried attempt may be billed.

| Provider stop reason | Result |
|---|---|
| `end_turn`, `stop_sequence` | `LLMResponse` with the text blocks joined; thinking blocks are skipped |
| `max_tokens`, `model_context_window_exceeded` | `LLMOutputTruncatedError`, with usage and request ID |
| `refusal` | `LLMRefusalError`, with usage and request ID |
| `tool_use`, `pause_turn`, missing or unknown | `LLMResponseError` |
| usable stop reason with no or blank text | `LLMResponseError` |

| SDK exception | `LLMError` subclass |
|---|---|
| Timeout, or status 408 | `LLMTimeoutError` |
| Connection failure | `LLMConnectionError` |
| Status 401 or 403; a Console sign-in that fails during a request | `LLMAuthenticationError` |
| Status 404 | `LLMModelNotFoundError` |
| Status 429 | `LLMRateLimitError` |
| Status 500 and above, including 529 (overloaded) | `LLMServiceError` |
| Status 402 (billing) and other 4xx statuses | `LLMRequestError` |
| Unreadable response | `LLMResponseError` |
| Any other SDK error | `LLMError` |

- **Test safety:** `tests/conftest.py` removes every `ANTHROPIC_*` variable and blocks
  connections and name lookups for non-local addresses in every test not marked
  `integration`. Adapter tests use `httpx2.MockTransport`, so no request leaves the process.

## Dashboard pages and data sources

| Page | Path | Service functions |
|---|---|---|
| Overview | `/` | `metrics.load_overview`, `runs.load_recent_runs` |
| Runs | `/runs` | `runs.load_runs_page` |
| Run details | `/runs/{run_id}` | `runs.load_run_view` |
| Agent activity | `/agents` | `agents.load_agent_summaries`, `executions.load_executions_page` |
| Workflow | `/workflow` | `workflow.load_workflow`, `executions.load_executions_page` |
| Artifacts | `/artifacts` | `artifacts.load_artifacts_page` |
| Artifact viewer | `/artifacts/{artifact_id}` | `artifacts.load_artifact_view` |
| About | `/about` | None (static content) |
| Health check | `/healthz` | None (returns status and version as JSON) |

htmx is used for filter forms, pagination and workflow stage selection. Every page also
works as plain HTML without JavaScript.

## Security model

Summarized from [ADR-0004](adr/0004-read-only-dashboard-security.md):

- **Read-only:** `GET`-only routes and a read-only database connection per request.
- **No secrets:** the demo needs no API key; settings contain only a database path, a
  seeding flag and an optional demo date.
- **Content-Security-Policy:** `default-src 'none'`; scripts, styles, fonts and connections
  only from the application itself; no inline scripts or styles; framing denied. Other
  headers: `X-Frame-Options`, `X-Content-Type-Options`, `Referrer-Policy`,
  `Permissions-Policy`, `Cross-Origin-Opener-Policy`, `Cross-Origin-Resource-Policy`.
- **Untrusted content:** Jinja2 auto-escaping everywhere; artifact content is plain text,
  never rendered as Markdown or HTML.
- **Input validation:** Pydantic and FastAPI validate every parameter; IDs must match
  `^[A-Za-z0-9_-]+$` and be at most 64 characters.
- **Error handling:** generic error pages; no stack traces, file paths or settings are shown.
- **LLM errors (Stage 2):** typed errors with generic messages. No credentials, prompts, model
  output or provider exception text appear in user-facing errors or logs; see the
  [LLM boundary contract](#llm-boundary-contract-stage-2).
- **HTTPS:** `Strict-Transport-Security` (one year) is added to responses served over HTTPS;
  it is never sent over plain HTTP, as the HSTS standard requires.
- **Supply chain:** dependencies pinned in `uv.lock`; htmx vendored with its license and
  checksum; the Tailwind CLI download is verified against a published checksum.

Planned agent-side controls (workspace-restricted tools, least privilege per agent, secret
redaction, prompt-injection tests, cost budgets) are described in the
[roadmap](roadmap.md), Stages 3 to 8.

## Deployment

The public demo runs on a Render Free web service at
<https://agentic-sdlc-platform-abjd.onrender.com/>, first deployed on 2026-12-17
([ADR-0007](adr/0007-render-free-web-service-deployment.md), [`render.yaml`](../render.yaml)).
It serves the same read-only dashboard and synthetic data as a local run; no agents run
there.

```mermaid
flowchart LR
    visitor["Visitor"] -->|"HTTPS"| proxy["Render proxy<br/>TLS termination,<br/>HTTP to HTTPS redirect (301)"]
    proxy -->|"HTTP on $PORT,<br/>forwarded scheme (https)"| app["agentic-sdlc-web<br/>one uvicorn worker,<br/>security headers middleware"]
    app --> sqlite[("SQLite on the instance's<br/>ephemeral filesystem,<br/>re-seeded at every start")]
    github["GitHub main<br/>GitHub Actions CI"] -->|"after CI passes"| build["Render build<br/>uv sync --locked --no-dev"]
    build -->|"Render deploys"| app
```

- Render's proxy terminates TLS and forwards requests over HTTP to one uvicorn worker bound
  to `0.0.0.0:$PORT`. uvicorn trusts the proxy's forwarded headers (Render sets
  `FORWARDED_ALLOW_IPS=*`), so a request that arrived over HTTPS is seen with the scheme
  `https`, and the security middleware adds HSTS.
- **Verified on the live service after the first deployment:** HTTPS responses carry
  `Strict-Transport-Security: max-age=31536000` together with the other security headers,
  and plain HTTP requests receive a `301` redirect to the HTTPS URL from Render's proxy. This
  confirms that Render supplies the forwarded scheme, which its documentation does not state.
- New commits on `main` are deployed only after their CI checks pass
  (`autoDeployTrigger: checksPass`).
- The filesystem is ephemeral. Each start runs the same startup as local development: create
  the `data/` folder and the schema, then seed the synthetic data. Restarts and deploys
  therefore always serve a complete, freshly dated demo.
- Render checks `GET /healthz` before routing traffic to a new deploy.

## Simulated and live runs

Simulated and live runs share the same domain models, tables, queries and pages
([ADR-0003](adr/0003-pydantic-domain-models.md)). The only difference is the
`execution_mode` field stored on every record.

- **Today:** all records are `simulated`, generated by `agentic_sdlc.demo` with a fixed seed
  ([ADR-0005](adr/0005-deterministic-synthetic-data.md)). The interface shows a site-wide
  banner and "Simulated" badges.
- **Planned:** the orchestrator and agents will write `live` records through the same
  repository. The seeder only replaces simulated records, so the two can coexist, and the
  dashboard will show both without changes to its queries.

## Current limitations

- No live agent execution: every run, event, token count and artifact is synthetic, and
  costs use illustrative prices.
- No authentication, and therefore no approval actions in the dashboard yet.
- Metrics aggregate rows in Python. This is suitable for demo scale; large live datasets will
  need SQL aggregates and additional indexes.
- The agent that produced an artifact is inferred from the stage execution, because
  artifacts do not store it.
- The public demo runs on Render's Free plan: it spins down after 15 minutes without
  traffic, the first request after that can take about a minute, and every restart
  regenerates the demo data.

## Future evolution

Following the [roadmap](roadmap.md):

1. A first live agent behind a provider-neutral LLM client with a fake client for tests.
2. Workspace-restricted tools, structured outputs and a persistent orchestrator writing
   `live` records.
3. Specialized agents, automated review and testing, human approval gates, observability
   and cost budgets.
4. Approval actions in the dashboard, with authentication.
