# Roadmap — Agentic SDLC Platform

A multi-agent platform that takes a feature request through requirements, design, implementation, review and testing, with human approval at key points, full observability and cost control.

All examples use a fictional sample project, **Acme Bookstore**, and a running feature request: *"Add a wishlist feature."*

## Status

| Stage | Name | Status | Notes |
|---|---|---|---|
| 1 | Project foundation | ✅ Done | Tooling, package layout, architecture doc and ADRs; CLI `check` command, `.env.example` and API-key settings delivered in Stage 2 (Steps 3 and 6) |
| 1B | Demo dashboard (accelerated sequence) | ✅ Done | Milestones A–H done; public demo live on Render since 2026-12-17 |
| 2 | First working agent | ✅ Done | Merged with passing CI in [pull request 14](https://github.com/om-reddy/agentic-sdlc-platform/pull/14). Design recorded in ADR-0008 (Accepted); Anthropic SDK dependency, provider-neutral LLM core, LLM settings, Anthropic adapter, reusable base agent, requirements agent and CLI `ask`/`check` commands added and tested offline; one manual live `ask` succeeded; opt-in live integration test implemented and passed once; CI (item 6) delivered early in Stage 1B, Milestone G |
| 3 | Tools and structured outputs | ✅ Done | Completed on 2026-12-24: validated live, passed CI on Linux and merged. Design recorded in ADR-0009 (Accepted); Steps 1 to 6 done: structured requirements, tool-use contract, workspace, read-only tools, bounded loop, and `RequirementsAgent` and `ask` using all of them; tested offline |
| 4 | Workflow orchestration and state | 🟨 In progress | Design recorded in [ADR-0011](adr/0011-workflow-orchestration-and-run-state.md) (Accepted). Step 4.2 done: `BoundedAgent` is the only agent base class. Step 4.3 done: run, attempt and artifact models with explicit state changes, and database schema version 2 with separate demo and live files. Step 4.4 done: `RunStore`, the only code that changes live runs, also safe after a crash ([ADR-0012](adr/0012-run-store-connections-and-commit-reconciliation.md)). Step 4.5 done: the workflow engine runs and resumes a workflow step by step, with one process per run ([ADR-0013](adr/0013-workflow-engine-ownership-and-recovery.md)). Step 4.6 done: `RequirementsAgent` runs as its first real step, with a token ledger that covers every paid request. It is tested offline, and no command uses it yet |
| 5 | Specialized SDLC agents | ⬜ Not started | |
| 6 | Code review and QA automation | ⬜ Not started | |
| 7 | Human approval gates and security | ⬜ Not started | |
| 8 | Observability, token usage and cost tracking | ⬜ Not started | Data model records tokens and estimated cost; real tracking not started |
| 9 | Dashboard | 🟨 In progress | Read-only views built in Stage 1B with simulated data; pending approvals and approve/reject actions not started |
| 10 | Deployment and portfolio presentation | 🟨 In progress | Hosting (item 1) delivered early in Stage 1B, Milestone H, now on a paid plan with a custom domain; replay demo mode, release process and case study not started |

Legend: ⬜ Not started · 🟨 In progress · ✅ Done

Every stage also meets the project-wide definition of done in `CLAUDE.md` (tests passing, Ruff and mypy clean, docs updated, reviewed and approved).

## Implementation sequence

The stages below describe **what** the platform will contain. The **order** of work was
changed deliberately after Stage 1 began: a demo dashboard (Stage 1B) is built first, on
deterministic synthetic data, before the live-agent stages. The reasons and rules are
recorded in [ADR-0006](adr/0006-dashboard-first-sequence.md). In short:

- Stage 1B uses the same domain models and database schema that live runs will use.
- It does not replace any stage. Stages 2 to 8 (the live agents) remain to be built, and
  Stage 9 is completed once approvals can be acted on.
- CI belongs to Stage 2 and deployment to Stage 10; Stage 1B milestones G and H delivered
  them early for the demo. The rest of Stages 2 and 10 is unchanged.

Order of work: Stage 1 (foundation, completed during Stage 2) → **Stage 1B (demo dashboard)** → Stages 2–8
(live agents) → Stage 9 (completed) → Stage 10.

## Key decisions

| Decision | Choice | Recorded in |
|---|---|---|
| Application stack | Python 3.12, uv, Pydantic, FastAPI, Jinja2, htmx, Tailwind CSS, pytest, Ruff, mypy | [ADR-0001](adr/0001-python-application-stack.md) |
| Workflow state storage | SQLite (Python standard library) behind a repository layer | [ADR-0002](adr/0002-sqlite-with-repository-layer.md) |
| Domain model | Pydantic models shared by simulated and live runs | [ADR-0003](adr/0003-pydantic-domain-models.md) |
| Public dashboard | Read-only, strict security headers, untrusted content escaped | [ADR-0004](adr/0004-read-only-dashboard-security.md) |
| Demo data | Deterministic synthetic data for a fictional company | [ADR-0005](adr/0005-deterministic-synthetic-data.md) |
| Implementation order | Dashboard first (Stage 1B), then live agents | [ADR-0006](adr/0006-dashboard-first-sequence.md) |
| Agent framework | None initially; agents, tools and orchestration are built directly on the Anthropic SDK | [ADR-0008](adr/0008-llm-client-without-agent-framework.md) |
| Agent tools and sandbox | Our own bounded tool-use loop; read-only tools on a disposable project copy; validated output saved by the application | [ADR-0009](adr/0009-tool-use-loop-and-workspace-sandbox.md) |
| Workflow orchestration | A sequential orchestrator with run state in SQLite, resumed by a person; live runs visible read-only on localhost | [ADR-0011](adr/0011-workflow-orchestration-and-run-state.md) |
| Continuous integration | GitHub Actions: quality checks and dependency audit, delivered early in Stage 1B, Milestone G | [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) |
| Public demo hosting | Paid Render web service, native Python runtime, deployed from `main` after CI passes, with a custom domain | [ADR-0007](adr/0007-render-free-web-service-deployment.md), [ADR-0010](adr/0010-paid-instance-and-custom-domain.md) |
| Sample project | Fictional Acme Bookstore, with the wishlist feature as the running example | This roadmap |

## Requirements traceability across stages

Traceability from requirement to release is a core architectural principle, built up stage by
stage. The design is in
[architecture.md](architecture.md#requirements-traceability). Only the first row is implemented.

| Stage | What it adds to traceability | Status |
|---|---|---|
| 3 | Labelled stories and assumptions with validated references; then a requirements agent that returns them | ✅ Done |
| 4 | Requirements stored as a run artifact, with an identity and version that later artifacts can refer to | ⬜ Not started |
| 5 | Design decisions, tasks and code changes that record the stories they address | ⬜ Not started |
| 6 | Tests linked to acceptance criteria, review findings linked to stories, and coverage gaps reported | ⬜ Not started |
| 7 | Approvals tied to an exact requirements version; a changed requirement shows which approvals to revisit | ⬜ Not started |
| 9 | A Requirements Traceability Matrix in the dashboard | ⬜ Not started |

---

## Stage 1 — Project foundation

**Objective:** A professional, working Python project skeleton with quality tooling in place before any AI code.

**What we will build:**
1. `uv` project with `pyproject.toml`, a `src/agentic_sdlc/` package layout and a lockfile.
2. Ruff, mypy (basic level) and pytest configuration.
3. Settings loaded from environment variables into a Pydantic model; `.env.example` with placeholders.
4. A minimal command-line interface (standard library `argparse`) with a `check` command.
5. `docs/architecture.md`; ADRs for the technology stack and for building without an agent framework.

**Key concepts:** virtual environments, `pyproject.toml`, `src` layout, packages and modules, lockfiles, environment variables and secrets, linting vs. type checking, pytest basics.

**Demonstration:** `uv run agentic-sdlc check` reports that the configuration is valid and the API key is present, without printing it. `uv run pytest`, `ruff` and `mypy` all pass.

**Definition of done:** a fresh clone can be set up with documented commands in under 5 minutes; all checks pass; no secrets are in the repository.

**Progress:** items 1 and 2 are done. Item 5 is mostly done: `docs/architecture.md` and
ADR-0001 exist; the agent framework decision is recorded in ADR-0008. Item 3 is partly
done (web settings are read from environment variables into a Pydantic model). The `check`
command, `.env.example` and API-key settings were deferred until live agent integration,
because the demo needs no secrets. They were delivered in Stage 2: API-key settings in
Step 3, and the `check` command and `.env.example` in Step 6.

**Completed:** every item was checked against the definition of done on 2026-12-24. A fresh clone with an
empty package cache was installed and served the dashboard in 7 seconds on the development machine, and all
checks passed in it. The repository's history contains no secrets, only fake test values.

---

## Stage 1B — Demo dashboard (accelerated sequence)

**Objective:** A public, read-only engineering dashboard on deterministic synthetic data,
built on the real domain model and storage, so the platform can be evaluated before live
agents exist. See [ADR-0006](adr/0006-dashboard-first-sequence.md).

| Milestone | Scope | Status |
|---|---|---|
| A | Tooling: Ruff, mypy, pytest | ✅ Done |
| B | Domain models, SQLite schema and repository, deterministic seed | ✅ Done |
| C | FastAPI application, base layout, security headers, read-only access | ✅ Done |
| D | Overview metrics, runs list, run details | ✅ Done |
| E | Agent activity, workflow visualization, artifact viewer | ✅ Done |
| F | README, architecture document, ADRs, roadmap update, About page | ✅ Done |
| G | Continuous integration (delivers part of Stage 2 early) | ✅ Done |
| H | Public deployment (delivers part of Stage 10 early) | ✅ Done |

**Demonstration:** run the dashboard locally with one command, or open the public demo at
<https://agentic-sdlc.arekuti.com/>, and explore runs, agents, the workflow
and artifacts. Every page labels its data as simulated.

**Result:** deployed to Render on 2026-12-17 from `render.yaml`
([ADR-0007](adr/0007-render-free-web-service-deployment.md)). Verified after deployment: the
health check returns `{"status":"ok","version":"0.1.0"}`, plain HTTP is redirected to HTTPS (`301`), and
HTTPS responses carry `Strict-Transport-Security: max-age=31536000`. The demo still shows
synthetic data only; no live agents run behind it.

**Definition of done:** all pages work on synthetic data with no API key; tests, Ruff and
mypy pass; no page implies that live agents are running.

---

## Stage 2 — First working agent

**Objective:** Call Claude through our own clean interface, with a fake client so tests never need the network.

**What we will build:**
1. An `LLMClient` interface, with an Anthropic implementation and a `FakeLLMClient` for tests.
2. A simple `Agent` class: a system prompt, a role and one call. *Done in Step 5: `SDLCBaseAgent`. Replaced by `BoundedAgent` in Stage 3 and removed in Stage 4 (ADR-0011).*
3. A requirements agent that turns a one-line idea into user stories (plain text for now). *Done in Step 5: `RequirementsAgent`.*
4. Error handling: timeouts, retries and clear error messages. *Done in Steps 2, 4 and 6: typed errors, SDK retries and timeouts, fixed messages and distinct CLI exit codes.*
5. Capture token usage from every response. *Done in Steps 4 and 6: the CLI prints token usage and writes it to the run log.*
6. GitHub Actions CI: lint, type check and unit tests on every push and pull request. *Delivered early in Stage 1B, Milestone G: `.github/workflows/ci.yml`.*

**Key concepts:** the Messages API, system prompts, message roles, tokens and context windows, model selection, interfaces and dependency injection, test doubles, pytest markers for opt-in integration tests, CI basics.

**Demonstration:** `uv run agentic-sdlc ask "Acme Bookstore needs a wishlist feature"` prints user stories and the tokens used. Unit tests pass offline, and the CI badge is green.

**Definition of done:** unit tests run with no API key; one opt-in integration test calls the real API; CI passes on a pull request.

**Progress:** the design is recorded in
[ADR-0008](adr/0008-llm-client-without-agent-framework.md) (Accepted). Step 1 added the official
Anthropic Python SDK (`anthropic>=2.22,<3`) as a runtime dependency and `httpx2` as a
development dependency, with an offline smoke test that sends one Messages API request to a
mock HTTP transport. Step 2 added the provider-neutral `agentic_sdlc.llm` package: request
and response models, typed errors, the `LLMClient` protocol and `FakeLLMClient` (item 1,
except the Anthropic implementation). Step 3 added the Anthropic adapter's validated settings:
model, base URL, timeout, retries, `max_tokens` and effort, plus API key handling and checks of
credential variables. Step 4 added `AnthropicClient`, the Anthropic implementation of
`LLMClient` (completing item 1). It's the only application module that imports the SDK, and
it's tested offline against a mock HTTP transport, with test fixtures that remove
`ANTHROPIC_*` variables and block non-local network connections.

Step 5 added the `agentic_sdlc.agents` package (items 2 and 3):
- `SDLCBaseAgent`, a base class whose `run()` makes exactly one logical LLM request;
- the `ModelOptions` and `AgentResult` models, and `AgentInputError` (`AgentResult` was removed in Stage 4 with `SDLCBaseAgent`);
- `RequirementsAgent`, which:
  - validates the idea before any request (3 to 500 characters, one line, no control,
    invisible or text-direction control characters, no `<idea>` tags);
  - sends it inside `<idea>` tags, with the prompt `requirements-v1` pinned by SHA-256 in
    the tests;
  - returns the model's plain text unparsed.

Its ordinary tests run offline with `FakeLLMClient`.

Step 6 added the `agentic-sdlc` command (`agentic_sdlc.cli`), the composition root:
- `ask` runs the requirements agent once and prints the requirements, with terminal controls
  removed, and the token usage;
- `check` reports the configuration and whether credentials are available, offline;
- every `ask` writes one structured JSON log record to stderr (role, model, stop reason,
  token usage, duration, request ID and outcome), with no idea, prompt, output or
  credential;
- distinct exit codes, and rejection of SDK variables that would log prompts;
- `AgentResult` gained `stop_reason`, and `.env.example` was added with a placeholder only.

The CLI is tested offline through an injected `FakeLLMClient`. See
[CLI](architecture.md#cli-stage-2).

Step 7 covers live use of the real API:
- **Manual check, done:** one live `ask`, run by hand with Console sign-in, succeeded.
- **Opt-in switch, done:** tests marked `integration` are skipped unless
  `AGENTIC_SDLC_RUN_INTEGRATION` is exactly `1`.
- **Live integration test, done:** at most one LLM completion request, with SDK retries
  disabled, through `RequirementsAgent` and `AnthropicClient`, checking the result's
  structure. It has passed once, run by hand with Console sign-in.

The ordinary test suite and CI stay offline. Steps 5 to 7 were merged with
passing CI in [pull request 14](https://github.com/om-reddy/agentic-sdlc-platform/pull/14), which
completed the stage.

---

## Stage 3 — Tools and structured outputs

**Objective:** Let the agent act through safe, limited tools, and return validated, machine-readable results.

**What we will build:**
1. The fictional sample project `examples/acme-bookstore/`, copied into a disposable workspace for each run.
2. A tool-use loop: the model requests a tool, we run it, we return the result, and we repeat until done or the iteration limit is reached.
3. Workspace-restricted file tools (`list_files`, `read_file`, `write_file`). Every file tool is restricted to the designated workspace directory: each requested path is resolved to its real location and rejected if it falls outside the workspace. This blocks both:
   - path traversal (for example `../../.env` or an absolute path such as `/etc/hosts`)
   - symlink escapes (a link inside the workspace that points to a location outside it). Every symlink is rejected, even one that stays inside.

   `write_file` is built and tested, but granted to no agent in this stage.
4. Structured output: the requirements agent returns user stories as a validated Pydantic model, with at most one content correction on invalid output.
5. Hard limits: maximum model requests, tool calls, tool-result size, estimated tokens and time per run, and maximum output tokens per call.

**Key concepts:** tool use (function calling), the agent loop, JSON Schema generated from Pydantic, output validation and one-time content correction, path traversal attacks, allowlists, why agents need termination limits.

**Demonstration:** the requirements agent reads the Acme Bookstore code, and the application saves its validated result as `requirements.json`, outside the project copy that the tools can see. An attempt to read `../../.env` is blocked and logged, and so is an attempt to read through a symlink that points outside the workspace.

**Definition of done:** every file tool has automated tests covering allowed paths inside the workspace, path traversal attempts and symlink escapes, and all blocked cases are rejected and logged; invalid model output is handled without crashing. The design deliverable, an ADR for the sandbox, is already complete: [ADR-0009](adr/0009-tool-use-loop-and-workspace-sandbox.md) (Accepted).

**Progress:**
- **Design, done:** [ADR-0009](adr/0009-tool-use-loop-and-workspace-sandbox.md) (Accepted) covers the tool-use loop, its limits, structured output and the workspace sandbox.
- **Step 1, done:** the `Requirements` domain model that item 4 will return, with labelled stories and assumptions, strict validation, named error types and offline tests.
- **Step 2, done:** the provider-neutral output schema for item 4. `LLMRequest` can carry a schema generated from a Pydantic model, and the Anthropic adapter converts and sends it.
- **Step 3, done:** item 1, and the foundation for item 3: the sample project, and the `workspace` package with a private copy for each run, a read-only file view, atomic saving and 30-day retention. See [Workspace](architecture.md#workspace-stage-3).
- **Step 4A, done:** the provider-neutral contract for tool use, needed for item 2: tool definitions, calls and results, assistant turns that are sent back unchanged, and input token counting. See [LLM boundary contract](architecture.md#llm-boundary-contract-stage-2).
- **Step 4B, done:** item 3: an immutable tool set that authorizes, checks and runs calls, and the tools `list_files`, `read_file` and `write_file`. `write_file` isn't granted to any agent, and write access still needs its own ADR. See [Tools](architecture.md#tools-stage-3).
- **Step 5, done:** items 2 and 5, and the content correction of item 4: `BoundedAgent` runs tools within fixed limits and returns validated output. See [Bounded agent runs](architecture.md#bounded-agent-runs-stage-3).
- **Step 6, done:** the rest of item 4, and all items connected: `RequirementsAgent` inspects the project with `list_files` and `read_file` only, uses the prompt `requirements-v2`, and returns validated requirements, which `ask` saves and prints. Limits come from environment variables, and a JSON log records each request and tool call. End-to-end tests run the whole command offline, including blocked paths, planted instructions, failures and interruptions. See [RequirementsAgent](architecture.md#requirementsagent), [Context retrieval and grounding](architecture.md#context-retrieval-and-grounding-stage-3) and [CLI](architecture.md#cli-stage-2).
- **Live validation, done (2026-12-24):** the updated opt-in test, which runs the real command once and checks tool use, conversation replay, structure, saving and grounding, passed on its first run. One ordinary `ask` with the wishlist idea also succeeded. Its review found good grounding and open questions, but also five gaps, which are the first scenarios for the evaluation set in Stage 6. See [Live validation](architecture.md#live-validation).
- **CI and merge, done (2026-12-24):** CI on Linux passed for all steps: 1,994 tests passed and 1 was skipped (the opt-in live test), Ruff and mypy passed, and the audit found no known vulnerabilities in 36 packages. Merged to `main` in [pull request 16](https://github.com/om-reddy/agentic-sdlc-platform/pull/16) as `de54c3e`.

---

## Stage 4 — Workflow orchestration and state

**Objective:** Run the existing requirements agent inside a defined, persistent workflow that can recover from failure. No new agents are added in this stage.

**What we will build:**
1. An orchestrator that runs an explicit, ordered workflow around the requirements agent: intake (validate the feature request) → requirements (agent). Completing the requirements step stores its validated output as a run artifact in the same transaction, so saving is not a separate step.
2. A `RunState` Pydantic model: run ID, current step, step outputs, status and timestamps.
3. Persistence in SQLite (Python standard library): a private database for live runs, separate from the demo, with a token budget for the whole run.
4. CLI commands: `run`, `resume <run-id>` and `runs list`.
5. Step contracts: each step declares its input and output models, so later stages can add steps without changing existing ones.
6. Token accounting for each attempt that doesn't depend on logging, and keeps measured usage and conservative charges apart.
7. Read-only live runs in the local dashboard, using the existing pages: demo data stays the default, live mode is opt-in, works only on localhost and is refused on Render.

**Carried forward from Step 4.3.** The database can't enforce these rules, so the next steps must, each with tests:

*Step 4.4, run store (done):*
- [x] Budget decisions use only the attempts' allowances and charges. The run's token totals are a summary derived from them.
- [x] Attempt numbers have no gaps, and a completed step is repeated only as `rework`. *The run store refuses to repeat a completed step at all. Rework, with a second version of an artifact, comes with the first stage that needs it.*
- [x] Timestamps are written in UTC with a fixed number of decimals, so that text order is time order.
- [x] Every change is one explicit transaction. Every error, also at commit, rolls back, and connections are always closed.
- [x] An artifact's hash is calculated from the exact text that is stored, or checked against it, before the insert.
- [x] Charges follow ADR-0011: open reservations are added to the measured usage, and an interrupted attempt without totals is charged its allowance, or its recorded usage if that is higher.
- [x] Each connection's integrity settings and live marker are confirmed before writing. Every change names the state it expects, and a second writer is refused or waits without losing an update.

*Step 4.5, engine (done):*
- [x] A run succeeds only when every step of its workflow has completed. That the database allows the change is never taken as proof. The engine calculates `last_step` from the workflow definition and the stored attempts, never from a step's own claim. The run store can't check it.
- [x] Steps run only in the order of the workflow definition. A step starts only when every step before it has succeeded. The run store accepts any step that hasn't succeeded yet.
- [x] Each step's agent role and artifact type are fixed in the workflow definition. The type is checked before Complete. The run store accepts any type for any step.
- [x] An artifact's hash is checked every time before it is used, including every parent before a step gets it. Damage ends an unfinished run through `mark_run_damaged`, after a running attempt has been stopped.
- [x] `derived_from` names exactly the artifacts that the step was given. The run store checks only that they belong to the same run.
- [x] The run's process lock is held from before Start until the attempt has ended, and every Start gets a new random attempt ID. The run store returns an attempt only after its own confirmed commit, but it doesn't know who owns one. Only the lock and the new ID prove that. Without that proof, no attempt is stopped with a charge of zero.
- [x] After an interrupted or uncertain Start, "no such attempt" means "never saved" only if the database is still the same file. *A `RunStore` now accepts only one file for its whole life.*
- [x] Before every attempt, the attempt limit and the remaining budget are checked. After a crash, a person decides, and no model request is repeated automatically.

*Step 4.6, agent step with a `TokenLedger` (ADR-0011, section 7) (done):*
- [x] The ledger reserves tokens before every paid request. If that fails, the request isn't sent.
- [x] A reservation stays open until its usage is known. Settling adds the usage before it releases the reservation. *Both now happen in one assignment, so an interruption sees neither half.*
- [x] The step owns the ledger, so it can report after success, an error or Ctrl+C. Usage and open reservations are reported separately. An unknown part is `None`, never 0.
- [x] Ledger errors are never ignored, and the run summary is calculated from the ledger.
- [x] Preparing the step sends no paid request. A test counts the requests of a fake client. The engine charges nothing for an attempt that was only prepared.
- [x] `WorkspaceManager` creates the folder with the ID that the engine has saved, and refuses an existing one. The step's `clean_up` deletes only that folder, and accepts a missing one.
- [x] A charge of zero needs the ledger's proof that no paid request was sent, and the ownership from Step 4.5.

*Step 4.7, command line:*
- [ ] The private `data/live/` folder, with protection for the database, journal and lock files, exists before any command can create a live database or run live work.
- [ ] Nobody else can replace the live database while a command works. The private folder prevents it for other users, and the documentation tells the owner not to restore a backup during a run. A test covers a file that is replaced between an interrupted Start and its Stop.
- [ ] An existing live database is opened only with `open_existing_database`, which also works after a crash. `open_database` is only for creating one.
- [ ] Errors are shown only as fixed text for each kind of error. The causes behind a store error, tracebacks and `ValidationError.errors()` can contain an idea, a stored record or model output, so they never reach the terminal or a log. A test plants a marker text in a stored record and checks every output, also for unexpected errors.
- [ ] The run's ID is shown before the run is saved, so that it is known after an interruption.
- [ ] A valid result that isn't confirmed as saved (`OutputNotSavedError`) is printed for the user with its status, and never logged.
- [ ] The run store's warning about a failed cleanup reaches the log with its fixed text. The JSON log currently ignores messages from other modules.
- [ ] A diagnosis on request, never as part of each operation: SQLite's `integrity_check` and `foreign_key_check`, valid records, and the hash of every artifact. The schema check proves only that the tables and rules are the expected ones. The run store validates the records it uses, whatever this diagnosis says. Damage is reported and never repaired automatically.

**Key concepts:** deterministic workflows vs. autonomous agents, state machines, persistence, resumability and idempotency, typed step contracts, basic SQL.

**Demonstration:** start a wishlist run, stop it partway through, then resume it from the saved step. `runs list` shows the history and status of each run, and `agentic-sdlc-web --live` shows the same run in the local dashboard.

**Definition of done:** an interrupted run resumes without repeating steps stored as completed; state survives restarts; no paid model request is repeated automatically; the public site can't show live runs, and the dashboard can't change them; the workflow is designed so new steps can be added in Stage 5; an ADR records the orchestration approach (storage is already decided in ADR-0002).

---

## Stage 5 — Specialized SDLC agents

**Objective:** Add focused agents, each with its own prompt and the minimum permissions it needs, and extend the workflow to use them.

**What we will build:**
1. An architecture agent: produces a design note and task list from the approved requirements (read-only tools).
2. A coding agent: implements the tasks in the workspace (read and write tools). Write access first needs stronger file operations or operating-system isolation, recorded in its own ADR (see [ADR-0009](adr/0009-tool-use-loop-and-workspace-sandbox.md)).
3. Extend the Stage 4 workflow: intake → requirements → architecture → coding.
4. Prompts stored as versioned files, separate from code.
5. Tool permissions per agent, enforced by the orchestrator.
6. Context management: each agent receives only the inputs it needs.

**Key concepts:** role specialization, prompt engineering and versioning, least privilege per agent, context window budgeting, multi-agent handoffs.

**Demonstration:** idea → user stories → design → code changes in the workspace copy of Acme Bookstore, with a readable diff of what the coding agent changed.

**Definition of done:** each agent is tested with the fake client; permissions are enforced (a read-only agent cannot write); the extended workflow runs end to end and still resumes correctly.

---

## Stage 6 — Code review and QA automation

**Objective:** Automatically check the generated code, and feed problems back for correction.

**What we will build:**
1. A review agent that returns structured findings (file, line, severity, explanation).
2. A test agent that writes pytest tests for the new feature.
3. A `run_tests` tool: a fixed command with no shell, inside the workspace, with a timeout and a minimal, allowlisted environment that excludes API keys and platform settings. This is the first tool that executes generated code, which is a permission expansion, so it needs its own ADR (see [ADR-0009](adr/0009-tool-use-loop-and-workspace-sandbox.md)).
4. A coding ↔ review feedback loop with a maximum number of rounds.
5. Deterministic checks (Ruff, tests) alongside LLM review.
6. A small evaluation set of fictional tasks, with a pass-rate report. For the requirements agent, it starts with five scenarios from the [first live review](architecture.md#live-validation). An answer to the wishlist idea must:
   - state, or ask, whether a customer's saved books are private to them;
   - include a criterion for viewing the saved books again;
   - cover, or ask about, saving a book that is already out of stock;
   - label every choice that neither the idea nor the project states, such as what happens when a book is saved twice, or that only signed-in customers can save books;
   - give each limit its own testable criterion, instead of saying that existing limits "still apply".

**Key concepts:** LLM-as-judge, feedback loops and termination, safe subprocess execution, deterministic vs. LLM-based checks, evaluating agent quality.

**Demonstration:** a planted bug is caught by the review agent or the tests, the coding agent fixes it and the tests pass. The evaluation report shows how many sample tasks succeed.

**Definition of done:** the loop always ends (success or round limit); test execution cannot run arbitrary commands; evaluation results are recorded.

---

## Stage 7 — Human approval gates and security

**Objective:** Put a human in control of key decisions, and harden the platform against misuse and data leakage.

**What we will build:**
1. Configurable approval gates, for example after design and before accepting code changes.
2. CLI `approve` / `reject` with comments; a rejection sends feedback to the agent for revision.
3. An audit trail of every gate decision in the run state. Live `approval_decisions` become as immutable as artifacts; until then they aren't reliable evidence.
4. Security boundary: agents and their tools never receive unrestricted access to environment variables or platform configuration.
   - tools receive only the explicit inputs they need; they never read process environment variables or the platform settings object
   - any subprocess started on an agent's behalf (such as `run_tests`) runs with a minimal, allowlisted environment that excludes API keys and platform settings
   - file tools deny sensitive paths (for example `.env`, key files, credential files) by default
   - tool results are scanned and secret-like values redacted before they are sent to the model.
5. Secret scanning of agent outputs before they are saved.
6. Prompt-injection test cases (for example, a fictional README telling the agent to ignore its rules).
7. `docs/threat-model.md`: assets, threats and mitigations.

**Key concepts:** human-in-the-loop patterns, data minimization, secret detection and redaction, prompt injection, threat modeling, defense in depth, audit logging.

**Demonstration:** the run pauses at a gate; a rejection with feedback produces a revised design. A planted fake secret in the workspace never reaches the model (shown in logs as redacted). A planted injection attempt is contained and reported.

**Definition of done:** no gated step can run without an approval record; tests verify the security boundary — a planted fake API key in the environment and a planted fake setting never appear in tool results, model context or subprocess environments; tests prove secrets are blocked or redacted on the way in and detected on the way out; injection tests pass; the threat model is documented.

---

## Stage 8 — Observability, token usage and cost tracking

**Objective:** Make every run explainable and its cost visible, controlled and traceable to stated assumptions.

**What we will build:**
1. Structured JSON logging (standard library), with a run ID on every log line.
2. A trace of each run: agent steps, tool calls, durations and outcomes. Live `agent_events` become append-only.
3. Token and cost accounting per call, agent and run.
4. A versioned pricing table in configuration recording, for each model: price per input and output token, currency, source and effective date. Each run records the pricing version it used, and every cost report states it.
5. A per-run cost budget with a hard stop.
6. Prompt caching where it helps, with a before-and-after cost comparison.
7. CLI `report <run-id>`.

**Key concepts:** structured logging, tracing and correlation IDs, token economics, documented cost assumptions, prompt caching, cost per feature delivered.

**Demonstration:** `report` shows the run timeline with tokens and cost per agent, plus the pricing version and effective date used. A run with a deliberately low budget stops cleanly. The caching comparison shows the savings.

**Definition of done:** every LLM call is logged with tokens and cost; every cost figure can be traced to a dated pricing entry; the budget stop is tested; an ADR records the observability and cost-tracking design.

---

## Stage 9 — Dashboard

**Objective:** A simple local web interface to watch runs, inspect results and approve gates.

**What we will build:**
1. A small web app (framework chosen at the start of this stage via ADR; FastAPI with server-rendered templates is the leading option). *Decided early in Stage 1B: [ADR-0001](adr/0001-python-application-stack.md).*
2. Pages: run list, run detail (timeline, artifacts, diffs, costs) and pending approvals.
3. Approve and reject actions, using the same core logic as the CLI.
4. A Requirements Traceability Matrix: one row per user story, showing its linked design, code changes, tests, review findings and approvals, with gaps highlighted. It needs the links added in Stages 4 to 7.

**Key concepts:** HTTP basics, routes and templates, separating the UI from core logic, basic web security (form protection, local-only access).

**Demonstration:** open the dashboard in a browser, follow a wishlist run, review the diff and cost, and approve a gate.

**Definition of done:** the dashboard adds no business logic of its own; core actions are tested; it runs locally with one command.

**Progress:** the read-only parts of item 2 exist from Stage 1B (run list and run detail
with timeline, artifacts, diffs and illustrative costs), showing simulated data. Pending
approvals and the approve and reject actions (item 3) are not started; they need
authentication and their own ADR (see [ADR-0004](adr/0004-read-only-dashboard-security.md)).
The Requirements Traceability Matrix (item 4) is not started.

---

## Stage 10 — Deployment and portfolio presentation

**Objective:** Make the project easy to run, safe to show publicly and clear to evaluate.

**What we will build:**
1. Hosting for a public demo (host chosen at the start of this stage via ADR). *Chosen early in Stage 1B, Milestone H: Render, [ADR-0007](adr/0007-render-free-web-service-deployment.md); live at <https://agentic-sdlc-platform-abjd.onrender.com/> since 2026-12-17, serving the synthetic-data dashboard. Moved to a paid plan and the main address <https://agentic-sdlc.arekuti.com/> on 2026-12-24: [ADR-0010](adr/0010-paid-instance-and-custom-domain.md).*
2. A Docker image, only if the chosen host or setup needs one.
3. A public demo mode that replays recorded fictional runs: no API key, no cost and no exposed secrets.
4. A release process: version tags and `CHANGELOG.md`.
5. A polished README: problem, architecture diagram, capabilities, results, quickstart and a short demo recording.
6. `docs/case-study.md`: architecture decisions, tradeoffs, metrics (evaluation pass rate, cost per run) and lessons learned.

**Key concepts:** continuous delivery, deployment options and their tradeoffs, containers (if used), managing secrets in CI and hosting, semantic versioning, record-and-replay demos.

**Demonstration:** a public link (or recording) shows a complete wishlist run with approvals, review, tests and cost report, all in under 5 minutes.

**Definition of done:** the demo mode works without credentials; CI passes on the release; the README and case study are ready for an outside reviewer.
