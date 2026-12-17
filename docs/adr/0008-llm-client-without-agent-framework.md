# ADR-0008: Provider-neutral LLM client on the Anthropic SDK, without an agent framework

- **Status:** Accepted
- **Date:** 2026-12-17

## Context

Stage 2 of the [roadmap](../roadmap.md) delivers the first working agent: a requirements agent
that turns a one-line idea into plain-text user stories, run from the command line with
`agentic-sdlc ask "..."`. Until now the platform has made no model calls: the dashboard runs
on deterministic synthetic data ([ADR-0005](0005-deterministic-synthetic-data.md)) and needs no
secrets ([ADR-0004](0004-read-only-dashboard-security.md)).
[ADR-0001](0001-python-application-stack.md) chose the official Anthropic Python SDK "behind a
thin client interface", and the roadmap planned this ADR for Stage 2 to record how agents are
built without an agent framework.

Architectural drivers:

- **Testability:** unit tests must run offline, without an API key, cost or network, and give
  the same result on every run (CLAUDE.md section 8).
- **Replaceability:** the model provider and model must be swappable without changing agents
  (CLAUDE.md section 5, provider abstraction).
- **Learning and transparency:** the project's purpose is to build and understand agent
  orchestration, so the request, the response, retries and token usage must be visible in our
  own code rather than hidden in a framework.
- **Security:** credentials stay out of the repository, logs, output and error messages; the
  environment must not silently change where requests go or which credential is used; user
  input and model output are untrusted (CLAUDE.md section 9).
- **Cost control:** a bounded number of tokens and requests per command.
- **Clear boundaries:** agents, the LLM client and storage live in separate, independently
  tested modules, with dependencies pointing inwards as in the existing layers
  ([architecture](../architecture.md)).

## Decision

Build agents directly on the official Anthropic Python SDK, behind a small provider-neutral
interface that the project owns. Do not introduce an agent framework.

### Architecture and dependency direction

| Package or module | Responsibility |
|---|---|
| `agentic_sdlc.llm` | Provider-neutral boundary: frozen Pydantic request and response models (including token usage and stop reason), a typed error hierarchy, the `LLMClient` protocol, LLM settings, and a deterministic `FakeLLMClient`. No agent logic. |
| `agentic_sdlc.llm.anthropic_client` | `AnthropicClient`, the only application module that imports the `anthropic` package. Maps our request to a Messages API call, and the SDK's response and exceptions back to our models and errors. |
| `agentic_sdlc.agents` | A minimal base `Agent` (a role, a system prompt and one logical model request) and the first `RequirementsAgent`, with its prompt versioned in code. |
| `agentic_sdlc.cli` (`src/agentic_sdlc/cli.py`) | The `agentic-sdlc` command (standard library `argparse`) with `ask` and `check`. Its `main()` builds the settings and the concrete client and passes them to the agent. |

Dependencies between application packages (an arrow means "imports"; no other imports are
allowed between them):

```text
cli    -> agents
cli    -> llm
agents -> llm
agents -> domain
```

- `cli` imports `agents` to run the agent, and `llm` to build the settings and the concrete
  client that it passes to the agent.
- `agents` imports `llm` for the `LLMClient` protocol and the request and response models,
  and `domain` only for `AgentRole`.
- `llm` imports no other application package: not `agents`, `cli` or `domain`. It depends
  only on Pydantic and, in `anthropic_client` alone, the Anthropic SDK.
- Neither `llm` nor `agents` imports `web`, `services` or `storage`, and the web application
  imports neither.
- `LLMClient` is a `typing.Protocol`: any class with a matching `complete(request)` method
  satisfies it, checked by mypy (comparable to a .NET interface that implementations do not
  have to declare).
- Request, response and usage models are frozen Pydantic models with `extra="forbid"`, like
  the domain models ([ADR-0003](0003-pydantic-domain-models.md)); comparable to .NET records
  used as DTOs.
- `AnthropicClient` is the provider-specific implementation of the interface. It reads
  responses by content-block type, uses only text blocks, and checks `stop_reason` before
  using the text.
- Dependencies are passed in through constructors; there is no dependency-injection framework.
  `cli.main()` is the composition root (comparable to `Program.cs`), and tests pass a
  `FakeLLMClient` the same way.
- Stage 2 execution is **synchronous, with one logical model request per command**: no tools,
  no agent loop, no structured output and no persistence. These belong to Stages 3 and 4.

### Key decisions

- **SDK and dependency placement.** Add the official SDK as a main runtime dependency,
  `anthropic>=2.22,<3`, locked in `uv.lock`. It stays in the main dependency group for
  simplicity, so the Render build installs it although the dashboard does not use it
  ([ADR-0007](0007-render-free-web-service-deployment.md)). Add `httpx2`, the HTTP library the
  SDK uses, as a direct development dependency because the adapter tests import it.
- **Model.** The initial model is Claude Haiku 5.5 (`claude-haiku-5-5`), chosen as a fast,
  low-cost model for a short single-request task. The model is a setting, not a code constant.
- **Effort.** The default effort is `medium`. The adapter sends the `effort` parameter only for
  model IDs on a small, documented list of models verified to accept it, and omits it for
  every other model. The list starts with `claude-haiku-5-5`, subject to the verification
  below.
- **Verification before implementation.** Claude Haiku 5.5's thinking behaviour, its `effort`
  support and default, how thinking counts toward `max_tokens`, its maximum output, and the
  output size above which the SDK requires streaming are checked against current official
  Anthropic documentation before the adapter is written, and the results are recorded in the
  implementing pull request. Values in this ADR that depend on model or SDK behaviour are
  working assumptions until then.
- **Limits.** Validated application settings with these defaults:

  | Setting | Default | Allowed range |
  |---|---|---|
  | `max_tokens` per request | 8,000 | 1 to 16,000 |
  | Timeout per attempt | 60 seconds | greater than 0 |
  | SDK retries | 2 | 0 to 5 |
  | Idea length | - | 3 to 500 characters |

  These are project limits chosen for cost and response time, not limits of the model or the
  SDK. If verification shows that the model's output limit or the SDK's non-streaming limit
  is lower than 16,000, the maximum is lowered to match.
- **Server-side fallback.** Not used in Stage 2. It is a beta feature and unnecessary for the
  first agent; a refusal is reported as a clear error.
- **Request destination.** The API base URL is a project setting,
  `AGENTIC_SDLC_ANTHROPIC_BASE_URL`, defaulting to `https://api.anthropic.com`, and is always
  passed to the SDK explicitly. `ANTHROPIC_BASE_URL` in the environment is therefore ignored,
  and `check` reports when it is set.
- **Credential source and precedence.** The SDK can find credentials in several places: an API
  key, an auth token, a Console sign-in profile created by `ant auth login`, or workload
  identity federation variables. The project's requirement is to accept exactly two sources,
  in this order:
  1. `ANTHROPIC_API_KEY`, read into a Pydantic `SecretStr` and passed to the SDK explicitly.
  2. If no key is set, SDK-managed Console authentication (an `ant auth login` profile),
     resolved by the SDK.

  If the environment contains a credential variable the project does not use, such as
  `ANTHROPIC_AUTH_TOKEN` or the workload identity federation variables, `ask` stops with a
  configuration error that names the variable (never its value) instead of letting the SDK
  use it silently. This precedence is an implementation requirement, not a description of
  SDK behaviour: how the SDK combines an explicit key with other credentials in the
  environment is verified with tests against the actual SDK (see Testing), and the
  implementation is adjusted if the SDK behaves differently.

  For local development, prefer `ant auth login`. The alternative is `ANTHROPIC_API_KEY` in the
  git-ignored `.env` file, loaded with `uv run --env-file .env ...`; no `python-dotenv`
  dependency. Installing the `ant` CLI is a separate prerequisite that needs the project
  owner's approval.
- **Errors.** SDK exceptions are mapped by class and status code (not by message text) to our
  own error types, such as authentication, model not found, rate limit, timeout, connection,
  service, refusal and truncated output. Messages are generic and actionable; the original
  exception is kept as the cause for debugging.
- **Timeouts and retries.** Use the SDK's built-in retries and timeouts, configured through
  the settings above. The project adds no retry loop of its own. One logical request can
  therefore result in up to three HTTP requests with the default settings (the first attempt
  and two retries).
- **CLI.**
  - `agentic-sdlc ask` validates the idea before any network call, makes one logical model
    request, prints the user stories and a token-usage line, and returns distinct exit codes
    for success, LLM errors, input errors and configuration errors.
  - `agentic-sdlc check` makes no network request and prints no credential. It reports
    whether the settings are valid, whether an API key is set and whether ignored or
    unsupported variables are present. If no key is set, it explains that SDK-managed
    Console authentication may be available; it does not claim to verify it.
  - A user-facing `--fake` mode is deferred; `FakeLLMClient` is for tests.
- **Prompts.** Prompts are versioned constants in code; versioned prompt files are planned for
  Stage 5.
- **Type checking.** mypy per-module overrides for `agentic_sdlc.llm.*` and
  `agentic_sdlc.agents.*` enable `disallow_untyped_defs`, `disallow_any_generics`,
  `warn_return_any` and `no_implicit_reexport`, on top of the project's basic settings
  (CLAUDE.md section 7).
- **Delivery.** Each Stage 2 implementation step is its own branch and pull request, reviewed
  and approved before the next starts. Accepted ADRs are not edited; `docs/architecture.md`
  and `README.md` are updated in the implementation steps that change what they describe.

## Alternatives considered

- **An agent framework** (for example LangChain, the Claude Agent SDK, or Anthropic Managed
  Agents). Each offers more out of the box: chains and integrations, a ready-made coding
  agent with built-in tools, or a hosted agent loop and sandbox. All three hide the parts this
  project sets out to build and evaluate (the agent loop, tool permissions, orchestration and
  cost tracking), add dependencies or a hosted runtime, and make offline, deterministic
  testing harder. Rejected for now; a later stage can revisit this with its own ADR.
- **Using the SDK directly throughout the application.** Least code today, but every agent
  would depend on one vendor's types and exceptions, tests would have to patch the SDK, and
  changing provider or adding cross-cutting behaviour (usage capture, error mapping, logging)
  would touch every agent. Rejected.
- **Raw HTTP calls with `httpx`.** Avoids the SDK dependency, but CLAUDE.md requires the
  official SDK, and the project would have to re-implement typed errors, retries and request
  serialization. Rejected.
- **A provider-neutral interface with one SDK adapter** (chosen). Slightly more code than
  direct use, in exchange for offline tests, a single place for provider details and a
  stable contract for later stages.

## Consequences

**Security**

- The API key is never logged, printed or included in exception messages; tests use a planted
  fake key to prove it.
- Requests go only to the configured base URL, with a credential from one of the two
  accepted sources; inherited environment variables cannot change either silently.
- Prompts and generated output are not logged. One structured log record per logical request
  records the agent role, model, stop reason, token counts, duration and request ID.
- The idea is length-limited and sent only in the user message, delimited, never in the system
  prompt. Model output is untrusted: it is printed as plain text with terminal control
  sequences removed, and is never executed or written to files.
- Agents get no tools, file access or shell in Stage 2. Tool permissions and the workspace
  sandbox are Stage 3.

**Testing**

- Unit tests use `FakeLLMClient`, which returns scripted responses or errors, records every
  request and fails on an unscripted extra request.
- Adapter tests run the real SDK offline against a mock HTTP transport (`httpx2`), covering
  response mapping, every error type, the effort list (sent for listed models, omitted
  otherwise), the limits and the configured retry count.
- Credential and environment tests run the actual SDK against the mock transport, with an
  injected environment rather than the real one, and prove that:
  - `ANTHROPIC_BASE_URL` is ignored and requests reach only the configured base URL;
  - when an API key is passed explicitly, it is the only credential sent, even if
    `ANTHROPIC_AUTH_TOKEN` or another credential variable is also present (this is the
    key SDK behaviour to confirm);
  - `ANTHROPIC_AUTH_TOKEN` and the workload identity federation variables cause a
    configuration error naming the variable, without its value;
  - `check` makes no network request, reports the key as set or not set without printing it,
    and does not claim to verify Console authentication.
- **Integration tests are skipped by default.** Tests marked `integration` are skipped during
  collection unless `AGENTIC_SDLC_RUN_INTEGRATION=1` is set, so `uv run pytest` and CI never
  run them; CI does not set the variable. A test proves the default skip.
- **Normal test runs cannot reach the API.** An automatic test fixture removes `ANTHROPIC_*`
  variables from the environment of every non-integration test, and a network guard fixture
  fails any test that opens a connection to a non-local address.
- The approved live integration test is small and bounded (a low `max_tokens` and one logical
  request) and runs only when enabled explicitly, in its own implementation step.
- The existing CI workflow and dependency audit cover the new code and dependencies without
  changes.

**Operations**

- No new service, database table or deployment configuration. The dashboard and its synthetic
  data are unchanged, and Render installs one unused package.
- Stage 2 results are not stored; persistence of live runs is Stage 4.
- The longest a command can wait is bounded by the timeout and the retry count: by default
  three attempts of up to 60 seconds each, plus the SDK's short back-off between attempts.

**Cost**

- One logical model request per `ask`, a bounded input (an idea of at most 500 characters and
  a fixed system prompt) and a bounded output (`max_tokens`). SDK retries are capped, so a
  request that fails and is retried can be billed for more than one attempt.
- Token usage is reported for every request. No prices or dollar estimates are hard-coded.
- Stage 2's request and token limits reduce cost exposure but do not enforce a dollar budget,
  so CLAUDE.md's per-run cost budget with a hard stop is not yet met. Dollar-budget
  enforcement and cost accounting from dated pricing remain deferred to Stage 8.

**Tradeoffs and deferred concerns**

- Our interface covers only what Stage 2 needs (one synchronous text request); tools,
  structured output, streaming and asynchronous calls extend it in later stages.
- The interface is provider-neutral in shape, but only one provider is implemented; a second
  provider would be its own decision.
- The effort list must be maintained by hand when the model setting changes.
- Rejecting unused credential variables can surprise a developer who has them set for other
  tools; the error message says which variable to unset for this command.
- Deferred: server-side fallback, a user-facing fake mode, prompt files (Stage 5), persistence
  (Stage 4), observability and cost budgets (Stage 8), and revisiting agent frameworks.

## References

- [ADR-0001](0001-python-application-stack.md): Python stack and the Anthropic SDK choice
- [ADR-0003](0003-pydantic-domain-models.md): Pydantic models and `AgentRole`
- [ADR-0004](0004-read-only-dashboard-security.md): untrusted LLM output
- [ADR-0006](0006-dashboard-first-sequence.md): deferred `check`, `.env.example` and API-key
  settings
- [ADR-0007](0007-render-free-web-service-deployment.md): Render installs runtime dependencies
- [Roadmap](../roadmap.md): Stage 2 (this ADR), Stage 3 (tools), Stage 4 (persistence),
  Stage 5 (prompt files), Stage 8 (cost tracking)
