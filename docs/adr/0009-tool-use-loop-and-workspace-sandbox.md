# ADR-0009: Tool-use loop, structured output and workspace sandbox

- **Status:** Accepted
- **Date:** 2026-12-21
- **Extends and partly supersedes:** [ADR-0008](0008-llm-client-without-agent-framework.md),
  as listed below

## Context

Stage 2 delivered a requirements agent that makes one model request and returns plain text.
Stage 3 lets it read a project through limited tools and return validated data.

The current code can't do this:

- `LLMRequest` carries only text messages.
- The adapter discards thinking blocks and treats a `tool_use` stop as an error.
- `SDLCBaseAgent.run()` makes exactly one request and is final.

Architectural drivers:

- **Least privilege:** each agent gets only the tools it needs, with limits enforced in code.
- **Bounded runs:** requests, tool calls, context growth, tokens and time are all limited.
- **Provider neutrality:** agents and tools never see provider types.
- **Offline testing:** every path can be tested without a network or a credential.
- **Confidentiality:** model-supplied values and file contents never reach the logs.

### Terms

| Term | Meaning |
|---|---|
| **Model request** | One call to the Messages API that asks for a response. The per-run limit counts these. |
| **Token-count request** | One call to the token-counting endpoint. It generates no response and isn't counted as a model request. |
| **Tool-use cycle** | A model response containing one or more tool calls, their execution, and the results added to the conversation. The next model request sends those results. |
| **Agent run** | Everything from validating the input to a saved result or a failure. It includes one or more model requests and zero or more tool-use cycles. |

### Relationship to existing decisions

Accepted ADRs are not edited.

| ADR-0008 decision | Effect of this ADR |
|---|---|
| `LLMClient` as the provider-neutral boundary; one module imports the SDK; no agent framework | Kept |
| Allowed imports between packages | **Superseded** by section 1 |
| One model request per command, with no tools, loop or structured output | **Superseded** for `RequirementsAgent` |
| `LLMClient` with one method, `complete` | **Extended** with token counting |
| SDK retries, 2 by default | **Superseded** for bounded agent runs, which use 0 |
| Model output is never written to files | **Superseded** only for validated `requirements.json` |
| One structured log record per model request | **Extended** with tool-call and run records |
| Live test limited to one model request | **Superseded** by section 9 |
| Credentials, base URL, error mapping and no logging of prompts or output | Kept |

ADR-0003 (Pydantic models) and ADR-0004 (read-only dashboard, untrusted output) are unchanged.

### Verified provider behavior

Checked in the official Anthropic documentation on 2026-12-21. These are provider facts, not
our design choices. They are documented but not yet tested live by this project.

| # | Behavior | Source |
|---|---|---|
| V1 | `output_config.format` with `type: "json_schema"` constrains Claude's direct answer. It doesn't apply to tool calls, tool results or thinking. | [S1] |
| V2 | JSON output and strict tools can be used in one request, and `claude-haiku-5-5` is listed as supported. A response may contain a tool call or the JSON. | [S2] |
| V3 | On Claude 5.5 and earlier models, a completed response matches the supported schema. JSON should be parsed only after `end_turn`, and strict tool input used only after `tool_use`. | [S1], [S3] |
| V4 | Only part of JSON Schema is supported. Numeric limits, recursive schemas and most array limits are rejected. Text lengths are accepted but not enforced. | [S4] |
| V5 | Enum values can come back with different capitalization, without an error. | [S3] |
| V6 | After a `tool_use` stop, the client returns the assistant content unchanged, then one user message with one result per call, using the same `tools`. | [S5] |
| V7 | One response can contain several tool calls. The client chooses the execution order. | [S6] |
| V8 | When returning tool results, all thinking and redacted-thinking blocks must be sent back whole and in order. Their signatures are opaque. | [S7], [S8] |
| V9 | Adaptive thinking is on by default for `claude-haiku-5-5`. With thinking off, the model might skip a needed tool call when JSON output is enabled. | [S9], [S14] |
| V10 | Changing the thinking setting between a tool call and its result can silently turn thinking off for that request. | [S7] |
| V11 | A thinking block stays valid only if `system`, `tools` and earlier messages are unchanged. Changing `tool_choice` or `max_tokens` doesn't affect it. | [S10] |
| V12 | `max_tokens` applies to each model request and includes thinking. Earlier thinking in the conversation is billed as input. | [S7], [S16] |
| V13 | `tool_choice: none` prevents tool calls and works with adaptive thinking. | [S11], [S7] |
| V14 | The token-counting endpoint accepts messages, system prompt, tools, tool choice, thinking and output configuration. It is free, has its own rate limit, and returns an **estimate**. | [S12], [S15] |
| V15 | Adding text directly after tool results can cause empty responses. | [S17] |
| V16 | The SDK tool runner is in beta. In Python, it logs the full exception when a tool raises an unhandled exception. | [S13] |

## Decision

Build our own bounded tool-use loop on `LLMClient`. Keep tools and the workspace in separate
packages. Use API-level JSON Schema to shape the final answer, with Pydantic as the authority
on whether it is acceptable.

### 1. Packages and boundaries

| Package | Responsibility |
|---|---|
| `agentic_sdlc.workspace` (new) | Creates the run directory and project copy, confines paths, enforces file limits and saves output. Knows nothing about models or agents. |
| `agentic_sdlc.tools` (new) | Tool definitions, typed inputs and results, the `ToolSet` allowlist and the file tools. |
| `agentic_sdlc.agents` | The tool loop, run limits, output validation, correction and `RequirementsAgent`. |
| `agentic_sdlc.llm` | The provider-neutral contract, extended with tools, tool results, output schema, opaque content and token counting. |
| `agentic_sdlc.cli` | Composition root: creates the workspace, grants tools, runs the agent, saves the result, prints the summary and writes logs. |

Allowed imports between application packages:

```text
cli    -> agents, llm, tools, workspace
agents -> llm, tools, domain
tools  -> workspace
```

- `llm` and `workspace` import no other application package.
- The loop converts tool definitions into the LLM contract, so `tools` doesn't depend on
  `llm`.
- `web`, `services` and `storage` are not involved.
- The existing boundary tests are extended to enforce these rules.

### 2. LLM contract

`LLMClient` has two methods: `complete(request)` and the new `count_input_tokens(request)`.
Both take the same `LLMRequest`, so the estimate covers the request that will be sent.

| Model | Change |
|---|---|
| `LLMRequest` | Adds tools, tool choice (`auto` or `none`), output schema and an optional timeout. Messages may also be an `AssistantTurn` or `ToolResults`. Defaults keep Stage 2 requests valid. |
| `AssistantTurn` | Visible text, tool calls and `OpaqueProviderContent`. |
| `ToolCall` | Call ID, tool name and arguments as JSON text. |
| `ToolResults` | One result per call: call ID, content and an error flag. |
| `LLMResponse` | Adds the `AssistantTurn`. Text may be empty only when the stop reason is `TOOL_USE`. |
| `StopReason` | Adds `TOOL_USE`. |

Validation rejects a conversation if a call has no result, a result has no call, a result is
duplicated, or anything comes between a call and its result. The adapter raises
`LLMResponseError` if the model calls a tool when tools weren't offered or were disabled.

**Thinking**

- Bounded runs always use adaptive thinking, with the same setting for the whole run (V9,
  V10). The application never sends a disabled setting.
- The adapter sends it explicitly, but only to models on a short verified list that starts
  with `claude-haiku-5-5`.
- A bounded run with any other model fails with a configuration error before any request.

### 3. Opaque provider content

An assistant turn has two parts:

- **A neutral view** of text and tool calls, which our code reads.
- **An opaque payload** with the provider's complete content list, which only the adapter that
  created it reads.

When the conversation continues, the adapter sends the payload, never a version rebuilt from
the neutral view. This preserves thinking blocks, their order and any block type we don't
recognize.

- The payload carries a provider tag, and an adapter rejects content from another provider.
- It is excluded from `repr`, errors and logs.
- It stays in memory and is never written to disk in Stage 3.

Conversations are **append-only**. The system prompt, tools and output schema are built once
per run. The loop never trims, edits or summarizes earlier messages.

### 4. The tool-use loop

1. Validate the input. Invalid input sends no request.
2. Check the time and model-request limits.
3. Choose the request's purpose and tool mode from the request rules below.
4. Estimate the input and check the token budget (section 7).
5. Send the model request, then record its actual usage.
6. Act on the outcome:

| Outcome | Action |
|---|---|
| `TOOL_USE` | Check the tool-call limit before running anything, run every call, add the turn and its results, then return to step 2. |
| `END_TURN` | Validate the answer (section 5). If valid, finish. If invalid and no correction has been used, the next request is the correction. If the correction is invalid, stop. |
| `STOP_SEQUENCE` | Fail. We send no stop sequences, so this is unexpected. |
| Refusal, truncation, empty response or any other `LLMError` | Stop. The error passes through unchanged. |

**Model-request rules**

A run makes at most N model requests, 10 by default, including at most one content correction.
The last two are reserved and can **never** be used for tool calls, whatever the limit:

| Limit (N) | May use tools (1 to N-2) | Reserved (N-1 and N) |
|---|---|---|
| 10 (default) | 1 to 8 | 9 and 10 |
| 4 (live test) | 1 and 2 | 3 and 4 |
| 3 (minimum) | 1 | 2 and 3 |

Every request has one of three purposes:

| Purpose | Tools | When it is used |
|---|---|---|
| `tools` | Allowed (`auto`) | Requests 1 to N-2, until an answer completes or tools are shut down early. The model may call tools or give its final answer. |
| `final` | Disabled (`none`) | Request N-1, if request N-2 ended in tool calls. Also used earlier if tools are shut down early. |
| `correction` | Disabled (`none`) | The request right after the first completed answer that fails application-level validation. |

What happens after each response:

| Current request | Result | Next step |
|---|---|---|
| `tools`, before request N-2 | Tool calls | Run them, then send another `tools` request, or `final` if tools are shut down early |
| `tools`, request N-2 | Tool calls | Run them, then send request N-1 as `final` |
| `tools` or `final` | Completed and valid | **Finish immediately** |
| `tools` or `final` | Completed but invalid | Send the next request as `correction` |
| `correction` | Completed and valid | **Finish** |
| `correction` | Completed but invalid | **Stop** with `AgentOutputError` |
| Any | Truncation, refusal, empty response or transport failure | **Stop**, with no correction |
| Any | A run limit is reached | **Stop** with `AgentLimitError`, with no correction |

**The reservation**

- The last two requests are a reservation, not a fixed sequence. They are used only if earlier
  requests haven't already finished the run or used the correction.
- Request N-1 is either the `final` response or, if request N-2 gave a completed but invalid
  answer, the `correction`.
- Request N can only be the `correction`, and only after request N-1 was a `final` response
  that failed validation.
- Once a correction has been sent, the run always ends with its result. Unused requests are
  never spent on more tool calls or a second correction.
- The limit must be at least 3, so that one request can use tools.

**Examples with the default limit of 10**

| Sequence | Requests used | Result |
|---|---|---|
| Requests 1 to 3 call tools; 4 is valid | 4 | Success |
| Requests 1 to 3 call tools; 4 is invalid; 5 corrects it | 5 | Success |
| Requests 1 to 3 call tools; 4 is invalid; correction 5 is invalid | 5 | `AgentOutputError` |
| Requests 1 to 7 call tools; 8 is invalid; 9 corrects it | 9 | Success |
| Requests 1 to 8 call tools; final response 9 is valid | 9 | Success |
| Requests 1 to 8 call tools; 9 is invalid; 10 corrects it | 10 | Success |
| Requests 1 to 8 call tools; 9 is invalid; correction 10 is invalid | 10 | `AgentOutputError` |
| Requests 1 to 8 call tools; 9 is truncated or refused | 9 | The `LLMError`, with no correction |

**Early tool shutdown and missing information**

- If no tool calls or tool-result allowance remain, tools are disabled early and the next
  request is `final`. If its answer is invalid, the request after it is the correction.
- `requirements-v2` tells the model from the start to record missing information as open
  questions when it can't look something up. No reminder is added after tool results, because
  of V15.

**Tool protocol**

- Tools and permissions are fixed when the run starts and can't change.
- Tools are declared strict. Their names and arguments are still validated before use.
- Calls run one at a time, in the order received.
- The allowance is checked before the first call runs. If a response contains more calls than
  the run has left, the run stops and **none** are executed.
- If the run continues, every call has exactly one matching result, and all results go in one
  message.

**Tool execution failures**

- **Expected errors**, such as a missing file, return one matching result per call, with a
  fixed error message. The other calls in the batch still run. The only exception is the third
  blocked path, which ends the run (section 6).
- **An unexpected internal exception** ends the run immediately:
  - The remaining calls in the batch aren't executed.
  - Calls that already ran are **not rolled back**, and the application doesn't claim that
    they were. The Stage 3 tools granted to `RequirementsAgent` only read, so they leave
    nothing to undo. This will matter once an agent can write.
  - No results from the batch are sent, and no further model request is made.
  - A safe failure event is recorded with the tool name, a fixed `internal_error` code and the
    number of calls executed and not executed. It contains no exception text, arguments, paths
    or file contents.

`SDLCBaseAgent` stays unchanged for single-request agents. `RequirementsAgent` moves to a new
base class that adds a tool set and an output model. The released `requirements-v1` prompt and
its hash don't change.

### 5. Structured output and correction

`RequirementsAgent` returns a frozen `Requirements` model containing a summary, user stories
with "given, when, then" acceptance criteria, labelled assumptions and open questions. All
fields are required. There are no enums or free-form dictionaries. A vague idea may produce no
user stories.

**What each check covers:**

| Check | Covers | Doesn't cover |
|---|---|---|
| Anthropic's schema guarantee | Structure and types, within the supported part of JSON Schema | Text lengths, most counts, relationships between fields |
| Pydantic (**application authority**) | The full model and our business rules, such as unique labels, valid references and size limits | Whether the content is true or sensible |
| Human review | Correctness and usefulness | |

The adapter sends a simplified schema. Our code always validates against the full model. We
don't use the SDK's `messages.parse()`, so that parsing errors, which can contain model
output, stay under our control.

**One content correction**

- There is at most one per run, whichever request produced the invalid answer.
- It applies only to a **completed** response (`END_TURN`) that fails parsing or Pydantic
  validation.
- Truncation, refusals, empty responses, transport failures and exhausted limits never trigger
  it.
- It uses the next model request, with the same tools definition and `tool_choice: none`.
- The loop keeps the assistant turn unchanged and adds a message listing field locations and
  error types, with at most 20 entries.
- It counts as a model request, and its tokens count toward the budget.
- The two-request reservation (section 4) ensures that a model request is always available for
  it.
- If too little time or token budget remains, it isn't sent and the run ends with
  `AgentLimitError`.
- If the corrected answer is invalid, the run ends with `AgentOutputError`.

This is not a transport retry. A transport retry repeats a request that failed. A correction
asks for a better answer after a request that succeeded.

### 6. Workspace sandbox

**Layout**

```text
.workspaces/              git-ignored
    <run ID>/
        project/          disposable copy; the only directory tools can see
        output/           requirements.json, written by the application
```

**Creation**

- `.workspaces/` is at the project root and is added to `.gitignore`.
- The run ID is random and generated by the application.
- Directories are readable only by the current user (`0700`), as are files (`0600`).
- The source is always the trusted `examples/acme-bookstore/`. No command option, setting or
  model output can select another path.
- Files are copied, never linked, so tools can't change the source.
- The copy is refused if the source contains symlinks or special files, or is too large.

**Cleanup and retention**

- `project/` is deleted when a run ends, whether it succeeds, fails or is interrupted.
- `output/requirements.json` is kept after a successful run.
- A failed run leaves no output, and its directory is removed.
- Saved run directories are kept for **30 days** by default. The period is configurable, with
  a minimum of 1 day. To keep a result longer, copy it elsewhere.
- Expired directories are removed at the start of each `ask`. A directory's age is measured
  from its last modification time, which is normally the end of its run. `check` never deletes
  anything.

**Cleanup safety**

- Cleanup must never delete anything outside `.workspaces/`.
- It considers only direct children of `.workspaces/` that are real directories with a valid
  run ID as their name. Everything else is skipped.
- It never follows symlinks. If `.workspaces/` is itself a symlink, both cleanup and the run
  are refused.
- Before each deletion, it confirms that the directory's real parent is the real
  `.workspaces/`.

**Cleanup is best-effort**

- If a directory can't be removed, the run's result doesn't change. The failure is counted in
  the log, and a later cleanup tries again once the directory has expired.
- Forced termination, a crash or a power loss can leave an abandoned run directory, including
  its project copy. It contains only a copy of the fictional project and any output already
  saved. It is removed by a later `ask` after the retention period, or can be deleted
  manually.

**Saving the result**

- Only a validated `Requirements` object is saved, never raw model text.
- The application writes a temporary file in `output/`, flushes it to disk, then renames it to
  `requirements.json` in one atomic step.
- `output/` is outside `project/`, so no tool can read or change it.

**Tools**

| Tool | Behavior | Granted to `RequirementsAgent` |
|---|---|---|
| `list_files` | Lists files below a directory with relative paths and sizes, sorted, and says if the list was cut short | Yes |
| `read_file` | Returns one whole UTF-8 text file, or an error | Yes |
| `write_file` | Creates or replaces one UTF-8 text file in an existing directory | **No.** Built and tested, but granted to no agent in Stage 3 |

**Path checks, in order**

1. Reject empty or overlong paths, control characters, backslashes, absolute paths and `..`.
2. Reject any part that starts with `.`, such as `.env` or `.git`. A single `.` is allowed and
   means the project root.
3. Reject any existing part that is a symlink, even if it points inside the project.
4. Resolve the real path and require it to be inside `project/`.
5. Refuse a symlink when opening the file, then confirm that the open file is a regular file
   within the size limit.

**Blocked paths**

- A failure in any of these checks for a path reason counts as a blocked attempt. A missing,
  oversized or non-text file doesn't.
- The model receives a fixed message for the first and second attempts. The **third ends the
  run**.

**Threat model and limits of this design**

- **Protects against:** a confused model, or a model influenced by text in project files,
  asking for paths outside the project.
- **Assumes:** no other process changes the run directory during a run, and tools run one at a
  time.
- **Doesn't protect against:** another program or user on the same machine changing
  directories between a check and the open. These checks do **not** prevent every filesystem
  race.
- **Isn't** an operating-system sandbox. It limits our tools, not the Python process.

**Required before any agent gets write access or generated code is executed:** stronger file
operations that open each directory relative to the previous one, or operating-system
isolation. That change needs its own ADR.

### 7. Limits

All values are validated settings unless marked fixed. Defaults are starting points, not
measurements.

| Limit | Default |
|---|---|
| Model requests per run, including the final response and any correction. The last two are never available for tool calls. | 10 (minimum 3) |
| Content corrections per run | 1 (fixed) |
| Tool calls per run | 20 |
| Blocked path attempts per run | 3 (fixed) |
| Time per run | 5 minutes |
| Output tokens per model request | 8,000 (existing setting) |
| Estimated tokens per run | 100,000 |
| Minimum output tokens needed to send a request | 2,000 |
| Bytes per file read | 24 KiB |
| Bytes per tool result | 32 KiB |
| Files returned by `list_files` | 200 |
| Total tool-result content per run | 64 KiB |
| Sample project size | 500 files, 5 MiB |
| Retention of saved run directories | 30 days |

**Context growth**

- Every successful result counts toward the 64 KiB total, including repeated reads of the same
  file.
- A result that doesn't fit is replaced by a fixed error. Files are never partly returned.
- Fixed error messages are at most 256 bytes. The tool-call limit therefore also bounds them.
- Using the documentation's guide of about 2.5 characters per token [S9], 64 KiB of plain
  English is roughly 26,000 tokens. Because the conversation is resent with each request, the
  token budget will usually be reached first.

**Token budget**

The 100,000-token setting is an **application-enforced estimated budget, not an absolute
billing ceiling**. It covers the sum of all four `TokenUsage` counts. Repeated input counts
each time it is sent.

Before **every** model request, including the final response and a correction:

1. Send the complete request to the token-counting endpoint.
2. Calculate: tokens available = run budget − actual usage so far − estimated input.
3. If fewer than 2,000 are available, stop with `AgentLimitError`.
4. Otherwise, set `max_tokens` to the smaller of the configured limit and the available
   tokens.
5. Reserve the estimated input plus that `max_tokens`.

After a successful response, replace the reservation with the actual usage. Refusals and
truncated responses report usage too, so they are also reconciled.

If token counting fails, the run stops. The loop doesn't fall back to a guess.

**Why it isn't a billing ceiling**

- The count is an estimate, so actual input can differ by a small amount.
- A request that fails or times out may not report usage, even if some of it was billed. The
  run ends, and its reservation is logged as unconfirmed.
- Tokens aren't dollars. Dollar budgets and dated pricing remain in Stage 8.

**Transport retries are disabled.** Bounded runs create the client with zero SDK retries, for
both kinds of request, so hidden attempts can't use tokens unseen. `ask` therefore ignores the
existing `AGENTIC_SDLC_LLM_MAX_RETRIES` setting, and `check` reports this. The cost is lower
resilience: one rate limit, overload or network error ends the run, and the user must start
again. A rejected Console access token also isn't refreshed and retried.

**Time limit**

- It covers the whole run and is checked before every model request, token-count request and
  tool call.
- Each request's timeout is the smaller of the configured timeout and the time left.
- It is measured with a clock that isn't affected by system time changes.

### 8. CLI output, errors and logging

**Output.** After saving, `ask` prints:

- a readable summary generated from the validated `Requirements` object;
- token usage;
- the path of the saved file.

The raw response is never printed. The summary still contains text written by the model, so
terminal control characters are removed as in Stage 2.

| Result | Exit code |
|---|---|
| Success | 0 |
| `LLMError`: a model or token-count request failed | 1 (unchanged) |
| Command-line usage error | 2 (unchanged) |
| Configuration or workspace setup error | 3 |
| Invalid idea | 4 (unchanged) |
| `AgentLimitError`: a request, tool-call, token, time or blocked-path limit was reached | 5 |
| `AgentOutputError`: no valid answer | 6 |
| The validated result couldn't be saved | 7 |
| Unexpected failure | 70 (unchanged) |
| Interrupted (Ctrl+C) | 130 (unchanged) |

Error messages are fixed text. Validation errors are never chained, because they contain model
output.

**Logging.** The loop reports events to an observer supplied by the CLI, so usage is recorded
even if a later request fails. The CLI writes JSON lines linked by run ID:

| Event | Allowed fields, besides time, level and run ID |
|---|---|
| `model_request` | Sequence number, purpose (`tools`, `final` or `correction`), model, stop reason, estimated input, `max_tokens`, actual token counts, duration, request ID, error type |
| `tool_call` | Sequence number, tool name, outcome, reason code, result size, duration |
| `agent_run` | Existing Stage 2 fields, plus totals for requests, tool calls executed and not executed, blocked attempts, corrections and unconfirmed tokens, and which limit ended the run |
| `workspace_cleanup` | Numbers of directories removed, skipped and failed |

- **Never logged:** paths supplied by the model, tool arguments, call IDs, file contents,
  ideas, prompts, model output, opaque content, validation details, exception text or secrets.
- An unrecognized tool name is logged as `unknown`.
- Reason codes come from a fixed list: `path_invalid`, `path_outside_project`, `path_hidden`,
  `path_symlink`, `not_found`, `not_regular_file`, `not_text`, `file_too_large`,
  `result_limit`, `invalid_arguments`, `unknown_tool`, `io_error` and `internal_error`.

### 9. Testing

**Offline**, using `FakeLLMClient` with scripted token counts, a mock HTTP transport, a fake
clock and temporary directories:

- **Loop:** single and multiple calls, every stop reason, and each limit at and just over its
  boundary.
- **Request rules:**
  - Every row of the examples table in section 4 is a test that checks the number of requests,
    their purposes and their tool modes.
  - With limits of 10, 4 and 3, the last two requests never allow tools.
  - After a correction, no further request is sent, even if some remain.
  - Early tool shutdown leads to a `final` request, then a correction if its answer is
    invalid.
  - The smallest limit, 3, allows one `tools` request, one `final` and one `correction`. A
    limit of 2 is rejected as a configuration error.
- **Protocol:** one result per call; no calls executed when there are too many; tools
  unchanged throughout.
- **Tool failures:** expected errors give one fixed result per call. An unexpected exception
  partway through a batch stops the run, sends no further request and logs only the safe
  event.
- **Round trip:** thinking, redacted thinking and an unknown block are returned identical and
  in order.
- **Thinking:** every bounded request uses adaptive thinking, and an unverified model is
  rejected before any request.
- **Structured output:**
  - A valid answer finishes the run, an invalid answer is corrected once, and an invalid
    correction stops the run.
  - No correction follows truncation, a refusal, an empty response, a transport failure or an
    exhausted limit, whether it occurs in a `tools` or a `final` request.
  - An invalid answer with too little time or token budget left ends with `AgentLimitError`,
    and no correction is sent.
- **Budget:** estimates replaced by actual usage, `max_tokens` reduced as the budget shrinks,
  count failure, and no SDK retries.
- **Context growth:** repeated reads of one file reach the 64 KiB limit.
- **Sandbox:** `../../.env`, `/etc/hosts`, symlinked files and directories, hidden, oversized
  and non-text files, for every file tool.
- **Blocked paths:** the third attempt ends the run.
- **Workspace:** permissions, cleanup after success, failure and interruption, atomic saving,
  and an unchanged source project.
- **Retention:** directories just under and over the limit, unrecognized names, symlinks, a
  symlinked `.workspaces/`, failed deletions, and proof that nothing outside `.workspaces/` is
  removed.
- **Permissions:** a scripted `write_file` call from `RequirementsAgent` is refused and
  changes nothing.
- **Leaks:** markers planted in ideas, paths, files, output and exceptions never appear in
  logs or errors.

These tests don't prove that the design resists filesystem races.

**Live and opt-in**, using `AGENTIC_SDLC_RUN_INTEGRATION=1`:

- One `RequirementsAgent` run on the sample project.
- At most 4 model requests, 6 tool calls, 4,000 output tokens per request and 30,000 estimated
  tokens. Requests 1 and 2 may use tools. Requests 3 and 4 are reserved under the same rules.
- It checks that at least one tool was used and that the result is valid, and reports only
  fixed messages.
- It confirms V2, V8 and V14 in practice. CI never runs it.

## Security considerations

- **Prompt injection:** project files are untrusted, and their content goes only into tool
  results. `RequirementsAgent` can't write, but injected text could still distort its
  requirements. A human must review them.
- **Data sent to the provider:** the idea and everything the agent reads are sent to
  Anthropic, for both token counting and model requests. Stage 3 uses only a fictional
  project.
- **Schemas:** the provider may cache schemas for up to 24 hours [S1], so they contain no
  sensitive data.
- **Saved output:** `requirements.json` contains text written by the model and must be treated
  as untrusted by later stages.

## Alternatives considered

| Alternative | Why not |
|---|---|
| SDK tool runner | Beta, tied to one provider, logs tool exceptions, and gives less control over limits |
| Agent framework or hosted agents | Already rejected in ADR-0008 |
| Estimating tokens from text length | Not reliable enough to enforce a budget |
| Keeping SDK retries on | More resilient, but failed attempts may be billed without reported usage |
| Turning thinking off | The model might skip needed tool calls (V9) |
| A "submit requirements" tool | The model may finish without calling it |
| Prompt-only JSON | No schema guarantee |
| Neutral models for every provider block type | Would lose unknown blocks |
| Letting the agent write `requirements.json` | Unneeded write access, and unvalidated output could be saved |
| User-selected project folders | Increases exposure before stronger controls exist |
| A container for each run | Stronger, but not needed for read-only tools on a fictional project |

## Consequences

**Benefits**

- Later agents can reuse the loop, limits and tools.
- Requests, tool calls and context growth have hard limits, and token use has a clear, honest
  budget.
- Requirements become validated data that Stage 4 can store.

**Tradeoffs**

- We maintain loop code that a library could provide.
- Each model request needs an extra token-count request, which adds time and another point of
  failure.
- With no retries, a temporary provider problem ends a run and wastes the tokens already used.
- Rejecting all symlinks and hidden files will be too strict for some real projects.
- Append-only history means that file content is paid for again with each request.
- With the default limit, at most 8 of the 10 model requests can use tools. Many runs will
  finish without using the last two.
- Saved results are deleted after 30 days unless they are copied elsewhere.

**Future extensions**

- Stage 4: store requirements as a run artifact and resume interrupted runs.
- Stage 5: grant `write_file`, after stronger file operations or isolation.
- Stage 6: isolation for running tests.
- Stage 7: approval gates, secret redaction and wider injection tests.
- Stage 8: dollar budgets, prompt caching and retries with full cost accounting.

## Resolved decisions

| # | Question | Decision |
|---|---|---|
| O1 | Where are runs stored? | A git-ignored `.workspaces/` directory, with configurable 30-day retention |
| O2 | Where is `requirements.json` saved? | In `output/`, outside the project copy, using an atomic write |
| O3 | Which project does `ask` read? | Always `examples/acme-bookstore/` |
| O4 | What does `ask` print? | A summary from the validated model and the saved path |
| O5 | Is there a time limit? | Yes, 5 minutes by default, configurable |
| O6 | Do blocked paths end a run? | Yes, on the third attempt |
| O7 | How does a run finish at its limit? | The last two model requests can't call tools. If still needed, they provide a final response and the run's single correction. Gaps become open questions. |

## Unresolved implementation details

These need investigation or testing, and are not decided here:

- whether the SDK offers a public, offline function to simplify schemas, or whether we must
  write one;
- how to serialize SDK content blocks so that they are returned exactly as received;
- how close token-count estimates are when the conversation contains thinking blocks;
- whether the SDK timeout limits total request time or only the wait between data. If it is
  the latter, a request could overrun the 5-minute limit;
- how to locate the project root reliably. Stage 3 is expected to run only from a repository
  checkout;
- how to keep the project's own test and lint commands from picking up files in `examples/`;
- whether the default limits suit the sample project;
- whether `SDLCBaseAgent` is still needed once `RequirementsAgent` has moved.

## Decision summary

- **Problem:** the requirements agent can't read a project, and other steps can't rely on its
  plain-text output. Adding tools creates risks of data exposure, runaway cost and loops that
  don't end.
- **Chosen approach:** our own bounded loop on the existing provider-neutral client. The agent
  gets read-only tools on a disposable copy, Pydantic decides whether its answer is
  acceptable, and the application saves the result.
- **Key tradeoffs:** more code to maintain and less resilience to temporary provider failures,
  in return for control, offline tests, safe logs and more honest cost accounting.
- **Stage 3 will deliver:** an `ask` command that reads the fictional Acme Bookstore project,
  saves a validated `requirements.json` and prints a readable summary, within defined limits.

## Implementation risks

| Risk | Effect | Mitigation |
|---|---|---|
| Opaque content isn't returned exactly | Rejected requests or lost reasoning | Prove the round trip with a mock transport before building the loop |
| Haiku 5.5 behaves differently from its documentation | The combined design fails in practice | One opt-in live test before Stage 3 is closed |
| No retries | More failed runs, each losing the tokens already used | Clear errors now; reconsider in Stage 8 |
| Limits too tight | Runs end early or miss information | Measure with the sample project, then adjust |
| Token estimates are off | The budget is slightly exceeded | Compare estimated and actual input in the logs |
| A request overruns its timeout | A run lasts longer than 5 minutes | Test the SDK's timeout behavior first |
| Filesystem race | A tool could reach a file outside the copy | Read-only access, no other writers, and a required upgrade before write access |
| Prompt injection in project files | Misleading requirements | No write access, plus human review |
| Cleanup deletes the wrong directory | Loss of the user's files | Strict checks on name, type and parent, no following of symlinks, and dedicated tests |

## Approved decisions

The project owner reviewed and approved these points explicitly:

1. **Automatic cleanup:** each `ask` permanently deletes run directories under `.workspaces/`
   that are older than the retention period, including saved results.
2. **Verified models only:** bounded runs accept only `claude-haiku-5-5` until another model
   is checked and added.
3. **Early tool shutdown:** tools are also disabled once the tool-call or tool-result
   allowance is used up.
4. **Default limits:** the values in section 7, especially the 24 KiB, 32 KiB and 64 KiB
   content limits, which were chosen without measurements.
5. **Retry setting:** `ask` ignores the existing `AGENTIC_SDLC_LLM_MAX_RETRIES` setting and
   always uses 0. `check` reports this.
6. **New exit codes:** 5, 6 and 7.
7. **Agent permission:** `RequirementsAgent` gets `list_files` and `read_file`. `write_file`
   is built but granted to no agent.
8. **Changes from the original roadmap:** `requirements.json` is saved by the application,
   outside the project copy, and all symlinks are rejected instead of only those that escape.

## References

Anthropic documentation, accessed 2026-12-21.

- [S1] Structured outputs:
  https://platform.claude.com/docs/en/build-with-claude/structured-outputs
- [S2] Combining JSON outputs and strict tool use:
  https://platform.claude.com/docs/en/build-with-claude/structured-outputs/combine-with-strict-tool-use
- [S3] Troubleshooting structured outputs:
  https://platform.claude.com/docs/en/build-with-claude/structured-outputs/troubleshooting
- [S4] Schema rules:
  https://platform.claude.com/docs/en/build-with-claude/structured-outputs/schema-rules
- [S5] Handle tool calls:
  https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls
- [S6] Parallel tool use:
  https://platform.claude.com/docs/en/agents-and-tools/tool-use/parallel-tool-use
- [S7] Thinking with tool use:
  https://platform.claude.com/docs/en/build-with-claude/thinking/reference/tool-use
- [S8] Thinking blocks:
  https://platform.claude.com/docs/en/build-with-claude/thinking/reference/blocks
- [S9] Claude Haiku 5.5: https://platform.claude.com/docs/en/models/haiku-5-5/overview and
  https://platform.claude.com/docs/en/models/haiku-5-5/whats-new-haiku-5-5
- [S10] Prefix checks on thinking blocks:
  https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks
- [S11] Define tools:
  https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools
- [S12] Token counting: https://platform.claude.com/docs/en/build-with-claude/token-counting
- [S13] Tool runner: https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-runner
- [S14] Prompting Claude Haiku 5.5:
  https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/prompting-claude-haiku-5-5
- [S15] Count tokens API reference:
  https://platform.claude.com/docs/en/api/python/messages/count_tokens
- [S16] Thinking configuration:
  https://platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration
- [S17] Stop reasons:
  https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons

Project records:

- [ADR-0003](0003-pydantic-domain-models.md): Pydantic models
- [ADR-0004](0004-read-only-dashboard-security.md): untrusted output
- [ADR-0008](0008-llm-client-without-agent-framework.md): the LLM client this ADR extends
- [Roadmap](../roadmap.md): Stage 3 (this ADR) and Stages 4 to 8 (future extensions)
