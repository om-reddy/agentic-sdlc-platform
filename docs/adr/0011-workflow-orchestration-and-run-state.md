# ADR-0011: Sequential workflow orchestration with persistent run state and a run-wide token budget

- **Status:** Accepted
- **Date:** 2026-12-26
- **Extends and partly supersedes:** [ADR-0002](0002-sqlite-with-repository-layer.md),
  [ADR-0003](0003-pydantic-domain-models.md),
  [ADR-0008](0008-llm-client-without-agent-framework.md) and
  [ADR-0009](0009-tool-use-loop-and-workspace-sandbox.md), as listed below

## Context

The platform has two halves that aren't connected. The dashboard reads workflow runs from SQLite, but
every run there is synthetic. The requirements agent does real work, but `ask` keeps its result only as a
file, with no run history and no way to continue after a failure.

Stage 4 of the [roadmap](../roadmap.md) connects them with a workflow that survives interruption. The
existing code can't do this yet:

- `WorkflowRepository.save_run` stores a complete run once. Nothing can update a run.
- The schema accepts two attempts with the same run, stage and number.
- Artifacts have no version, hash or parent, and can be overwritten.
- No state describes a run that stopped and can continue.
- In `ask`, a paid answer exists only in memory until it is saved.

Drivers:

- **Recovery:** finished work is never repeated, and state is always consistent after a crash.
- **Cost control:** no money is spent without a person's decision.
- **Traceability:** later artifacts can refer to an exact, unchangeable version of the requirements.
- **Simplicity:** one process on one computer. No distributed-systems machinery.

### Terms

| Term | Meaning |
|---|---|
| **Run** | One execution of the workflow for one feature request |
| **Step** | One unit of the workflow, matching one SDLC stage |
| **Attempt** | One execution of a step. Stored as a `StageExecution` |
| **Artifact** | An unchangeable, validated output of a step that runs an agent |

### Relationship to existing decisions

Accepted ADRs are not edited.

| Earlier decision | Effect of this ADR |
|---|---|
| ADR-0002: SQLite, no ORM, parameterized SQL, read-only dashboard connections | Kept |
| ADR-0002: all SQL in `storage/repository.py` | **Superseded:** all SQL stays in the `storage` package |
| ADR-0003: simulated and live runs share models, tables and queries | Kept |
| ADR-0003: `execution_mode` is the only difference; no separate database | **Superseded:** live records carry more required data, and live runs have their own file with the same schema |
| ADR-0008: the base `Agent` class for single-request agents | **Superseded:** removed (section 9) |
| ADR-0009: allowed imports between packages | **Extended** by section 1 |
| ADR-0009: the workspace chooses its own random ID | **Extended:** the orchestrator can supply it (section 6) |
| ADR-0009: a failed run reports its totals only to the observer | **Extended:** the caller also gets them from a token ledger (section 7) |
| ADR-0009: the application saves `requirements.json` | Kept for `ask`. For `run`, the database holds the result |
| ADR-0009: run limits, no request retries, no provider conversation on disk, logging rules | Kept |

## Decision

Build a small sequential orchestrator on SQLite. The workflow is fixed in code and deterministic.
Intelligence, and its limits, stay inside each agent. There is no graph engine, no workflow framework and
no new dependency.

### 1. Packages and boundaries

| Module | Responsibility |
|---|---|
| `orchestration/definition.py` | The ordered steps, their input and output models, and the workflow version |
| `orchestration/engine.py` | Chooses the next step, starts and finishes attempts, and applies the recovery rules |
| `orchestration/steps/` | One module for each step that runs an agent |
| `storage/run_store.py` | The only code that changes live runs, with one transaction per change |

```text
cli                  -> orchestration, storage, agents, llm, tools, workspace
orchestration/steps  -> agents, llm, tools, workspace, domain
orchestration engine -> storage, domain
storage              -> domain
web -> services      -> storage   (unchanged)
```

- The engine knows nothing about agents, models or files. A step turns its own errors into a fixed error
  code and a failure kind, which the engine acts on.
- Agents know nothing about runs or storage.
- The command line creates the LLM client and the database connection, and passes them in.
- Nothing in `orchestration` imports the provider adapter.
- Import-boundary tests enforce these rules.

### 2. The workflow

Stage 4 has two steps:

| Step | Work | Output |
|---|---|---|
| `intake` | Validates the idea | A feature request, not an artifact |
| `requirements` | Runs `RequirementsAgent` | A requirements artifact |

- **Intake is the one exception to the artifact rule.** Every other step completes by saving an artifact.
  Intake completes by saving the feature request, which is the input that artifacts are traced back to. It
  runs no agent and uses no tokens.
- **Saving is not a step.** It is part of completing a step (section 5). As a separate step, a crash
  before it would lose a paid answer.
- An invalid idea is refused before a run is created, so it leaves no record.
- Each step declares its input and output models. A step receives the stored feature request or validated
  artifacts, never another agent's conversation.
- The workflow has a version, saved with each run. `resume` refuses a run that was started with another
  version, and changes nothing.
- Branches, parallel steps, plugins and workflow files are out of scope.

### 3. States

**Runs**

| From | To | When |
|---|---|---|
| (new) | `running` | The run is created |
| `running` | `succeeded` | The last step completed |
| `running` | `paused` | A step stopped, and another attempt is allowed |
| `running` | `failed` | No attempt or budget is left for the work that remains, or stored data is damaged |
| `paused` | `running` | A person runs `resume` |
| `paused` | `failed` | `resume` finds damaged stored data, or no attempt or budget left |

`paused` is new. `succeeded` and `failed` are final. `awaiting_approval` and `rejected` remain for Stage 7.

**Attempts**

| From | To | When |
|---|---|---|
| (new) | `running` | Saved before the step does any work |
| `running` | `succeeded` | The step completed |
| `running` | `failed` | The step ended with an error |
| `running` | `interrupted` | Ctrl+C, or a crash that was found later |

`interrupted` is new. An attempt never restarts: `resume` creates the next one. Each attempt records its
trigger: `first`, `recovery` or `rework`. Rework metrics count only `rework`, so recovering from a crash is
never reported as rework. The demo seeder will mark its own repeated attempts as `rework`.

Every change names the state it expects. If the stored state is different, nothing changes and the
command fails. A failed run also records why, such as `attempts_exhausted` or `budget_exhausted`.

### 4. Live and simulated records

The models, tables and queries stay shared, but the records give different guarantees:

| | Simulated | Live |
|---|---|---|
| Purpose | Display | Source of truth |
| Written by | The demo seeder, as complete runs | `run_store.py`, one change at a time |
| Lifetime | Replaced at every start | Kept |
| File | `data/demo.sqlite3` | `data/live/runs.sqlite3`, private to the current user (section 11) |

- **Schema version 2** adds the new states, the attempt and artifact details below, and the link table.
- New columns may be empty for simulated records. A database rule requires them for live ones where they
  apply.
- No live data exists before this change, so nothing is migrated. An older demo file is recreated
  automatically, but only if it holds nothing except simulated records.
- **Cost:** a live run's cost is stored as unknown, not as zero, until Stage 8 adds real cost tracking.

### 5. Transactions

| Transaction | What it saves |
|---|---|
| **Create** | The feature request, the run with its limits, and its completed `intake` attempt |
| **Start** | The new attempt with its **token allowance** and **workspace ID**, and the run as `running` |
| **Progress** | The token usage of each model request, once it is reported. Informative only |
| **Complete** | The artifact, its links, the attempt as `succeeded` with its charge, and the run's new state |
| **Stop** | The attempt as `failed` or `interrupted` with its error code and charge, and the run's new state |

- **Start comes first.** No model request is sent and no workspace file is created until Start is confirmed
  as saved.
- **Complete is all or nothing.** An agent step is never finished without its artifact, and no artifact
  exists for an unfinished step.
- Files can't take part in a database transaction, so the database is the only source of truth for `run`.
- `BoundedAgent` ignores its observer's errors on purpose. Progress records may therefore be incomplete.
  Neither completion nor the budget depends on them. The budget uses the token ledger (section 7).

**If a commit reports an error, its outcome is uncertain.** All IDs are chosen before the transaction, so
the orchestrator can find out what happened:

1. It opens a new connection and reads the stored state.
2. If the change is there, with the expected IDs and artifact hash, it was saved. Nothing is repeated.
3. If the earlier state is there, the same local transaction is tried again, with the same IDs and only a
   few times.
4. If the state can't be read, or is neither of these, the command stops and sends nothing. A finished
   answer is printed as "not confirmed as saved".

A commit that is refused because the dashboard is reading at that moment is not uncertain. It was not saved,
the transaction is still open, and the same commit is tried again.

Only the local transaction is ever tried again, never the step or a model request. `resume` always begins
from the stored state in the same way.

**What this guarantees, and what it doesn't**

| Guaranteed | Not guaranteed |
|---|---|
| The stored state is consistent: a step and its artifact are saved together or not at all | That a model request runs exactly once. A new attempt can repeat work the provider already did and billed |
| A step that is stored as completed is never run again | That every paid answer is kept. One can be lost after it arrives and before Complete is saved |
| A person decides before any new attempt | That the recorded usage equals the provider's bill |

### 6. Recovery

**A model request is never repeated automatically.** After a crash, we can't know whether the provider
received or billed the last request. A person decides by running `resume`, which first shows what the run
has used.

| Situation | Result |
|---|---|
| Crash or forced stop | The run still says `running`. `resume` marks the attempt `interrupted` and starts the next one |
| Ctrl+C | Attempt `interrupted`, run `paused` |
| Rate limit, timeout or service error | Attempt `failed`, run `paused` |
| Credential or configuration error | Attempt `failed`, run `paused` |
| Refusal | Attempt `failed`, run `paused`, with a warning that repeating is unlikely to help |
| Invalid answer after its correction | Attempt `failed`, run `paused` |
| Agent limit reached | Attempt `failed`, run `paused` |
| Unexpected internal error | Attempt `failed`, run `paused`; only the error's type is shown |
| Crash before **Complete** is saved | The answer is lost. The step needs another attempt |
| Crash after **Complete** is saved | `resume` continues after that step. If the run is finished, it reports the result and sends nothing |
| **Complete** can't be saved | Section 5 applies. If it was not saved, the result is printed as "not saved" |
| Damaged artifact | An unfinished run becomes `failed`. A finished run doesn't change, but the damage is reported. The artifact is never passed on |

A `paused` result in this table becomes `failed` if section 7 allows no further attempt.

**One process per run.** `run` and `resume` hold an operating-system lock on the run for as long as they
work. A second process is refused at once. The system releases the lock when a process ends, even if it is
killed, so there are no timeouts or heartbeats. `runs list` shows a run that says `running` without a lock
as stopped, and changes nothing.

**Workspaces.** Every attempt gets a new project copy. The orchestrator chooses the workspace ID and saves
it in Start. Only then does `WorkspaceManager` create a folder with exactly that name, and it refuses a
name that already exists. After a crash, `resume` therefore always knows which folder may have been left
behind. Holding the run's lock, it deletes that folder with the existing safe deletion code. A missing
folder is fine. A failed deletion is reported and doesn't block the run, because the 30-day cleanup remains
as a backstop.

### 7. Token budget and limits for a whole run

`RunLimits` covers one agent call. These limits cover the run, and are fixed when it is created:

| Limit | Default |
|---|---|
| Attempts per step | 3 |
| Estimated tokens for the run | 200,000 |
| Minimum output tokens, as in ADR-0009 | 2,000 |

They are starting points, not measurements. A run isn't created if its budget is below the minimum.

**Three different amounts are kept for each attempt and never mixed:**

| Amount | Meaning |
|---|---|
| **Measured usage** | Tokens that the provider reported. May be incomplete |
| **Reserved allowance** | The most the attempt was given. Saved in Start, before any paid request |
| **Charged usage** | What counts against the run's budget once the attempt ends, and whether it is measured or conservative |

**Allowance:** the smaller of the agent's own token limit and what the run has left. While an attempt is
`running`, its whole allowance counts as used.

**How the agent reports its usage.** Today, a failed agent run reports its totals only to its observer, and
observer errors are ignored. A timeout combined with a failed log write would leave the caller with no
numbers at all. Accounting therefore gets its own path, separate from logging:

- The step creates a **`TokenLedger`** for each attempt and passes it to `BoundedAgent.run`. It is a small
  object in memory, defined in the `agents` package. It holds only token counts, never text.
- Because the step owns the ledger, it can read it however the agent ends: success, error or Ctrl+C.

| Moment | What the agent does | Result |
|---|---|---|
| Before each paid request | **Reserves** the estimated input plus the maximum output | If this fails, the request is not sent |
| The provider reports usage, also with an error | **Settles** the reservation with the measured usage | The request is measured |
| The request ends without valid usage | Nothing | The reservation stays open, so the usage is **incomplete** |

- Settling adds the measured usage before it releases the reservation. An interruption between the two can
  count tokens twice, but never miss them.
- Ledger errors are never ignored, unlike observer errors.
- The agent's `RunSummary` is calculated from the ledger, so logs and accounting can't disagree.
- The step returns the ledger's totals with every outcome: measured usage, open reservations, and whether
  usage is complete. **Complete** or **Stop** saves them with the charge.
- Token-count requests are free and aren't in the ledger.

**Charge:** set once, when the attempt ends, by the first rule that fits:

| What is known | Charge | Basis |
|---|---|---|
| The ledger's totals, with no open reservation | Measured usage, even above the allowance | `measured` |
| The ledger's totals, with an open reservation, such as after a timeout | Measured usage plus the open reservation | `conservative` |
| No totals, because the process was killed or the totals are invalid | The allowance, or the usage in the progress records if that is higher | `conservative` |

- **The budget doesn't depend on callbacks.** While the process lives, the ledger has the numbers. If it
  dies, the allowance saved in Start applies. Progress records can only raise that charge.
- Reservations inside an attempt aren't saved one by one. The allowance already covers them.
- **Remaining gap:** a conservative charge can still be too low if a request used more than its estimate and
  the process was killed before saving that. The charge is a careful estimate, not a billing ceiling.
- With the default agent limit of 100,000 tokens, two crashes use up a run's budget.

**Overruns.** Estimates can be too low, so usage can exceed the allowance.

- A valid answer is still saved, and its step still succeeds. `BoundedAgent` already works this way.
- The full measured amount is charged, and the budget left never goes below zero.
- If it was the last step, the run succeeds. If steps remain and the budget is exhausted, the run becomes
  `failed` and keeps its finished artifacts.

**When another attempt is allowed.** An agent step may start only if both are true:

1. It has used fewer attempts than the limit.
2. The run has at least the minimum output tokens left.

- This is checked when an attempt ends, and again inside **Start**. If it fails, the run becomes `failed`,
  and nothing is sent.
- Meeting the minimum doesn't guarantee that a request fits, because the input needs tokens too.
  `BoundedAgent` estimates the input first, with a free token-count request, and sends no paid request if
  too little is left.
- If an attempt that was given everything the run had left stops at its token limit, the run becomes
  `failed`, because another attempt could not have more.
- A `failed` run can't be resumed. A new `run` is needed, with its own budget.

### 8. Artifacts and traceability

| Property | Rule |
|---|---|
| ID | Random. Names exactly one version |
| Content version | 1, 2, 3 and so on, for each feature request and artifact type |
| Schema version | The format of the content, such as `requirements/1` |
| Content | The validated model as JSON |
| Hash | SHA-256 of the stored content, checked every time a step or `resume` loads it |
| Origin | The attempt that produced it, which records the agent, prompt version and model |
| Parents | Links to other artifacts: `derived_from` or `supersedes` |

**What can't change.** Database triggers refuse these changes to live records, including replacing a row:

| Record | Protection |
|---|---|
| Artifact: ID, content, hash, versions and origin | No update or deletion |
| Links between artifacts | No update or deletion. None can be added once the child artifact exists |
| Finished attempts, including agent, prompt version, model and charge | No update or deletion |
| Feature requests | No update or deletion |
| Runs | ID, feature request, workflow version and limits never change. A finished run can't change at all |

A correction is always a new version.

**`REPLACE` needs its own protection.** SQLite's `INSERT OR REPLACE` deletes the old row without running
delete triggers, unless a connection turns on an extra setting. Triggers on update and delete are therefore
not enough. Two rules, both stored in the database file, close the gap:

- An insert trigger on each protected table refuses a row that matches an existing one on **any** unique
  key, not only the ID.
- These tables are created `WITHOUT ROWID`. Otherwise a row could be replaced through SQLite's hidden row
  number, which no unique key covers.

This was tested on a prototype with 15 ways to overwrite or delete a protected row. Update and delete
triggers alone stopped 10 of them, and both rules together stopped all 15. The same cases become permanent
tests.

**Links are saved before their child artifact.** Both are saved in the same transaction:

- The reference to the **child** is `DEFERRABLE INITIALLY DEFERRED`, so SQLite checks it at commit. If the
  child is missing, the commit is refused and `run_store.py` rolls the transaction back.
- The reference to the **parent** is checked at once, because the parent must already exist.
- Once the child exists, a trigger refuses further links for it. An artifact's parents are therefore fixed
  from the start, and links can't form a loop.
- SQLite checks references only if each connection turns that on, as `connect()` already does.
  `run_store.py` confirms the setting before it writes, and uses explicit transactions.

**Uniqueness and references,** enforced by the database:

- One attempt for each run, stage and attempt number, and at most one `running` attempt per run.
- One artifact for each feature request, type and content version, and one of each type per attempt.
- An artifact's attempt must belong to the same run and stage, and its run to the same feature request.
- Both ends of a link must exist, be different and belong to the same feature request.

`run_store.py` also checks rules that need more than one row: the attempt has succeeded when Complete is
saved, versions have no gaps, and `supersedes` points to the previous version of the same type.

**Limits of this protection.** It stops mistakes in our own code. Someone who can write to the file can
remove the triggers. The hash finds accidental damage, but doesn't prove who wrote the content.

**References** always name the artifact: `<artifact ID>#US1` for a story, `<artifact ID>#A1` for an
assumption and `<artifact ID>#US1.AC2` for a story's second acceptance criterion. Positions are safe
because a version never changes.

- **The `Requirements` model doesn't change**, so neither does the prompt or what the model must return.
- `US1` in one version isn't assumed to be `US1` in the next. Matching them is left to Stage 7.
- In Stage 4 every `run` creates a new feature request, so each artifact is version 1 without parents.
  The rules exist now because Stage 5 depends on them.

### 9. One base class for agents

`SDLCBaseAgent` and `AgentResult` are removed. No production code uses them, and their free-text output
doesn't fit structured handoffs. `BoundedAgent` keeps its name and becomes the only base class.

### 10. Command line

| Command | Purpose |
|---|---|
| `run "<idea>"` | Starts a run |
| `resume <run-id>` | Continues a paused or stopped run |
| `runs list` | Shows each run's status, step, attempts and usage |

- `ask` doesn't change, and doesn't write to the database.
- Logs follow ADR-0009: no ideas, prompts, paths, model output or exception text.

### 11. Protecting live data

**Privacy.** The database contains ideas and model output.

- `data/live/` is a private folder (permissions 700). It holds the database, SQLite's temporary journal
  files and a `locks/` folder.
- The database and lock files are created with permissions 600, before anything is written to them. SQLite
  gives its journal files the same permissions as the database.
- The orchestrator refuses to start if the folder is a symlink, belongs to someone else or is open to
  others. ADR-0009 has the same rule for `.workspaces/`.
- `data/` is already ignored by git.

**Separation from the demo.**

- Each database file carries a marker that says whether it is live or demo. It is checked with a read-only
  connection, before anything is written.
- The orchestrator accepts only a live database. Demo seeding, demo recreation and the repository's bulk
  deletion refuse one, whatever path is configured.
- The `web` package can't import `orchestration` or `run_store.py`. A test enforces this.

**Location.** Live runs stay on the developer's computer. The public server has no live database, and its
files are lost at every deploy or restart because it has no persistent disk.

**Viewing live runs in the local dashboard**

The dashboard shows simulated data by default. `agentic-sdlc-web --live` shows live runs instead, using the
existing pages and services.

| Rule | How it is enforced |
|---|---|
| Explicit opt-in | Only the `--live` flag turns it on. No environment variable or settings file can, and neither can starting the application directly with uvicorn |
| Localhost only | The server listens on `127.0.0.1`. It refuses to start if `HOST` says anything else |
| Refused on Render | It refuses to start if `RENDER` is set, which Render always does. The deployed start command has no `--live`, and its `HOST` would be refused too |
| No access through other websites | Requests must be addressed to `localhost` or `127.0.0.1`. Forwarded addresses from proxies are ignored, and browsers are told not to store the pages |
| Read-only data | Every connection uses SQLite's read-only mode, also at startup |
| No changes to live data | The startup code that creates and seeds the demo is never called. There are no routes that change data or run a workflow |
| The right file | Live mode opens only a database marked live, and demo mode refuses one. If there is no live database yet, it says so and stops |

One server shows one database, so simulated and live runs never share a page or a metric.

**What the pages show**

| Item | Live mode |
|---|---|
| Banner, badges and notes | "Live: actual executions on this computer" instead of the "Simulated" texts, which are fixed in the templates today |
| Cost | "Unknown", never $0.00. Averages and totals say "Unknown" too |
| Tokens | Measured usage, and the charge with its basis: "measured" or "conservative". Totals keep the two apart |
| New states | `paused` and `interrupted` get their own labels |
| Rework | Counts only attempts with the trigger `rework` |
| A `running` run | The time of its last change. Only `runs list` can tell whether it is still working |

There are no new pages, and the design doesn't change. Ideas and model output stay escaped plain text.

**After a crash during a save**, SQLite must first undo the unfinished change, which a read-only connection
can't do. The dashboard then shows a short message to run `runs list`. That command opens the database
normally, which lets SQLite repair it.

### 12. Retention

Live runs are kept until the user deletes the `data/live/` folder. Single runs can't be deleted in Stage 4.
Workspaces keep their 30-day limit.

## Alternatives considered

- **A workflow framework or graph engine.** Adds a dependency and hides the state handling that this
  project exists to teach. Two sequential steps don't need it.
- **Counting only reported usage.** Simpler, but a crash or timeout would count as free.
- **Discarding an answer that exceeds its estimate.** Wastes work that was already paid for.
- **Attaching usage to exceptions.** Works for our own errors, but not reliably for Ctrl+C. A ledger works for
  every ending.
- **Saving every request's reservation.** Gives a smaller charge after a crash, but adds a database write to
  each request and ties agents to storage.
- **An environment variable for live mode.** Easier to set by mistake, including on a server.
- **Live runs only on the command line.** Simpler, but it hides the real history that this stage creates.
- **Demo and live runs in one file.** Simpler, but real history would share a file that is routinely
  recreated.
- **A separate schema for live runs.** A cleaner split, but it duplicates models, queries and pages.
- **"Validate and save" as its own step.** This was the roadmap's first idea. It leaves a gap in which a
  paid answer can be lost.
- **Automatic retries.** More convenient, but they can spend money unseen. Reconsider in Stage 8.
- **Event sourcing**, where state is rebuilt from a log of events. More history than we need, and more
  code to understand.
- **Leases with heartbeats instead of a lock.** Needed for several computers, not for one.
- **A persistent disk on Render.** Costs extra, allows only one instance and ends zero-downtime deploys.
  The public site doesn't need live runs.

## Consequences

**Benefits**

- An interrupted run continues without repeating steps that are stored as completed.
- The stored run state and its artifacts always agree.
- Later stages can add steps without changing the engine.
- Every artifact can be traced to an attempt, a prompt version and a model.

**Costs and limits**

- Continuing a run needs a person.
- A crash inside a step loses that attempt's work, because checkpoints exist only between steps.
- Conservative charges can end a run that really used fewer tokens.
- The dashboard shows either simulated or live runs. Changing means restarting it.
- Live mode has no login. Anyone who can use this computer while it runs can read the pages.
- Changing the workflow version means that older unfinished runs can't be resumed.
- Data is as safe as the local disk. There is no backup.

## Verification

All tests run offline, with a fake model:

- every allowed and refused state change;
- a real process killed before and after each transaction, then resumed;
- two processes that try to resume the same run;
- no model request when a finished run is resumed;
- a failure at each point inside **Complete**, which must leave nothing half-saved;
- a commit that reports an error after it was saved, and one that was not saved;
- no model request and no workspace folder if **Start** isn't saved;
- each charging rule, including usage above the allowance;
- an observer that always fails, combined with a timeout, a refusal and Ctrl+C: the charge must be the same as
  with a working observer;
- a ledger that fails to reserve, after which no request may be sent;
- attempt and token limits at and just over their boundaries, including the minimum output tokens;
- every refused change to artifacts, links and finished records, through each unique key and the hidden row
  number, and every broken reference;
- a link without its child artifact, refused at commit and fully rolled back;
- a changed artifact, which must be detected and refused;
- file permissions, and the demo seeder and demo mode refusing a live database;
- live mode refused on Render, for any `HOST` except localhost, and for a demo database;
- live pages: a file that is byte-for-byte unchanged after every page is opened, unknown cost, both token
  bases, and no "Simulated" text;
- a workspace folder left by a killed process, removed by `resume`;
- planted text in ideas and errors, which must never reach the logs;
- the existing dashboard and `ask` tests, which must still pass.

One live run ends the stage. It is billed and needs separate approval.

## Decision summary

- **Problem:** real agent work leaves no history, can't be resumed and can lose a paid answer.
- **Chosen approach:** a sequential orchestrator that saves each step and its artifact in one SQLite
  transaction, and resumes only when a person asks.
- **Main limit:** the stored state is consistent, but a model request may run more than once across attempts,
  and a paid answer can still be lost before it is saved.
- **Key tradeoffs:** less convenience and no parallel work, in return for predictable cost, simple recovery
  and code that one person can understand.
- **Stage 4 will deliver:** a run that can be stopped, resumed without repeating finished steps, and traced
  to the exact requirements it produced.
