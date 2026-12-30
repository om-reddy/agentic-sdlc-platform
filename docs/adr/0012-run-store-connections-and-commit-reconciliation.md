# ADR-0012: Run store connections, commit reconciliation and conservative charges

- **Status:** Accepted, with an [amendment](#amendment-2026-12-29-start-returns-an-attempt-only-after-its-own-commit)
- **Date:** 2026-12-27, amended 2026-12-29
- **Partly supersedes:** [ADR-0011](0011-workflow-orchestration-and-run-state.md), only the statements
  listed below. Everything else in it stays in force.

## Context

Planning the run store (Step 4.4) showed that three statements of ADR-0011 need to change:

| ADR-0011 | Statement | Problem |
|---|---|---|
| Section 1 | The command line creates the database connection and passes it in | After an uncertain commit, the connection can't be trusted. A new one is needed |
| Section 5 | The orchestrator finds out whether an uncertain commit was saved | It would have to repeat the exact rules of each transaction, which the run store already has |
| Section 7 | Without valid totals, the charge is the allowance, or the recorded usage if that is higher | Usage or open reservations that are still known would be ignored |

## Decision

### 1. One connection for each operation

The command line passes a `RunStore` to the orchestrator, not a connection. The store opens, checks and
closes one connection for each operation. It opens only a database that already exists.

### 2. The run store resolves uncertain commits

It opens a new connection, takes the write lock and compares the stored state with the operation:

| Stored state | Conclusion | Action |
|---|---|---|
| The complete expected effects, not only matching IDs | Saved | Return the current state and write nothing |
| Exactly the state before the operation | Certainly not saved | Try the same local transaction again, a few times |
| Anything else, or unreadable | Unresolved | Report it and write nothing |

- The orchestrator acts on the result. If it is unresolved, the command stops and sends nothing.
- Only the local transaction is ever tried again, never a step or a model request.
- A repeated Start never returns an attempt, so it can't be taken as permission to send requests.
- After an interruption such as Ctrl+C, the caller treats the outcome as unresolved.

**An interrupted or unresolved Start may be ended with a charge of zero only if both are true:**

1. The attempt belongs to the caller: this process chose its ID for this Start, and is still running.
2. The caller can prove that it sent no paid request for the attempt.

In every other case, such as a later `resume`, the usage and the reservations are reported as unknown. The
attempt is then charged at least its allowance.

### 3. Conservative charges keep everything that is known

Usage and open reservations are reported separately, because one can be known without the other. An open
reservation of 0 means "known to be none", which isn't the same as "unknown".

- In each of the four token categories, the higher of the stored and the reported usage counts.
- A report is **reliable** if both parts are known and no category is below its stored usage.

| Report | Charge | Basis |
|---|---|---|
| Reliable, no open reservation | The usage, even above the allowance | `measured` |
| Reliable, with open reservations | The usage plus the open reservations | `conservative` |
| Not reliable | The higher of the allowance and the known usage plus known open reservations | `conservative` |

**Open reservations don't survive the end of the process.** They exist only in memory while an attempt runs.
Progress records save measured usage, not reservations. After a crash, the reservations are therefore always
unknown, and the allowance, saved in Start, covers them. They are stored only when Complete or Stop
saves the attempt's end.

## Alternatives considered

- **One connection for the whole run.** Saves a few milliseconds per write, but an uncertain commit needs a
  new connection anyway.
- **Resolution in the orchestrator.** Keeps ADR-0011 unchanged, but spreads the rules of a transaction over
  two modules.
- **Always charging zero when no request was reported.** Wrong after a crash: a request may have been sent
  without leaving a record.
- **Saving open reservations with the progress records.** Could make the charge after a crash more exact, but
  adds a database write to each request. ADR-0011 rejected this, and the allowance covers the gap.

## Consequences

- The rules for uncertain commits have one place and one set of tests. The orchestrator needs no SQL.
- Every operation has the cost of opening and checking a connection.
- Some charges are higher than under ADR-0011, and none are lower. A run can reach its budget sooner.
- A process that dies just after Start costs the run the whole allowance, even if it sent nothing.
- A conservative charge is still an estimate, not a billing ceiling, as ADR-0011 explains.
- The database schema doesn't change.

## Amendment 2026-12-29: Start returns an attempt only after its own commit

**Problem.** The table in section 2 says that the complete expected effects prove "saved", and that the
current state is returned. For Start, that isn't enough. Two callers with equal input can create equal
records, if their clocks show the same time or were set back:

1. Call A's commit fails in an uncertain way, and nothing was saved.
2. Call B, with equal input, saves the attempt. B gets it, which is permission to send paid requests.
3. A looks again, finds exactly the record that it expected, and gets the same permission.

A test with a fixed clock reproduced this before the fix.

**Decision.** For Start, this rule replaces the first row of that table:

| Situation | Result of Start |
|---|---|
| SQLite confirmed this call's own commit | The attempt is returned |
| The attempt is found after an uncertain commit | Unresolved. No attempt is returned, whoever saved it |
| Exactly the state before the operation is found | Certainly not saved. The same transaction is tried again |
| The expected failed run is found, because a limit allowed no attempt | Returned. It permits nothing, so its author doesn't matter |

The table stays as it is for all other operations. They give no permission, so equal stored effects are
enough. They confirm the stored effects, not that the input was the same.

**What this guarantees.** Within one database file, one attempt is returned at most once.

**What it doesn't.** The store doesn't know which process owns an attempt. Without the run's process lock,
another process could stop an attempt that is still sending requests. Step 4.5 must hold that lock from
before Start until the attempt has ended, and use a new random attempt ID for each Start.

**Consequence.** In this rare case, an attempt can be saved that nobody may use. It keeps its allowance
reserved until it is stopped. Its charge then follows section 2. The schema doesn't change.
