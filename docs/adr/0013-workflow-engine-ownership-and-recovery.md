# ADR-0013: Workflow engine: ownership, compatibility and recovery

- **Status:** Accepted, with an [amendment](#amendment-2026-12-30-the-first-real-step)
- **Date:** 2026-12-30
- **Builds on:** [ADR-0011](0011-workflow-orchestration-and-run-state.md) and
  [ADR-0012](0012-run-store-connections-and-commit-reconciliation.md). It changes only the statements of
  ADR-0011 that are listed below.

| ADR-0011 | Changed to |
|---|---|
| Section 1: a step reports an error code and a failure kind | An error code, and whether the attempt's token limit was reached. The engine wouldn't act on a kind |
| Section 6: a damaged artifact makes an unfinished run `failed` | The same, but only for damage as defined in section 1 below. A run that merely doesn't fit is refused |

## Context

The run store saves each change safely, but it doesn't know the workflow or who owns an attempt. The engine
must decide which step comes next, prove that no other process works on the same run, and continue after a
crash without repeating finished work or hiding a cost.

## Decision

### 1. Damaged is not the same as incompatible

| Finding | Meaning | Effect |
|---|---|---|
| A wrong hash, or a completed step without its artifact | **Damaged:** the stored data contradicts itself | An unfinished run is marked as `failed`, permanently. A finished run is only reported |
| Another workflow version, order, agent, format, model, parent or number | **Incompatible:** the data doesn't fit this version of the code | Refused. Nothing is changed |

An incompatibility can be a mistake in our code, so it must not end a good run. If a run is both, it is
treated as incompatible.

**Recovery in two parts.** After a crash, an attempt is still marked as running:

1. **Only reading:** the complete run is checked, with that attempt still in place. A refusal here leaves the
   database unchanged.
2. **Writing:** only if the run fits, the attempt is stopped. Its usage is unknown, so it is charged at least
   its allowance. That is a real cost and not a refusal. Then damage is marked, or the next step starts.

### 2. One version always means one workflow

A run saves only the version of its workflow. A test pins a fingerprint for each version. It covers every
field of every step, and the complete schema of each output model. A change without a new version fails that
test. It can't notice a change in the code of a model's validators.

### 3. One lock for each run

- `run` and `resume` hold an operating-system lock (`flock`) from before the first change until the end. The
  system releases it when the process ends, even if it is killed.
- The lock files are in `locks/`, next to the database. So every path to the same database leads to the same
  lock. A database that is a symlink or has a second name (hard link) is refused, and so is a symlink as its
  folder.
- Both folders and the lock file must belong to the current user and be closed to others. Symlinks, pipes and
  files with several names are refused.
- Lock files are never deleted. Otherwise, two processes could hold a lock on two files of the same name.

**What this relies on:** macOS or Linux, and a folder on a local disk. A network drive or a folder that several
computers synchronize may not exclude the others. Access lists (ACLs) aren't checked. The user's own programs
could still move the folder or delete a lock file during a run.

### 4. One `RunStore` works with one file

It remembers the first file that it used, and refuses every other one for the rest of its life. Without this,
"no such attempt" in a replaced file would read as "never saved". If the file is replaced while the store
resolves an uncertain commit, the outcome stays uncertain.

### 5. The step contract

A step first **prepares** its work and is then **executed**.

- Preparing must send no paid request. So an attempt that was never executed is stopped with a charge of zero,
  by the process that holds the lock and chose the attempt's ID.
- After executing has begun, only the step's own usage report counts. If the report fails or isn't a valid one,
  the usage is unknown. It never becomes zero.
- The engine asks the step to clean up the attempt's workspace after every ending. A failed cleanup is reported
  and doesn't change the result.

### 6. Saving a result again never repeats the work

If saving a result is interrupted or uncertain, the engine sends exactly the same Complete once more: the same
text, IDs and usage. The store either confirms it or saves it. The step isn't executed again.

If the result still isn't confirmed, the error that ends the run carries the validated result, so that the
caller can show it to the user. The error's text and the log never contain it.

## Alternatives considered

- **Marking every unexpected state as damaged.** Simpler, but a mistake in a new version of our code could
  end all unfinished runs.
- **Saving the fingerprint with each run.** Would notice a forgotten version at runtime too, but needs a change
  to the database schema. The test notices it earlier.
- **A lock inside SQLite.** An open transaction would block every other reader and writer for the whole run.
- **A lock file with a process ID and a timeout.** A new process can get an old ID, and any timeout is either
  too short or too long.
- **Blocking Ctrl+C while saving.** Needs signal handlers for the whole process. Repeating the same save is
  simpler and also covers uncertain commits.

## Consequences

- Continuing a run needs the same workflow version. After a new version, unfinished older runs can't continue.
- A crash inside a step loses that step's work and charges its allowance.
- A new step needs a definition and a step object. The engine doesn't change.
- Work on one computer only. Several computers would need another kind of lock.
- The database schema doesn't change.

## Amendment, 2026-12-30: the first real step

Step 4.6 connected `RequirementsAgent` to the engine. The engine, the database schema and
`requirements-workflow/1` didn't change. These rules were added. The original text above stays as it was.

**Counting tokens** (adds to ADR-0009, section 7 of ADR-0011, and section 5 above)

| Topic | Rule |
|---|---|
| Settling | The usage replaces the reservation in one assignment. ADR-0011 has two steps, which could count tokens twice for a moment |
| Estimated input | A safety margin of 10% is added, for the budget check and for the reservation. The provider says that the difference is small, but not how small. The margin is our own choice |
| Usage that is missing, malformed or without any input | Unknown, never zero. The reservation stays, and the agent's run ends |
| Measured usage | Never capped, neither at the reservation nor at the allowance |
| A rejected request without usage, such as a rate limit | Charged its reservation, although it may not have been billed |

This is a budget of the application, not a bill. The charge can be too low if a request used more than its
reservation and its usage never arrived. No rule here can rule that out.

**Workspaces** (adds to section 5)

- The step creates the workspace when it executes, not when it prepares, with the ID that Start saved. It
  deletes it after the engine has saved the result.
- The workspace records that ID in an owner file. After a crash, `resume` deletes a folder only with this proof.
  A folder that already existed is refused and never deleted by the attempt.

**Where the idea is.** In the feature request's `summary`. The `title` is a short label. An artifact's title is
fixed text.

**Compatibility.** The prompt version and the model aren't part of the workflow version, because a completed
result stays valid when they change. Each attempt saves its own. A change of the output model does need a new
version, also if only a validator's code changes in a way that could refuse stored results.

**Known gap.** Ctrl+C between a step's return and the check of its result loses the result, and its usage is
still charged. Closing it means changing the engine, for a moment of microseconds. It is documented instead.
