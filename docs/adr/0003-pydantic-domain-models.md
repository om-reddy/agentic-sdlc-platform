# ADR-0003: Pydantic domain models shared by simulated and live runs

- **Status:** Accepted
- **Date:** 2026-12-15

## Context

The dashboard is being built before the live agents (see ADR-0006). If demo data used its
own structures, the dashboard would later need to be rewritten for real runs, and the demo
would not prove anything about the real data model. Data also crosses several boundaries
(database, services, templates, and later LLM output), and each crossing should be
validated.

## Decision

- Model the workflow as immutable Pydantic models in `domain/models.py`: `FeatureRequest`,
  `WorkflowRun`, `StageExecution`, `AgentEvent`, `ApprovalDecision`, `Artifact`, and the
  aggregate `RunDetail`.
- Models are `frozen` and reject unknown fields (`extra="forbid"`). Timestamps must be
  timezone-aware and are normalized to UTC. Statuses, stages, agent roles, event and
  artifact types are string enums.
- **Every record carries `execution_mode`** (`simulated` or `live`). Simulated and live runs
  use the same models, the same tables and the same queries; this field is the only
  difference.
- Model validators enforce consistency rules, for example that a finished run has a finish
  time and that all records in a `RunDetail` belong to the same run and execution mode.

## Alternatives considered

- **Separate demo fixtures or JSON files rendered directly by the pages.** Faster to start,
  but the real data path would remain untested.
- **Dataclasses.** Lighter, but without built-in validation and parsing.
- **A separate `is_demo` database.** Keeps data apart, but duplicates the schema and still
  needs a marker on each record when shown together.

## Consequences

- The dashboard, services and tests already exercise the data model that live runs will use.
- Any single record can be identified as simulated or live; the seed replaces only
  simulated records and never touches live ones.
- Invalid data fails at the boundary where it enters, with a clear validation error.
- Schema changes require updating the models, the SQL schema and the schema version
  together.
