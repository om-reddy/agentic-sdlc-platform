"""SQLite schema for workflow runs and their related records.

Design notes:
- Column names match the domain model field names exactly, so a row converts to a model
  with no mapping code.
- CHECK constraints repeat the enum rules inside the database: a second line of defence if
  data is ever written without going through the models.
- Timestamps are stored as ISO 8601 text in UTC, which sorts correctly as text.
- Child records are deleted automatically with their run (``ON DELETE CASCADE``). A feature
  request cannot be deleted while runs still refer to it.
"""

import sqlite3
from enum import StrEnum

from agentic_sdlc.domain.models import (
    AgentRole,
    ApprovalOutcome,
    ArtifactType,
    EventType,
    ExecutionMode,
    Priority,
    RunStatus,
    Stage,
    StageStatus,
)

SCHEMA_VERSION = 1
"""Stored in SQLite's ``user_version``; increase it when the schema changes."""


def _one_of(column: str, enum_type: type[StrEnum]) -> str:
    # Builds e.g. "CHECK (status IN ('running', 'failed'))". The values come from our own enum
    # definitions, never from user input, so building this SQL text is safe.
    values = ", ".join(f"'{member.value}'" for member in enum_type)
    return f"CHECK ({column} IN ({values}))"


_MODE = _one_of("execution_mode", ExecutionMode)
_STAGE = _one_of("stage", Stage)
_ROLE = _one_of("agent_role", AgentRole)

SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS feature_requests (
    id                  TEXT PRIMARY KEY,
    title               TEXT NOT NULL,
    summary             TEXT NOT NULL,
    requested_by        TEXT NOT NULL,
    priority            TEXT NOT NULL {_one_of("priority", Priority)},
    execution_mode      TEXT NOT NULL {_MODE},
    created_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS workflow_runs (
    id                  TEXT PRIMARY KEY,
    feature_request_id  TEXT NOT NULL REFERENCES feature_requests (id),
    status              TEXT NOT NULL {_one_of("status", RunStatus)},
    execution_mode      TEXT NOT NULL {_MODE},
    started_at          TEXT NOT NULL,
    finished_at         TEXT,
    input_tokens        INTEGER NOT NULL CHECK (input_tokens >= 0),
    output_tokens       INTEGER NOT NULL CHECK (output_tokens >= 0),
    estimated_cost_usd  REAL NOT NULL CHECK (estimated_cost_usd >= 0)
);

CREATE TABLE IF NOT EXISTS stage_executions (
    id                  TEXT PRIMARY KEY,
    run_id              TEXT NOT NULL REFERENCES workflow_runs (id) ON DELETE CASCADE,
    stage               TEXT NOT NULL {_STAGE},
    status              TEXT NOT NULL {_one_of("status", StageStatus)},
    agent_role          TEXT NOT NULL {_ROLE},
    execution_mode      TEXT NOT NULL {_MODE},
    attempt             INTEGER NOT NULL CHECK (attempt >= 1),
    started_at          TEXT,
    finished_at         TEXT
);

CREATE TABLE IF NOT EXISTS agent_events (
    id                  TEXT PRIMARY KEY,
    run_id              TEXT NOT NULL REFERENCES workflow_runs (id) ON DELETE CASCADE,
    stage               TEXT NOT NULL {_STAGE},
    agent_role          TEXT NOT NULL {_ROLE},
    event_type          TEXT NOT NULL {_one_of("event_type", EventType)},
    message             TEXT NOT NULL,
    execution_mode      TEXT NOT NULL {_MODE},
    occurred_at         TEXT NOT NULL,
    input_tokens        INTEGER NOT NULL CHECK (input_tokens >= 0),
    output_tokens       INTEGER NOT NULL CHECK (output_tokens >= 0),
    duration_ms         INTEGER CHECK (duration_ms >= 0)
);

CREATE TABLE IF NOT EXISTS approval_decisions (
    id                  TEXT PRIMARY KEY,
    run_id              TEXT NOT NULL REFERENCES workflow_runs (id) ON DELETE CASCADE,
    stage               TEXT NOT NULL {_STAGE},
    outcome             TEXT NOT NULL {_one_of("outcome", ApprovalOutcome)},
    reviewer            TEXT NOT NULL,
    comment             TEXT NOT NULL,
    execution_mode      TEXT NOT NULL {_MODE},
    decided_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS artifacts (
    id                  TEXT PRIMARY KEY,
    run_id              TEXT NOT NULL REFERENCES workflow_runs (id) ON DELETE CASCADE,
    stage               TEXT NOT NULL {_STAGE},
    artifact_type       TEXT NOT NULL {_one_of("artifact_type", ArtifactType)},
    title               TEXT NOT NULL,
    content             TEXT NOT NULL,
    execution_mode      TEXT NOT NULL {_MODE},
    created_at          TEXT NOT NULL
);

-- Indexes for the dashboard's most common lookups.
CREATE INDEX IF NOT EXISTS idx_runs_started_at ON workflow_runs (started_at);
CREATE INDEX IF NOT EXISTS idx_runs_status ON workflow_runs (status);
CREATE INDEX IF NOT EXISTS idx_stages_run ON stage_executions (run_id);
CREATE INDEX IF NOT EXISTS idx_events_run ON agent_events (run_id, occurred_at);
CREATE INDEX IF NOT EXISTS idx_approvals_run ON approval_decisions (run_id);
CREATE INDEX IF NOT EXISTS idx_artifacts_run ON artifacts (run_id);
"""

TABLES: tuple[str, ...] = (
    "feature_requests",
    "workflow_runs",
    "stage_executions",
    "agent_events",
    "approval_decisions",
    "artifacts",
)


def initialize_schema(conn: sqlite3.Connection) -> None:
    """Create all tables and indexes if they do not exist. Safe to call repeatedly."""
    current_version = conn.execute("PRAGMA user_version").fetchone()[0]
    if current_version not in (0, SCHEMA_VERSION):
        raise RuntimeError(
            f"database schema version {current_version} is not supported "
            f"(expected {SCHEMA_VERSION}); recreate the database"
        )
    conn.executescript(SCHEMA_SQL)
    # PRAGMA statements cannot take query parameters; SCHEMA_VERSION is our own integer constant.
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    conn.commit()
