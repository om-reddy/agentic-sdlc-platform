-- The version 1 schema exactly as older demo databases contain it. A test fixture: never edit.

CREATE TABLE feature_requests (
    id                  TEXT PRIMARY KEY,
    title               TEXT NOT NULL,
    summary             TEXT NOT NULL,
    requested_by        TEXT NOT NULL,
    priority            TEXT NOT NULL CHECK (priority IN ('low', 'medium', 'high')),
    execution_mode      TEXT NOT NULL CHECK (execution_mode IN ('simulated', 'live')),
    created_at          TEXT NOT NULL
);

CREATE TABLE workflow_runs (
    id                  TEXT PRIMARY KEY,
    feature_request_id  TEXT NOT NULL REFERENCES feature_requests (id),
    status              TEXT NOT NULL CHECK (status IN ('running', 'awaiting_approval', 'succeeded', 'failed', 'rejected')),
    execution_mode      TEXT NOT NULL CHECK (execution_mode IN ('simulated', 'live')),
    started_at          TEXT NOT NULL,
    finished_at         TEXT,
    input_tokens        INTEGER NOT NULL CHECK (input_tokens >= 0),
    output_tokens       INTEGER NOT NULL CHECK (output_tokens >= 0),
    estimated_cost_usd  REAL NOT NULL CHECK (estimated_cost_usd >= 0)
);

CREATE TABLE stage_executions (
    id                  TEXT PRIMARY KEY,
    run_id              TEXT NOT NULL REFERENCES workflow_runs (id) ON DELETE CASCADE,
    stage               TEXT NOT NULL CHECK (stage IN ('intake', 'requirements', 'design', 'coding', 'review', 'testing', 'release')),
    status              TEXT NOT NULL CHECK (status IN ('pending', 'running', 'succeeded', 'failed', 'skipped')),
    agent_role          TEXT NOT NULL CHECK (agent_role IN ('orchestrator', 'requirements_agent', 'architecture_agent', 'coding_agent', 'review_agent', 'test_agent')),
    execution_mode      TEXT NOT NULL CHECK (execution_mode IN ('simulated', 'live')),
    attempt             INTEGER NOT NULL CHECK (attempt >= 1),
    started_at          TEXT,
    finished_at         TEXT
);

CREATE TABLE agent_events (
    id                  TEXT PRIMARY KEY,
    run_id              TEXT NOT NULL REFERENCES workflow_runs (id) ON DELETE CASCADE,
    stage               TEXT NOT NULL CHECK (stage IN ('intake', 'requirements', 'design', 'coding', 'review', 'testing', 'release')),
    agent_role          TEXT NOT NULL CHECK (agent_role IN ('orchestrator', 'requirements_agent', 'architecture_agent', 'coding_agent', 'review_agent', 'test_agent')),
    event_type          TEXT NOT NULL CHECK (event_type IN ('started', 'tool_call', 'completed', 'failed', 'rework_requested', 'approval_requested')),
    message             TEXT NOT NULL,
    execution_mode      TEXT NOT NULL CHECK (execution_mode IN ('simulated', 'live')),
    occurred_at         TEXT NOT NULL,
    input_tokens        INTEGER NOT NULL CHECK (input_tokens >= 0),
    output_tokens       INTEGER NOT NULL CHECK (output_tokens >= 0),
    duration_ms         INTEGER CHECK (duration_ms >= 0)
);

CREATE TABLE approval_decisions (
    id                  TEXT PRIMARY KEY,
    run_id              TEXT NOT NULL REFERENCES workflow_runs (id) ON DELETE CASCADE,
    stage               TEXT NOT NULL CHECK (stage IN ('intake', 'requirements', 'design', 'coding', 'review', 'testing', 'release')),
    outcome             TEXT NOT NULL CHECK (outcome IN ('approved', 'rejected')),
    reviewer            TEXT NOT NULL,
    comment             TEXT NOT NULL,
    execution_mode      TEXT NOT NULL CHECK (execution_mode IN ('simulated', 'live')),
    decided_at          TEXT NOT NULL
);

CREATE TABLE artifacts (
    id                  TEXT PRIMARY KEY,
    run_id              TEXT NOT NULL REFERENCES workflow_runs (id) ON DELETE CASCADE,
    stage               TEXT NOT NULL CHECK (stage IN ('intake', 'requirements', 'design', 'coding', 'review', 'testing', 'release')),
    artifact_type       TEXT NOT NULL CHECK (artifact_type IN ('requirements', 'design', 'code_diff', 'review_report', 'test_report', 'release_notes')),
    title               TEXT NOT NULL,
    content             TEXT NOT NULL,
    execution_mode      TEXT NOT NULL CHECK (execution_mode IN ('simulated', 'live')),
    created_at          TEXT NOT NULL
);

CREATE INDEX idx_runs_started_at ON workflow_runs (started_at);

CREATE INDEX idx_runs_status ON workflow_runs (status);

CREATE INDEX idx_stages_run ON stage_executions (run_id);

CREATE INDEX idx_events_run ON agent_events (run_id, occurred_at);

CREATE INDEX idx_approvals_run ON approval_decisions (run_id);

CREATE INDEX idx_artifacts_run ON artifacts (run_id);
