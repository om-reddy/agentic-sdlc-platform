"""Repository: the only place that reads and writes workflow data with SQL.

Security: every value is passed as a query parameter (the ``?`` placeholders), never
formatted into SQL text, which prevents SQL injection. Table and column names in SQL text
come only from this module's constants and the domain models' field names.

Transactions: each public write method is atomic. ``with self._conn:`` commits when the
block succeeds and rolls everything back if any statement fails.

Live records: this class can read them, but writes only simulated records, and only to a demo
database. Changes to live runs belong to the run store (ADR-0011), so there is one place that
applies their rules.
"""

import sqlite3
from collections.abc import Sequence
from datetime import datetime

from pydantic import BaseModel

from agentic_sdlc.domain.models import (
    STAGE_ORDER,
    AgentEvent,
    AgentRole,
    ApprovalDecision,
    Artifact,
    ArtifactType,
    ExecutionMode,
    FeatureRequest,
    RunDetail,
    RunStatus,
    Stage,
    StageExecution,
    StageStatus,
    WorkflowRun,
)
from agentic_sdlc.storage.database import utc_text
from agentic_sdlc.storage.schema import DatabaseKind, database_kind


def _placeholders(values: Sequence[object]) -> str:
    """``?, ?, ?`` for an ``IN (...)`` list: one parameter placeholder per value."""
    return ", ".join("?" for _ in values)


def _time_bound(value: datetime) -> str:
    """A date filter's bound as text that compares correctly with both stored formats.

    Demo times are whole seconds without decimals, and live times always have six decimals. At the
    bound itself, ``00Z`` sorts after ``00.000000Z``, because "Z" comes after "." in text order.
    So both formats are included by ``>=`` and excluded by ``<``, as they should be. The
    bound ``00Z`` would get this wrong for live times.

    This works only for whole seconds: ``00Z`` also sorts after ``00.500000Z``, which is later.
    """
    if value.microsecond:
        raise ValueError("a time filter must be in whole seconds")
    return utc_text(value)


class WorkflowRepository:
    """Create and retrieve workflow runs, feature requests and their related records."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    # ----- Writes -------------------------------------------------------------------------

    def add_feature_request(self, feature_request: FeatureRequest) -> None:
        """Store a new simulated feature request."""
        self._require_demo(feature_request.execution_mode)
        with self._conn:
            self._insert("feature_requests", feature_request)

    def save_run(self, detail: RunDetail) -> None:
        """Store a simulated run and all of its related records in one transaction.

        The run's feature request must already be stored (enforced by a foreign key).
        """
        self._require_demo(detail.run.execution_mode)
        with self._conn:
            self._insert_run_detail(detail)

    def replace_simulated_data(
        self, feature_requests: Sequence[FeatureRequest], runs: Sequence[RunDetail]
    ) -> None:
        """Atomically replace all simulated records of a demo database.

        Deleting the old simulated data first is what makes seeding repeatable without
        creating duplicates. If anything fails, the database is left exactly as it was.
        """
        self._require_demo(
            *(fr.execution_mode for fr in feature_requests), *(d.run.execution_mode for d in runs)
        )
        with self._conn:
            self._delete_simulated()
            for feature_request in feature_requests:
                self._insert("feature_requests", feature_request)
            for detail in runs:
                self._insert_run_detail(detail)

    def delete_simulated_data(self) -> int:
        """Delete all simulated runs (with their records) and feature requests.

        Returns the number of runs deleted.
        """
        self._require_demo()
        with self._conn:
            return self._delete_simulated()

    # ----- Reads --------------------------------------------------------------------------

    def get_feature_request(self, feature_request_id: str) -> FeatureRequest | None:
        """Return one feature request, or None if it does not exist."""
        return self._fetch_one(
            FeatureRequest, "SELECT * FROM feature_requests WHERE id = ?", (feature_request_id,)
        )

    def list_feature_requests(self) -> list[FeatureRequest]:
        """Return all feature requests, oldest first."""
        return self._fetch_all(
            FeatureRequest, "SELECT * FROM feature_requests ORDER BY created_at, id"
        )

    def get_run(self, run_id: str) -> WorkflowRun | None:
        """Return one run without its related records, or None if it does not exist."""
        return self._fetch_one(WorkflowRun, "SELECT * FROM workflow_runs WHERE id = ?", (run_id,))

    def list_runs(
        self,
        *,
        status: RunStatus | None = None,
        execution_mode: ExecutionMode | None = None,
        started_from: datetime | None = None,
        started_before: datetime | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[WorkflowRun]:
        """Return runs, newest first, optionally filtered and paginated.

        ``started_from`` is inclusive and ``started_before`` is exclusive, so consecutive
        date ranges never overlap. Both must be timezone-aware and in whole seconds.
        """
        where, params = self._run_filters(status, execution_mode, started_from, started_before)
        sql = f"SELECT * FROM workflow_runs{where} ORDER BY started_at DESC, id DESC"
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params += [limit, offset]
        return self._fetch_all(WorkflowRun, sql, params)

    def count_runs(
        self,
        *,
        status: RunStatus | None = None,
        execution_mode: ExecutionMode | None = None,
        started_from: datetime | None = None,
        started_before: datetime | None = None,
    ) -> int:
        """Return the number of runs matching the same filters as ``list_runs``."""
        where, params = self._run_filters(status, execution_mode, started_from, started_before)
        row = self._conn.execute(f"SELECT COUNT(*) FROM workflow_runs{where}", params).fetchone()
        return int(row[0])

    def list_stage_executions(self) -> list[StageExecution]:
        """Return every stage execution of every run (used for workflow-wide metrics)."""
        return self._fetch_all(
            StageExecution, "SELECT * FROM stage_executions ORDER BY run_id, started_at, id"
        )

    def list_approvals(self) -> list[ApprovalDecision]:
        """Return every approval decision, oldest first."""
        return self._fetch_all(
            ApprovalDecision, "SELECT * FROM approval_decisions ORDER BY decided_at, id"
        )

    def list_executions(
        self,
        *,
        agent_role: AgentRole | None = None,
        status: StageStatus | None = None,
        stage: Stage | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[StageExecution]:
        """Return stage executions that actually started, newest first, optionally filtered.

        Stages that never started (pending or skipped) are not executions, so they are left
        out; ``list_stage_executions`` returns those too.
        """
        where, params = self._execution_filters(agent_role, status, stage)
        sql = f"SELECT * FROM stage_executions{where} ORDER BY started_at DESC, id DESC"
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params += [limit, offset]
        return self._fetch_all(StageExecution, sql, params)

    def count_executions(
        self,
        *,
        agent_role: AgentRole | None = None,
        status: StageStatus | None = None,
        stage: Stage | None = None,
    ) -> int:
        """Return the number of executions matching the same filters as ``list_executions``."""
        where, params = self._execution_filters(agent_role, status, stage)
        row = self._conn.execute(f"SELECT COUNT(*) FROM stage_executions{where}", params)
        return int(row.fetchone()[0])

    def list_agent_events(
        self, *, run_ids: Sequence[str] | None = None, agent_role: AgentRole | None = None
    ) -> list[AgentEvent]:
        """Return agent events in time order, optionally only for some runs or one agent."""
        clauses: list[str] = []
        params: list[object] = []
        if run_ids is not None:
            if not run_ids:
                return []
            clauses.append(f"run_id IN ({_placeholders(run_ids)})")
            params += list(run_ids)
        if agent_role is not None:
            clauses.append("agent_role = ?")
            params.append(agent_role.value)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        return self._fetch_all(
            AgentEvent, f"SELECT * FROM agent_events{where} ORDER BY occurred_at, id", params
        )

    def run_feature_titles(self, run_ids: Sequence[str]) -> dict[str, str]:
        """Map each given run ID to its feature request's title (unknown IDs are left out)."""
        if not run_ids:
            return {}
        rows = self._conn.execute(
            "SELECT r.id, f.title FROM workflow_runs AS r "
            "JOIN feature_requests AS f ON f.id = r.feature_request_id "
            f"WHERE r.id IN ({_placeholders(run_ids)})",
            list(run_ids),
        ).fetchall()
        return {row["id"]: row["title"] for row in rows}

    def get_artifact(self, artifact_id: str) -> Artifact | None:
        """Return one artifact, or None if it does not exist."""
        return self._fetch_one(Artifact, "SELECT * FROM artifacts WHERE id = ?", (artifact_id,))

    def list_artifacts(
        self,
        *,
        artifact_type: ArtifactType | None = None,
        run_id: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[Artifact]:
        """Return artifacts, newest first, optionally filtered by type and run."""
        where, params = self._artifact_filters(artifact_type, run_id)
        sql = f"SELECT * FROM artifacts{where} ORDER BY created_at DESC, id DESC"
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params += [limit, offset]
        return self._fetch_all(Artifact, sql, params)

    def count_artifacts(
        self, *, artifact_type: ArtifactType | None = None, run_id: str | None = None
    ) -> int:
        """Return the number of artifacts matching the same filters as ``list_artifacts``."""
        where, params = self._artifact_filters(artifact_type, run_id)
        row = self._conn.execute(f"SELECT COUNT(*) FROM artifacts{where}", params).fetchone()
        return int(row[0])

    def get_run_detail(self, run_id: str) -> RunDetail | None:
        """Return a run with its feature request and all related records, or None."""
        run = self.get_run(run_id)
        if run is None:
            return None
        feature_request = self.get_feature_request(run.feature_request_id)
        if feature_request is None:  # cannot happen while foreign keys are enforced
            raise RuntimeError(f"run {run_id} refers to a missing feature request")

        stages = self._fetch_all(
            StageExecution, "SELECT * FROM stage_executions WHERE run_id = ?", (run_id,)
        )
        # Executed stages in the order they started (so rework attempts appear where they
        # happened), followed by stages that never started, in workflow order.
        stages.sort(
            key=lambda s: (
                s.started_at is None,
                s.started_at.timestamp() if s.started_at else 0.0,
                STAGE_ORDER.index(s.stage),
                s.attempt,
            )
        )
        return RunDetail(
            run=run,
            feature_request=feature_request,
            stages=tuple(stages),
            events=tuple(
                self._fetch_all(
                    AgentEvent,
                    "SELECT * FROM agent_events WHERE run_id = ? ORDER BY occurred_at, id",
                    (run_id,),
                )
            ),
            approvals=tuple(
                self._fetch_all(
                    ApprovalDecision,
                    "SELECT * FROM approval_decisions WHERE run_id = ? ORDER BY decided_at, id",
                    (run_id,),
                )
            ),
            artifacts=tuple(
                self._fetch_all(
                    Artifact,
                    "SELECT * FROM artifacts WHERE run_id = ? ORDER BY created_at, id",
                    (run_id,),
                )
            ),
        )

    # ----- Internal helpers (no commits; callers own the transaction) ---------------------

    def _require_demo(self, *modes: ExecutionMode) -> None:
        """Refuse to write anything but simulated records to a demo database."""
        if any(mode is not ExecutionMode.SIMULATED for mode in modes):
            raise ValueError("WorkflowRepository writes only simulated records")
        if database_kind(self._conn) is not DatabaseKind.DEMO:
            raise ValueError("WorkflowRepository writes only to a demo database")

    def _insert(self, table: str, record: BaseModel) -> None:
        # mode="json" converts enums to their text values and datetimes to ISO 8601 text.
        row = record.model_dump(mode="json")
        columns = ", ".join(row)
        placeholders = ", ".join("?" for _ in row)
        self._conn.execute(
            f"INSERT INTO {table} ({columns}) VALUES ({placeholders})", tuple(row.values())
        )

    def _insert_run_detail(self, detail: RunDetail) -> None:
        self._insert("workflow_runs", detail.run)
        for stage in detail.stages:
            self._insert("stage_executions", stage)
        for event in detail.events:
            self._insert("agent_events", event)
        for approval in detail.approvals:
            self._insert("approval_decisions", approval)
        for artifact in detail.artifacts:
            self._insert("artifacts", artifact)

    @staticmethod
    def _run_filters(
        status: RunStatus | None,
        execution_mode: ExecutionMode | None,
        started_from: datetime | None,
        started_before: datetime | None,
    ) -> tuple[str, list[object]]:
        """Build the WHERE clause shared by ``list_runs`` and ``count_runs``."""
        clauses: list[str] = []
        params: list[object] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        if execution_mode is not None:
            clauses.append("execution_mode = ?")
            params.append(execution_mode.value)
        if started_from is not None:
            clauses.append("started_at >= ?")
            params.append(_time_bound(started_from))
        if started_before is not None:
            clauses.append("started_at < ?")
            params.append(_time_bound(started_before))
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        return where, params

    @staticmethod
    def _execution_filters(
        agent_role: AgentRole | None, status: StageStatus | None, stage: Stage | None
    ) -> tuple[str, list[object]]:
        """WHERE clause shared by ``list_executions`` and ``count_executions``."""
        clauses = ["started_at IS NOT NULL"]
        params: list[object] = []
        for column, value in (("agent_role", agent_role), ("status", status), ("stage", stage)):
            if value is not None:
                clauses.append(f"{column} = ?")
                params.append(value.value)
        return f" WHERE {' AND '.join(clauses)}", params

    @staticmethod
    def _artifact_filters(
        artifact_type: ArtifactType | None, run_id: str | None
    ) -> tuple[str, list[object]]:
        """WHERE clause shared by ``list_artifacts`` and ``count_artifacts``."""
        clauses: list[str] = []
        params: list[object] = []
        if artifact_type is not None:
            clauses.append("artifact_type = ?")
            params.append(artifact_type.value)
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        return (f" WHERE {' AND '.join(clauses)}" if clauses else ""), params

    def _delete_simulated(self) -> int:
        # Deleting runs also deletes their child records (ON DELETE CASCADE).
        deleted = self._conn.execute(
            "DELETE FROM workflow_runs WHERE execution_mode = 'simulated'"
        ).rowcount
        self._conn.execute("DELETE FROM feature_requests WHERE execution_mode = 'simulated'")
        return deleted

    def _fetch_one[M: BaseModel](
        self, model: type[M], sql: str, params: Sequence[object] = ()
    ) -> M | None:
        row = self._conn.execute(sql, params).fetchone()
        # dict(row) maps column names to values (sqlite3.Row supports the mapping protocol).
        return None if row is None else model.model_validate(dict(row))

    def _fetch_all[M: BaseModel](
        self, model: type[M], sql: str, params: Sequence[object] = ()
    ) -> list[M]:
        rows = self._conn.execute(sql, params).fetchall()
        return [model.model_validate(dict(row)) for row in rows]
