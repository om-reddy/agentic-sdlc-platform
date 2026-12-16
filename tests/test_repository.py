"""Tests for database initialization and the repository layer."""

import sqlite3
from datetime import timedelta

import pytest

from agentic_sdlc.domain.models import ExecutionMode, RunStatus
from agentic_sdlc.storage.database import IN_MEMORY, connect
from agentic_sdlc.storage.repository import WorkflowRepository
from agentic_sdlc.storage.schema import SCHEMA_VERSION, TABLES, initialize_schema
from factories import T0, make_feature_request, make_run_detail


class TestSchema:
    def test_creates_all_tables(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        assert set(TABLES) <= {row["name"] for row in rows}

    def test_records_schema_version(self, conn: sqlite3.Connection) -> None:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION

    def test_initialization_is_repeatable(self, conn: sqlite3.Connection) -> None:
        initialize_schema(conn)  # second call must not fail or duplicate anything
        initialize_schema(conn)

    def test_unknown_schema_version_is_refused(self) -> None:
        connection = connect(IN_MEMORY)
        connection.execute("PRAGMA user_version = 99")
        with pytest.raises(RuntimeError, match="not supported"):
            initialize_schema(connection)
        connection.close()

    def test_foreign_keys_are_enforced(self, repo: WorkflowRepository) -> None:
        # The run's feature request was never stored, so the database must refuse the run.
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            repo.save_run(make_run_detail())

    def test_check_constraints_reject_invalid_values(self, conn: sqlite3.Connection) -> None:
        # Writing around the models still cannot store an invalid execution mode.
        with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
            conn.execute(
                "INSERT INTO feature_requests VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("fr_bad", "t", "s", "team", "high", "pretend", "2026-12-01T09:00:00Z"),
            )


class TestRepository:
    def test_feature_request_round_trip(self, repo: WorkflowRepository) -> None:
        feature_request = make_feature_request()
        repo.add_feature_request(feature_request)
        assert repo.get_feature_request("fr_test") == feature_request
        assert repo.list_feature_requests() == [feature_request]

    def test_run_detail_round_trip_preserves_every_record(self, repo: WorkflowRepository) -> None:
        detail = make_run_detail()
        repo.add_feature_request(detail.feature_request)
        repo.save_run(detail)
        assert repo.get_run_detail("run_test") == detail

    def test_missing_records_return_none(self, repo: WorkflowRepository) -> None:
        assert repo.get_feature_request("nope") is None
        assert repo.get_run("nope") is None
        assert repo.get_run_detail("nope") is None

    def test_failed_save_leaves_no_partial_data(self, repo: WorkflowRepository) -> None:
        first = make_run_detail("run_a")
        repo.add_feature_request(first.feature_request)
        repo.save_run(first)

        # The second run is valid except its artifact reuses the first run's artifact ID.
        # Artifacts are written last, so the run, stages, events and approval are already
        # inserted when the failure happens; all of them must be rolled back.
        second = make_run_detail("run_b", feature_request=first.feature_request)
        clashing_artifact = second.artifacts[0].model_copy(update={"id": first.artifacts[0].id})
        broken = second.model_copy(update={"artifacts": (clashing_artifact,)})
        with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
            repo.save_run(broken)

        assert repo.get_run("run_b") is None
        assert repo.count_runs() == 1
        assert repo.get_run_detail("run_a") == first

    def test_list_runs_newest_first_with_filters(self, repo: WorkflowRepository) -> None:
        live_fr = make_feature_request()
        sim_fr = make_feature_request(id="fr_sim", execution_mode=ExecutionMode.SIMULATED)
        repo.add_feature_request(live_fr)
        repo.add_feature_request(sim_fr)
        repo.save_run(make_run_detail("run_old", feature_request=live_fr, started_at=T0))
        repo.save_run(
            make_run_detail(
                "run_new",
                feature_request=sim_fr,
                mode=ExecutionMode.SIMULATED,
                started_at=T0 + timedelta(days=1),
            )
        )

        assert [r.id for r in repo.list_runs()] == ["run_new", "run_old"]
        assert [r.id for r in repo.list_runs(limit=1)] == ["run_new"]
        assert [r.id for r in repo.list_runs(execution_mode=ExecutionMode.LIVE)] == ["run_old"]
        assert repo.list_runs(status=RunStatus.FAILED) == []
        assert repo.count_runs() == 2
        assert repo.count_runs(execution_mode=ExecutionMode.SIMULATED) == 1

    def test_delete_by_mode_removes_runs_and_children_only_for_that_mode(
        self, repo: WorkflowRepository, conn: sqlite3.Connection
    ) -> None:
        live_fr = make_feature_request()
        sim_fr = make_feature_request(id="fr_sim", execution_mode=ExecutionMode.SIMULATED)
        repo.add_feature_request(live_fr)
        repo.add_feature_request(sim_fr)
        repo.save_run(make_run_detail("run_live", feature_request=live_fr))
        repo.save_run(
            make_run_detail("run_sim", feature_request=sim_fr, mode=ExecutionMode.SIMULATED)
        )

        assert repo.delete_by_execution_mode(ExecutionMode.SIMULATED) == 1

        assert repo.get_run("run_sim") is None
        assert repo.get_feature_request("fr_sim") is None
        assert repo.get_run_detail("run_live") is not None
        orphans = conn.execute(
            "SELECT COUNT(*) FROM agent_events WHERE run_id = 'run_sim'"
        ).fetchone()[0]
        assert orphans == 0  # child records were deleted with their run

    def test_replace_simulated_data_refuses_live_records(self, repo: WorkflowRepository) -> None:
        with pytest.raises(ValueError, match="only simulated"):
            repo.replace_simulated_data([make_feature_request()], [])
