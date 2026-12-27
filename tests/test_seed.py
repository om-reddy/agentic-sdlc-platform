"""Tests for the deterministic synthetic demo data generator and seeding process."""

import sqlite3
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from agentic_sdlc.demo.seed import (
    DEFAULT_END,
    WINDOW,
    DemoData,
    generate_demo_data,
    main,
    prepare_database,
    reference_end,
    seed_database,
    summarize,
)
from agentic_sdlc.domain.models import (
    STAGE_ORDER,
    AttemptTrigger,
    ExecutionMode,
    RunStatus,
    Stage,
    StageStatus,
)
from agentic_sdlc.storage.repository import WorkflowRepository
from agentic_sdlc.storage.schema import (
    TABLES,
    DatabaseKind,
    UnsupportedDatabaseError,
    open_database,
)


@pytest.fixture(scope="module")
def demo() -> DemoData:
    return generate_demo_data()


def table_counts(conn: sqlite3.Connection) -> dict[str, int]:
    # Table names come from our own constant, not from input.
    return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in TABLES}


class TestGenerator:
    def test_same_seed_produces_identical_data(self, demo: DemoData) -> None:
        assert generate_demo_data() == demo

    def test_different_seed_produces_different_data(self, demo: DemoData) -> None:
        assert generate_demo_data(seed=7) != demo

    def test_run_count_is_within_the_agreed_range(self, demo: DemoData) -> None:
        assert 25 <= len(demo.runs) <= 40

    def test_runs_fall_within_the_30_day_window(self, demo: DemoData) -> None:
        for detail in demo.runs:
            assert DEFAULT_END - WINDOW <= detail.run.started_at <= DEFAULT_END
            for event in detail.events:
                assert event.occurred_at <= DEFAULT_END

    def test_every_record_is_marked_simulated(self, demo: DemoData) -> None:
        assert all(fr.execution_mode is ExecutionMode.SIMULATED for fr in demo.feature_requests)
        for detail in demo.runs:
            assert detail.run.execution_mode is ExecutionMode.SIMULATED
            assert all(c.execution_mode is ExecutionMode.SIMULATED for c in detail.children)

    def test_realistic_mix_of_outcomes(self, demo: DemoData) -> None:
        statuses = Counter(d.run.status for d in demo.runs)
        assert statuses[RunStatus.SUCCEEDED] > statuses[RunStatus.FAILED] > 0
        assert statuses[RunStatus.REJECTED] > 0
        assert statuses[RunStatus.RUNNING] == 1
        assert statuses[RunStatus.AWAITING_APPROVAL] == 1

    def test_some_runs_include_review_rework(self, demo: DemoData) -> None:
        reworked = [
            d
            for d in demo.runs
            if any(s.stage is Stage.CODING and s.attempt == 2 for s in d.stages)
        ]
        assert reworked
        for detail in reworked:
            first_review = next(s for s in detail.stages if s.stage is Stage.REVIEW)
            assert first_review.status is StageStatus.FAILED  # changes were requested

    def test_every_stage_appears_in_every_run(self, demo: DemoData) -> None:
        for detail in demo.runs:
            assert {s.stage for s in detail.stages} == set(STAGE_ORDER)

    def test_rejected_runs_have_a_rejection_decision(self, demo: DemoData) -> None:
        for detail in demo.runs:
            if detail.run.status is RunStatus.REJECTED:
                assert any(a.outcome == "rejected" for a in detail.approvals)

    def test_uses_all_fictional_acme_scenarios(self, demo: DemoData) -> None:
        used = {d.run.feature_request_id for d in demo.runs}
        assert used == {fr.id for fr in demo.feature_requests}
        assert len(used) == 8

    def test_rejects_too_few_runs(self) -> None:
        with pytest.raises(ValueError, match="at least"):
            generate_demo_data(run_count=3)


class TestSeeding:
    def test_stored_data_matches_generated_data(
        self, conn: sqlite3.Connection, repo: WorkflowRepository, demo: DemoData
    ) -> None:
        seed_database(conn)
        assert repo.count_runs() == len(demo.runs)
        for detail in demo.runs:
            assert repo.get_run_detail(detail.run.id) == detail

    def test_reseeding_does_not_duplicate_records(self, conn: sqlite3.Connection) -> None:
        first = seed_database(conn)
        counts = table_counts(conn)
        second = seed_database(conn)
        assert first == second
        assert table_counts(conn) == counts

    def test_summary_matches_database_counts(self, conn: sqlite3.Connection) -> None:
        summary = seed_database(conn)
        counts = table_counts(conn)
        assert counts == {
            "feature_requests": summary.feature_requests,
            "workflow_runs": summary.runs,
            "stage_executions": summary.stages,
            "agent_events": summary.events,
            "approval_decisions": summary.approvals,
            "artifacts": summary.artifacts,
            "artifact_links": 0,
        }

    def test_every_stored_row_is_simulated(self, conn: sqlite3.Connection) -> None:
        seed_database(conn)
        for table in set(TABLES) - {"artifact_links"}:  # links have no mode of their own
            modes = {r[0] for r in conn.execute(f"SELECT DISTINCT execution_mode FROM {table}")}
            assert modes == {"simulated"}, table

    def test_live_database_is_never_seeded(self, live_conn: sqlite3.Connection) -> None:
        with pytest.raises(UnsupportedDatabaseError, match="not a demo database"):
            seed_database(live_conn)
        assert not any(table_counts(live_conn).values())

    def test_command_line_refuses_a_live_database(self, tmp_path: Path) -> None:
        path = tmp_path / "runs.sqlite3"
        open_database(path, DatabaseKind.LIVE).close()
        before = path.read_bytes()
        with pytest.raises(UnsupportedDatabaseError, match="not a demo database"):
            main(["--db", str(path)])
        assert path.read_bytes() == before

    def test_repeated_attempts_are_marked_as_rework(self, demo: DemoData) -> None:
        kinds = Counter((s.attempt > 1, s.trigger_kind) for d in demo.runs for s in d.stages)
        assert set(kinds) == {(False, AttemptTrigger.FIRST), (True, AttemptTrigger.REWORK)}

    def test_summary_counts_are_consistent(self, demo: DemoData) -> None:
        summary = summarize(demo)
        assert summary.runs == len(demo.runs)
        assert summary.stages >= summary.runs * len(STAGE_ORDER)

    def test_command_line_seeds_a_database_file(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        db_path = tmp_path / "nested" / "demo.sqlite3"
        assert main(["--db", str(db_path)]) == 0
        assert db_path.exists()
        assert "SIMULATED" in capsys.readouterr().out


class TestReferenceDate:
    def test_reference_end_is_midnight_utc_of_the_date(self) -> None:
        end = reference_end(date(2026, 12, 15))
        assert end == datetime(2026, 12, 15, tzinfo=UTC)

    def test_same_reference_date_gives_identical_data(self) -> None:
        end = reference_end(date(2027, 1, 10))
        assert generate_demo_data(end=end) == generate_demo_data(end=end)

    def test_different_dates_shift_the_data_window(self) -> None:
        first = generate_demo_data(end=reference_end(date(2026, 12, 15)))
        later = generate_demo_data(end=reference_end(date(2026, 12, 16)))
        assert later.runs[0].run.started_at - first.runs[0].run.started_at == timedelta(days=1)

    def test_prepare_database_without_seeding_only_creates_the_schema(self, tmp_path: Path) -> None:
        path = tmp_path / "db.sqlite3"
        assert prepare_database(path, seed_demo=False, reference_date=date(2026, 12, 15)) is None
        conn = sqlite3.connect(path)
        try:
            assert table_counts(conn)["workflow_runs"] == 0
        finally:
            conn.close()
