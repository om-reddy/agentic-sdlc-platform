"""Tests for database initialization and the repository layer."""

import sqlite3
from datetime import UTC, date, datetime, timedelta, timezone, tzinfo

import pytest

from agentic_sdlc.domain.models import ExecutionMode, RunDetail, RunStatus
from agentic_sdlc.services.runs import RunFilters, load_runs_page
from agentic_sdlc.storage.database import IN_MEMORY, connect, utc_text
from agentic_sdlc.storage.repository import WorkflowRepository
from agentic_sdlc.storage.schema import SCHEMA_VERSION, TABLES, DatabaseKind, initialize_schema
from factories import (
    T0,
    make_feature_request,
    make_live_attempt,
    make_live_feature_request,
    make_live_run,
    make_run_detail,
)


class TestSchema:
    def test_creates_all_tables(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        assert set(TABLES) <= {row["name"] for row in rows}

    def test_records_schema_version(self, conn: sqlite3.Connection) -> None:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION

    def test_initialization_is_repeatable(self, conn: sqlite3.Connection) -> None:
        initialize_schema(
            conn, DatabaseKind.DEMO
        )  # second call must not fail or duplicate anything
        initialize_schema(conn, DatabaseKind.DEMO)

    def test_unknown_schema_version_is_refused(self) -> None:
        connection = connect(IN_MEMORY)
        connection.execute("PRAGMA user_version = 99")
        with pytest.raises(RuntimeError, match="not supported"):
            initialize_schema(connection, DatabaseKind.DEMO)
        connection.close()

    def test_foreign_keys_are_enforced(self, repo: WorkflowRepository) -> None:
        # The run's feature request was never stored, so the database must refuse the run.
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            repo.save_run(make_run_detail())

    def test_check_constraints_reject_invalid_values(self, conn: sqlite3.Connection) -> None:
        # Writing around the models still cannot store an invalid priority.
        with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
            conn.execute(
                "INSERT INTO feature_requests VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("fr_bad", "t", "s", "team", "urgent", "simulated", "2026-12-01T09:00:00Z"),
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
        with pytest.raises(sqlite3.IntegrityError, match="already exists"):
            repo.save_run(broken)

        assert repo.get_run("run_b") is None
        assert repo.count_runs() == 1
        assert repo.get_run_detail("run_a") == first

    def test_list_runs_newest_first_with_filters(self, repo: WorkflowRepository) -> None:
        first = make_run_detail("run_old", started_at=T0)
        repo.add_feature_request(first.feature_request)
        repo.save_run(first)
        repo.save_run(make_run_detail("run_new", started_at=T0 + timedelta(days=1)))

        assert [r.id for r in repo.list_runs()] == ["run_new", "run_old"]
        assert [r.id for r in repo.list_runs(limit=1)] == ["run_new"]
        assert repo.list_runs(execution_mode=ExecutionMode.LIVE) == []
        assert repo.list_runs(status=RunStatus.FAILED) == []
        assert repo.count_runs() == 2
        assert repo.count_runs(execution_mode=ExecutionMode.SIMULATED) == 2

    def test_delete_removes_runs_and_children(
        self, repo: WorkflowRepository, conn: sqlite3.Connection
    ) -> None:
        detail = make_run_detail()
        repo.add_feature_request(detail.feature_request)
        repo.save_run(detail)

        assert repo.delete_simulated_data() == 1

        for table in TABLES:  # child records are deleted with their run
            assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0


# Demo times are whole seconds without decimals. Live times will always have six decimals.
BOUND = datetime(2026, 12, 2, tzinfo=UTC)
BEFORE_THE_BOUND = ("2026-12-01T23:59:59Z", "2026-12-01T23:59:59.999999Z")
AT_THE_BOUND = ("2026-12-02T00:00:00Z", "2026-12-02T00:00:00.000000Z")
AFTER_THE_BOUND = ("2026-12-02T00:00:00.000001Z", "2026-12-02T00:00:01Z")


class TestUtcText:
    def test_there_are_always_six_decimals(self) -> None:
        assert utc_text(BOUND) == "2026-12-02T00:00:00.000000Z"
        assert utc_text(BOUND + timedelta(milliseconds=500)) == "2026-12-02T00:00:00.500000Z"

    def test_text_order_is_time_order(self) -> None:
        steps = [timedelta(microseconds=n) for n in (-1, 0, 1, 10, 500_000, 999_999, 1_000_000)]
        texts = [utc_text(BOUND + step) for step in steps]
        assert texts == sorted(texts)

    def test_other_time_zones_are_converted(self) -> None:
        elsewhere = BOUND.astimezone(timezone(timedelta(hours=-8)))
        assert utc_text(elsewhere) == utc_text(BOUND)

    def test_a_time_without_a_zone_is_refused(self) -> None:
        with pytest.raises(ValueError, match="timezone-aware"):
            utc_text(datetime(2026, 12, 2))

    def test_a_zone_that_does_not_know_its_offset_is_refused(self) -> None:
        class UnknownOffset(tzinfo):
            def utcoffset(self, when: datetime | None) -> None:
                return None

            def dst(self, when: datetime | None) -> None:
                return None

            def tzname(self, when: datetime | None) -> str:
                return "unknown"

        with pytest.raises(ValueError, match="timezone-aware"):
            utc_text(datetime(2026, 12, 2, tzinfo=UnknownOffset()))


class TestDateFilterWithBothTimeFormats:
    """Times are compared as text, so a bound must sort correctly against both formats."""

    @pytest.fixture
    def mixed(self, repo: WorkflowRepository, conn: sqlite3.Connection) -> WorkflowRepository:
        """One run for each stored time above. The run's ID is that time."""
        repo.add_feature_request(make_feature_request())
        for text in (*BEFORE_THE_BOUND, *AT_THE_BOUND, *AFTER_THE_BOUND):
            repo.save_run(make_run_detail(text, started_at=BOUND))
            conn.execute("UPDATE workflow_runs SET started_at = ? WHERE id = ?", (text, text))
        conn.commit()
        return repo

    def test_from_includes_a_run_exactly_at_the_bound(self, mixed: WorkflowRepository) -> None:
        found = {run.id for run in mixed.list_runs(started_from=BOUND)}
        assert found == {*AT_THE_BOUND, *AFTER_THE_BOUND}
        assert mixed.count_runs(started_from=BOUND) == 4

    def test_before_excludes_a_run_exactly_at_the_bound(self, mixed: WorkflowRepository) -> None:
        found = {run.id for run in mixed.list_runs(started_before=BOUND)}
        assert found == set(BEFORE_THE_BOUND)
        assert mixed.count_runs(started_before=BOUND) == 2

    def test_a_bound_in_another_time_zone_is_the_same_moment(
        self, mixed: WorkflowRepository
    ) -> None:
        elsewhere = BOUND.astimezone(timezone(timedelta(hours=5, minutes=30)))
        assert mixed.count_runs(started_from=elsewhere) == 4
        assert mixed.count_runs(started_before=elsewhere) == 2

    @pytest.mark.parametrize("bound", ["started_from", "started_before"])
    def test_a_bound_with_a_fraction_of_a_second_is_refused(
        self, mixed: WorkflowRepository, bound: str
    ) -> None:
        # "00:00:00Z" sorts after "00:00:00.500000Z", so the result would be wrong.
        fraction = {bound: BOUND + timedelta(milliseconds=500)}
        with pytest.raises(ValueError, match="whole seconds"):
            mixed.list_runs(**fraction)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="whole seconds"):
            mixed.count_runs(**fraction)  # type: ignore[arg-type]

    @pytest.mark.parametrize("text", AT_THE_BOUND)
    def test_a_run_at_midnight_belongs_only_to_the_day_that_begins(
        self, live_conn: sqlite3.Connection, text: str
    ) -> None:
        # The whole path of the runs page, with a live run.
        for table, record, changes in (
            ("feature_requests", make_live_feature_request(), {}),
            ("workflow_runs", make_live_run(), {"started_at": text}),
        ):
            row = {**record.model_dump(mode="json"), **changes}
            marks = ", ".join("?" for _ in row)
            live_conn.execute(
                f"INSERT INTO {table} ({', '.join(row)}) VALUES ({marks})", tuple(row.values())
            )
        repo = WorkflowRepository(live_conn)
        totals = [
            load_runs_page(repo, RunFilters(date_from=day, date_to=day)).total
            for day in (date(2026, 12, 1), date(2026, 12, 2), date(2026, 12, 3))
        ]
        assert totals == [0, 1, 0]


class TestLiveRecordsAreNotWrittenHere:
    def test_live_records_are_refused(self, repo: WorkflowRepository) -> None:
        live_request = make_live_feature_request()
        live_run = RunDetail(run=make_live_run(), feature_request=live_request)
        for write in (
            lambda: repo.add_feature_request(live_request),
            lambda: repo.save_run(live_run),
            lambda: repo.replace_simulated_data([live_request], []),
            lambda: repo.replace_simulated_data([], [live_run]),
        ):
            with pytest.raises(ValueError, match="only simulated records"):
                write()

    def test_live_database_is_refused(self, live_conn: sqlite3.Connection) -> None:
        repo = WorkflowRepository(live_conn)
        for write in (
            repo.delete_simulated_data,
            lambda: repo.replace_simulated_data([], []),
            lambda: repo.add_feature_request(make_feature_request()),
        ):
            with pytest.raises(ValueError, match="only to a demo database"):
                write()

    def test_live_records_can_be_read(self, live_conn: sqlite3.Connection) -> None:
        # What the run store will write in Step 4.4, written here with plain SQL.
        run, attempt = make_live_run(), make_live_attempt()
        for table, record in (
            ("feature_requests", make_live_feature_request()),
            ("workflow_runs", run),
            ("stage_executions", attempt),
        ):
            row = record.model_dump(mode="json")
            marks = ", ".join("?" for _ in row)
            live_conn.execute(
                f"INSERT INTO {table} ({', '.join(row)}) VALUES ({marks})", tuple(row.values())
            )
        detail = WorkflowRepository(live_conn).get_run_detail(run.id)
        assert detail is not None
        assert (detail.run, detail.stages) == (run, (attempt,))
