"""Tests for creating and reading live runs with the run store."""

import sqlite3
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from agentic_sdlc.domain.models import (
    AgentRole,
    AttemptTrigger,
    ChargeBasis,
    ExecutionMode,
    RunStatus,
    Stage,
    StageStatus,
)
from agentic_sdlc.storage import run_store
from agentic_sdlc.storage.database import (
    IntegritySettingError,
    connect,
    require_durable_writes,
    verify_durable_writes,
    verify_integrity_settings,
)
from agentic_sdlc.storage.run_store import (
    NotSavedError,
    RunStore,
    StateConflictError,
    StoredDataError,
)
from agentic_sdlc.storage.schema import (
    TABLES,
    DatabaseKind,
    UnsupportedDatabaseError,
    open_database,
    open_existing_database,
)
from agentic_sdlc.storage.triggers import triggers_for
from factories import T0, make_live_attempt, make_new_run

LATER = "2026-12-01T10:00:00.000000Z"


@pytest.fixture
def path(tmp_path: Path) -> Path:
    """An existing, empty live database."""
    file = tmp_path / "live.sqlite3"
    open_database(file, DatabaseKind.LIVE).close()
    return file


@pytest.fixture
def store(path: Path) -> RunStore:
    return RunStore(path, clock=lambda: T0, wait_seconds=0.05)


def run_sql(path: Path, statement: str, *values: object) -> None:
    conn = connect(path)
    conn.execute(statement, values)
    conn.commit()
    conn.close()


def content(path: Path) -> dict[str, list[tuple[Any, ...]]]:
    conn = connect(path, read_only=True)
    rows = {t: [tuple(row) for row in conn.execute(f"SELECT * FROM {t}")] for t in TABLES}
    conn.close()
    return rows


class TestCreate:
    def test_it_saves_the_request_the_run_and_the_completed_intake(self, store: RunStore) -> None:
        run = store.create_run(make_new_run())
        detail = store.get_run("run_live")
        assert detail is not None
        assert detail.run == run
        assert (run.status, run.started_at, run.updated_at) == (RunStatus.RUNNING, T0, T0)
        assert (run.token_budget, run.min_output_tokens, run.max_attempts_per_step) == (
            200_000,
            2_000,
            3,
        )
        assert run.estimated_cost_usd is None  # unknown, which isn't zero
        assert detail.feature_request.title == "Customer wishlist"
        assert detail.feature_request.execution_mode is ExecutionMode.LIVE

        (intake,) = detail.stages
        assert (intake.stage, intake.status) == (Stage.INTAKE, StageStatus.SUCCEEDED)
        assert (intake.attempt, intake.trigger_kind) == (1, AttemptTrigger.FIRST)
        assert intake.agent_role is AgentRole.ORCHESTRATOR
        assert (intake.charged_tokens, intake.charge_basis) == (0, ChargeBasis.MEASURED)
        assert intake.open_reserved_tokens == 0
        assert detail.artifacts == ()  # intake is the only step without one

    def test_every_time_is_stored_in_utc_with_six_decimals(self, path: Path) -> None:
        elsewhere = T0.astimezone(timezone(timedelta(hours=5, minutes=30)))
        RunStore(path, clock=lambda: elsewhere).create_run(make_new_run())
        conn = connect(path, read_only=True)
        times = [
            *conn.execute("SELECT created_at FROM feature_requests").fetchone(),
            *conn.execute("SELECT started_at, updated_at FROM workflow_runs").fetchone(),
            *conn.execute("SELECT started_at, finished_at FROM stage_executions").fetchone(),
        ]
        conn.close()
        assert times == ["2026-12-01T09:00:00.000000Z"] * 5

    def test_the_default_clock_knows_its_time_zone(self, path: Path) -> None:
        run = RunStore(path).create_run(make_new_run())
        assert run.started_at.utcoffset() == timedelta(0)

    def test_two_runs_can_be_created(self, store: RunStore) -> None:
        store.create_run(make_new_run())
        other = {"run_id": "r2", "feature_request_id": "f2", "intake_attempt_id": "a2"}
        store.create_run(make_new_run(**other))
        assert store.get_run("run_live") is not None
        assert store.get_run("r2") is not None


class TestCreateAgain:
    def test_the_same_input_changes_nothing(self, path: Path, store: RunStore) -> None:
        run = store.create_run(make_new_run())
        before = content(path)
        later = RunStore(path, clock=lambda: T0 + timedelta(hours=1))
        assert later.create_run(make_new_run()) == run
        assert content(path) == before

    @pytest.mark.parametrize(
        "change",
        [
            {"title": "Other"},
            {"summary": "Other"},
            {"requested_by": "Other"},
            {"priority": "low"},
            {"feature_request_id": "other"},
            {"intake_attempt_id": "other"},
            {"workflow_version": "2"},
            {"max_attempts_per_step": 4},
            {"token_budget": 200_001},
            {"min_output_tokens": 2_001},
        ],
        ids=lambda change: next(iter(change)),
    )
    def test_the_same_run_id_with_other_input_is_refused(
        self, path: Path, store: RunStore, change: dict[str, Any]
    ) -> None:
        store.create_run(make_new_run())
        before = content(path)
        with pytest.raises(StateConflictError):
            store.create_run(make_new_run(**change))
        assert content(path) == before

    @pytest.mark.parametrize("used", ["feature_request_id", "intake_attempt_id"])
    def test_another_id_that_is_in_use_is_refused(
        self, path: Path, store: RunStore, used: str
    ) -> None:
        store.create_run(make_new_run())
        before = content(path)
        other = {"run_id": "r2", "feature_request_id": "f2", "intake_attempt_id": "a2"}
        del other[used]
        with pytest.raises(NotSavedError):
            store.create_run(make_new_run(**other))
        assert content(path) == before

    def test_a_run_that_has_moved_on_is_recognized_and_returned_as_it_is(
        self, path: Path, store: RunStore
    ) -> None:
        store.create_run(make_new_run())
        row = make_live_attempt().model_dump(mode="json")
        marks = ", ".join("?" for _ in row)
        run_sql(
            path,
            f"INSERT INTO stage_executions ({', '.join(row)}) VALUES ({marks})",
            *row.values(),
        )
        run_sql(path, "UPDATE workflow_runs SET input_tokens = 7, updated_at = ?", LATER)
        assert store.create_run(make_new_run()).input_tokens == 7
        # What Create fixed must still match, although the run as a whole no longer can.
        for change in ({"token_budget": 200_001}, {"workflow_version": "2"}):
            with pytest.raises(StateConflictError, match="another run"):
                store.create_run(make_new_run(**change))

    def test_an_untouched_run_must_match_completely(self, path: Path, store: RunStore) -> None:
        # Nothing has happened since Create, so nothing explains this difference.
        store.create_run(make_new_run())
        run_sql(path, "UPDATE workflow_runs SET input_tokens = 7")
        with pytest.raises(StateConflictError, match="differs"):
            store.create_run(make_new_run())


class TestInput:
    @pytest.mark.parametrize(
        "change",
        [
            {"run_id": ""},
            {"title": ""},
            {"title": "x" * 201},
            {"summary": ""},
            {"summary": "\ud800"},  # not valid Unicode, so it could be neither stored nor hashed
            {"token_budget": 1_999},
            {"token_budget": "200000"},
            {"max_attempts_per_step": 0},
            {"status": "succeeded"},
        ],
        ids=str,
    )
    def test_invalid_input_is_refused(self, change: dict[str, Any]) -> None:
        with pytest.raises(ValidationError):
            make_new_run(**change)

    def test_the_budget_may_equal_the_minimum(self, store: RunStore) -> None:
        run = store.create_run(make_new_run(token_budget=2_000))
        assert run.token_budget == 2_000

    def test_a_number_too_large_for_the_database_is_not_saved(
        self, path: Path, store: RunStore
    ) -> None:
        before = content(path)
        with pytest.raises(NotSavedError):
            store.create_run(make_new_run(token_budget=2**63))
        assert content(path) == before

    def test_errors_do_not_show_the_idea(self) -> None:
        with pytest.raises(ValidationError) as caught:
            make_new_run(title="secret idea" * 50)
        assert "secret" not in str(caught.value)


class TestGetRun:
    def test_an_unknown_run_is_none(self, store: RunStore) -> None:
        assert store.get_run("nope") is None

    def test_an_invalid_record_is_reported_without_its_content(
        self, path: Path, store: RunStore
    ) -> None:
        # The database accepts any title, but the model allows only 200 characters.
        store.create_run(make_new_run())
        conn = connect(path)
        conn.execute("DROP TRIGGER feature_requests_no_update")
        conn.execute("UPDATE feature_requests SET title = ?", ("secret " * 50,))
        (sql,) = [
            trigger.sql
            for trigger in triggers_for(ExecutionMode.LIVE)
            if trigger.name == "feature_requests_no_update"
        ]
        conn.execute(sql)
        conn.commit()
        conn.close()
        for use in (store.get_run, lambda _: store.create_run(make_new_run())):
            with pytest.raises(StoredDataError) as caught:
                use("run_live")
            assert "secret" not in str(caught.value)
            assert caught.value.__cause__ is None
            assert caught.value.__context__ is None

    def test_reading_changes_nothing(self, path: Path, store: RunStore) -> None:
        store.create_run(make_new_run())
        before = path.read_bytes()
        store.get_run("run_live")
        assert path.read_bytes() == before


class TestWrongDatabase:
    @pytest.mark.parametrize(
        "use", [lambda s: s.create_run(make_new_run()), lambda s: s.get_run("x")]
    )
    def test_a_missing_file_is_not_created(
        self, tmp_path: Path, use: Callable[[RunStore], object]
    ) -> None:
        with pytest.raises(UnsupportedDatabaseError, match="no database file"):
            use(RunStore(tmp_path / "folder" / "live.sqlite3"))
        assert list(tmp_path.iterdir()) == []

    def test_a_demo_database_is_refused_and_unchanged(self, tmp_path: Path) -> None:
        demo = tmp_path / "demo.sqlite3"
        open_database(demo, DatabaseKind.DEMO).close()
        before = demo.read_bytes()
        with pytest.raises(UnsupportedDatabaseError, match="not a live database"):
            RunStore(demo).create_run(make_new_run())
        assert demo.read_bytes() == before

    def test_the_schema_is_checked_again_under_the_lock(
        self, path: Path, store: RunStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        open_checked = open_existing_database

        def open_then_change(*args: Any, **kwargs: Any) -> sqlite3.Connection:
            conn = open_checked(*args, **kwargs)
            run_sql(path, "DROP TRIGGER runs_finished")  # another program, just after the check
            return conn

        monkeypatch.setattr(run_store, "open_existing_database", open_then_change)
        with pytest.raises(UnsupportedDatabaseError, match="differ from"):
            store.create_run(make_new_run())
        assert content(path)["workflow_runs"] == []

    def test_another_journal_mode_is_refused(self, path: Path, store: RunStore) -> None:
        run_sql(path, "PRAGMA journal_mode = WAL")
        with pytest.raises(IntegritySettingError, match="journal_mode must be delete"):
            store.create_run(make_new_run())
        assert content(path)["workflow_runs"] == []

    def test_the_journal_mode_is_checked_again_under_the_lock(
        self, path: Path, store: RunStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        def check_then_change(conn: sqlite3.Connection) -> None:
            require_durable_writes(conn)
            run_sql(path, "PRAGMA journal_mode = WAL")  # another program, just after the check

        monkeypatch.setattr(run_store, "require_durable_writes", check_then_change)
        with pytest.raises(IntegritySettingError, match="journal_mode must be delete"):
            store.create_run(make_new_run())
        assert content(path)["workflow_runs"] == []


@pytest.mark.parametrize("name", ["synchronous", "fullfsync", "journal_mode", "foreign_keys"])
def test_a_setting_that_sqlite_does_not_answer_is_refused(name: str) -> None:
    class Silent(sqlite3.Connection):
        def execute(self, statement: str, *args: Any) -> sqlite3.Cursor:
            unknown = "PRAGMA unknown_setting"  # SQLite returns no row, and no error
            return super().execute(unknown if statement == f"PRAGMA {name}" else statement, *args)

    conn = sqlite3.connect(":memory:", factory=Silent)
    check = verify_integrity_settings if name == "foreign_keys" else verify_durable_writes
    if check is verify_durable_writes:
        # An in-memory database has another journal mode, so only the earlier settings are reached.
        conn.execute("PRAGMA synchronous = EXTRA")
        conn.execute("PRAGMA fullfsync = ON")
    with pytest.raises(IntegritySettingError, match=name):
        check(conn)
    conn.close()


def test_the_clock_must_know_its_time_zone(path: Path) -> None:
    store = RunStore(path, clock=lambda: datetime(2026, 12, 1))
    with pytest.raises(ValueError, match="timezone-aware"):
        store.create_run(make_new_run())
    assert content(path)["workflow_runs"] == []
