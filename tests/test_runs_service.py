"""Tests for the runs list service (filters, pagination) and the run details view."""

import sqlite3
from datetime import UTC, date, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from agentic_sdlc.demo.seed import DemoData, generate_demo_data, seed_database
from agentic_sdlc.domain.models import RunStatus, Stage, StageStatus
from agentic_sdlc.services.runs import (
    PAGE_SIZE,
    RunFilters,
    build_run_view,
    load_recent_runs,
    load_run_view,
    load_runs_page,
)
from agentic_sdlc.storage.repository import WorkflowRepository


@pytest.fixture
def demo() -> DemoData:
    return generate_demo_data()


@pytest.fixture
def seeded(conn: sqlite3.Connection, repo: WorkflowRepository) -> WorkflowRepository:
    seed_database(conn)
    return repo


class TestRunFilters:
    def test_blank_values_mean_no_filter(self) -> None:
        filters = RunFilters.model_validate({"status": "", "date_from": "", "date_to": ""})
        assert filters.status is None and filters.date_from is None and filters.date_to is None
        assert not filters.is_filtered

    def test_valid_values_are_parsed(self) -> None:
        filters = RunFilters.model_validate(
            {"status": "failed", "date_from": "2026-12-01", "page": "2"}
        )
        assert filters.status is RunStatus.FAILED
        assert filters.date_from == date(2026, 12, 1)
        assert filters.page == 2
        assert filters.is_filtered

    @pytest.mark.parametrize(
        "values",
        [
            {"status": "pretend"},
            {"date_from": "yesterday"},
            {"page": "0"},
            {"date_from": "2026-12-10", "date_to": "2026-12-01"},
        ],
    )
    def test_invalid_values_are_rejected(self, values: dict[str, str]) -> None:
        with pytest.raises(ValidationError):
            RunFilters.model_validate(values)

    def test_query_string_keeps_filters_and_changes_page(self) -> None:
        filters = RunFilters(status=RunStatus.SUCCEEDED, date_to=date(2026, 12, 5), page=2)
        assert filters.query_string() == "status=succeeded&date_to=2026-12-05&page=2"
        assert filters.query_string(page=1) == "status=succeeded&date_to=2026-12-05"


class TestRunsPage:
    def test_first_page(self, seeded: WorkflowRepository) -> None:
        page = load_runs_page(seeded, RunFilters())
        assert page.total == 32
        assert len(page.items) == PAGE_SIZE
        assert (page.pages, page.first_index, page.last_index) == (3, 1, 15)
        assert page.has_next and not page.has_previous

    def test_runs_are_newest_first_with_feature_titles(
        self, seeded: WorkflowRepository, demo: DemoData
    ) -> None:
        page = load_runs_page(seeded, RunFilters())
        starts = [item.run.started_at for item in page.items]
        assert starts == sorted(starts, reverse=True)
        titles = {fr.id: fr.title for fr in demo.feature_requests}
        assert all(item.feature_title == titles[item.run.feature_request_id] for item in page.items)

    def test_last_page_and_out_of_range_page(self, seeded: WorkflowRepository) -> None:
        last = load_runs_page(seeded, RunFilters(page=3))
        assert len(last.items) == 2
        assert (last.first_index, last.last_index) == (31, 32)
        beyond = load_runs_page(seeded, RunFilters(page=99))
        assert beyond.page == 3  # clamped to the last page
        assert beyond.items == last.items

    def test_pages_do_not_overlap(self, seeded: WorkflowRepository) -> None:
        ids = [
            item.run.id
            for p in (1, 2, 3)
            for item in load_runs_page(seeded, RunFilters(page=p)).items
        ]
        assert len(ids) == len(set(ids)) == 32

    def test_status_filter(self, seeded: WorkflowRepository) -> None:
        page = load_runs_page(seeded, RunFilters(status=RunStatus.FAILED))
        assert page.total == 4
        assert all(item.run.status is RunStatus.FAILED for item in page.items)

    def test_date_range_is_inclusive_of_both_days(
        self, seeded: WorkflowRepository, demo: DemoData
    ) -> None:
        start_days = sorted({d.run.started_at.date() for d in demo.runs})
        date_from, date_to = start_days[3], start_days[8]
        expected = {d.run.id for d in demo.runs if date_from <= d.run.started_at.date() <= date_to}
        page = load_runs_page(
            seeded, RunFilters(date_from=date_from, date_to=date_to), page_size=100
        )
        assert {item.run.id for item in page.items} == expected
        assert page.total == len(expected)

    def test_combined_filters_with_no_matches(self, seeded: WorkflowRepository) -> None:
        page = load_runs_page(
            seeded, RunFilters(status=RunStatus.RUNNING, date_to=date(2026, 11, 20))
        )
        assert page.total == 0
        assert page.items == ()
        assert (page.pages, page.first_index) == (1, 0)

    def test_empty_database(self, repo: WorkflowRepository) -> None:
        page = load_runs_page(repo, RunFilters())
        assert page.total == 0 and page.items == () and page.pages == 1

    def test_recent_runs(self, seeded: WorkflowRepository) -> None:
        recent = load_recent_runs(seeded, limit=5)
        assert len(recent) == 5
        assert recent[0].run.status in (RunStatus.RUNNING, RunStatus.AWAITING_APPROVAL)
        assert recent[0].duration is None  # still in progress


class TestRunView:
    def test_missing_run_returns_none(self, seeded: WorkflowRepository) -> None:
        assert load_run_view(seeded, "run_does_not_exist") is None

    def test_progress_shows_latest_attempt_of_each_stage(self, demo: DemoData) -> None:
        reworked = next(d for d in demo.runs if any(s.attempt == 2 for s in d.stages))
        view = build_run_view(reworked)
        progress = {p.stage: p for p in view.progress}
        assert [p.stage for p in view.progress] == list(Stage)
        assert progress[Stage.REVIEW].status is StageStatus.SUCCEEDED  # attempt 2 passed
        assert progress[Stage.REVIEW].attempts == 2
        assert progress[Stage.CODING].attempts == 2
        assert view.rework_attempts == 2

    def test_duration_of_finished_and_running_runs(self, demo: DemoData) -> None:
        finished = next(d for d in demo.runs if d.run.status is RunStatus.SUCCEEDED)
        running = next(d for d in demo.runs if d.run.status is RunStatus.RUNNING)
        assert build_run_view(finished).duration is not None
        assert build_run_view(running).duration is None


class TestRepositoryDateFilters:
    def test_naive_datetimes_are_refused(self, repo: WorkflowRepository) -> None:
        with pytest.raises(ValueError, match="timezone-aware"):
            repo.list_runs(started_from=datetime(2026, 12, 1))

    def test_from_is_inclusive_and_before_is_exclusive(
        self, seeded: WorkflowRepository, demo: DemoData
    ) -> None:
        exact = demo.runs[5].run.started_at
        assert any(r.id == demo.runs[5].run.id for r in seeded.list_runs(started_from=exact))
        assert all(r.id != demo.runs[5].run.id for r in seeded.list_runs(started_before=exact))

    def test_same_moment_in_another_time_zone_gives_the_same_result(
        self, seeded: WorkflowRepository
    ) -> None:
        midnight_utc = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
        same_moment_plus_two = datetime(2026, 12, 1, 2, 0, tzinfo=timezone(timedelta(hours=2)))
        assert seeded.count_runs(started_from=same_moment_plus_two) == seeded.count_runs(
            started_from=midnight_utc
        )
