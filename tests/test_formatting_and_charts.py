"""Tests for display formatting and SVG chart geometry."""

from datetime import UTC, date, datetime, timedelta

import pytest

from agentic_sdlc.domain.models import RunStatus
from agentic_sdlc.services.metrics import DailyActivity, StatusShare
from agentic_sdlc.web.charts import activity_chart, share_bar
from agentic_sdlc.web.formatting import (
    MISSING,
    format_date,
    format_datetime,
    format_duration,
    format_number,
    format_percent,
    format_time,
    format_usd,
    humanize,
)


class TestFormatting:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (timedelta(seconds=45), "45s"),
            (timedelta(minutes=12, seconds=5), "12m 5s"),
            (timedelta(hours=3, minutes=20, seconds=59), "3h 20m"),
            (timedelta(days=2, hours=4, minutes=1), "2d 4h"),
            (timedelta(0), "0s"),
            (None, MISSING),
        ],
    )
    def test_duration(self, value: timedelta | None, expected: str) -> None:
        assert format_duration(value) == expected

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (0.3149, "$0.31"),
            (1234.5, "$1,234.50"),
            (0.004, "<$0.01"),
            (0.0, "$0.00"),
            (None, MISSING),
        ],
    )
    def test_usd(self, value: float | None, expected: str) -> None:
        assert format_usd(value) == expected

    def test_percent_number_and_missing_values(self) -> None:
        assert format_percent(23 / 30) == "77%"
        assert format_percent(None) == MISSING
        assert format_number(12345) == "12,345"
        assert format_number(None) == MISSING

    def test_dates_and_times(self) -> None:
        moment = datetime(2026, 12, 5, 14, 5, 9, tzinfo=UTC)
        assert format_datetime(moment) == "5 Dec 2026, 14:05 UTC"
        assert format_time(moment) == "14:05:09"
        assert format_date(date(2026, 12, 5)) == "5 Dec 2026"
        assert format_datetime(None) == MISSING

    def test_humanize(self) -> None:
        assert humanize(RunStatus.AWAITING_APPROVAL) == "Awaiting approval"
        assert humanize("coding_agent") == "Coding agent"


class TestCharts:
    def test_activity_chart_scales_tallest_bar_to_full_height(self) -> None:
        days = [
            DailyActivity(date(2026, 12, 1), succeeded=2, failed=1, in_progress=1),
            DailyActivity(date(2026, 12, 2), succeeded=1),
            DailyActivity(date(2026, 12, 3)),
        ]
        chart = activity_chart(days, width=300, height=100, gap=0)
        assert chart.max_value == 4
        tallest, single, empty = chart.bars
        assert sum(s.height for s in tallest.segments) == pytest.approx(100)
        assert [s.kind for s in tallest.segments] == ["succeeded", "failed", "in_progress"]
        assert tallest.segments[0].y == pytest.approx(50)  # succeeded stacked at the bottom
        assert single.segments[0].height == pytest.approx(25)
        assert empty.segments == ()
        assert [b.x for b in chart.bars] == [0, 100, 200]

    def test_activity_chart_with_no_runs_does_not_divide_by_zero(self) -> None:
        chart = activity_chart([DailyActivity(date(2026, 12, 1))])
        assert chart.max_value == 0
        assert chart.bars[0].segments == ()

    def test_share_bar_segments_fill_the_bar_in_order(self) -> None:
        shares = [
            StatusShare(RunStatus.SUCCEEDED, 3, 0.75),
            StatusShare(RunStatus.FAILED, 0, 0.0),
            StatusShare(RunStatus.RUNNING, 1, 0.25),
        ]
        segments = share_bar(shares)
        assert [s.status for s in segments] == ["succeeded", "running"]
        assert segments[1].x == pytest.approx(75)
        assert sum(s.width for s in segments) == pytest.approx(100)
