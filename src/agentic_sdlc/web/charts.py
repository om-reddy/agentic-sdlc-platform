"""Geometry for the dashboard's small SVG charts.

Charts are drawn as inline SVG, so the page needs no charting library and no JavaScript. Bar
sizes are SVG attributes (``height="42"``), not inline CSS, which keeps them compatible with
the strict Content-Security-Policy. Colours are chosen in the templates by ``kind``.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from agentic_sdlc.services.metrics import DailyActivity, StatusShare


@dataclass(frozen=True)
class BarSegment:
    """One coloured part of a stacked bar."""

    kind: str  # "succeeded", "failed" or "in_progress"
    count: int
    y: float
    height: float


@dataclass(frozen=True)
class Bar:
    day: date
    total: int
    x: float
    width: float
    segments: tuple[BarSegment, ...]


@dataclass(frozen=True)
class BarChart:
    width: int
    height: int
    max_value: int
    bars: tuple[Bar, ...]


def activity_chart(
    days: Sequence[DailyActivity], *, width: int = 700, height: int = 160, gap: float = 6.0
) -> BarChart:
    """Stacked daily bars (succeeded at the bottom, then failed, then in progress)."""
    max_value = max((d.total for d in days), default=0)
    scale = height / max_value if max_value else 0.0
    bar_width = (width - gap * (len(days) - 1)) / len(days) if days else 0.0

    bars = []
    for index, day in enumerate(days):
        segments = []
        top = float(height)
        for kind, count in (
            ("succeeded", day.succeeded),
            ("failed", day.failed),
            ("in_progress", day.in_progress),
        ):
            if count:
                segment_height = count * scale
                top -= segment_height
                segments.append(BarSegment(kind, count, round(top, 2), round(segment_height, 2)))
        bars.append(
            Bar(
                day=day.day,
                total=day.total,
                x=round(index * (bar_width + gap), 2),
                width=round(bar_width, 2),
                segments=tuple(segments),
            )
        )
    return BarChart(width=width, height=height, max_value=max_value, bars=tuple(bars))


@dataclass(frozen=True)
class ShareSegment:
    """One status's slice of a 100-unit-wide horizontal bar."""

    status: str
    x: float
    width: float


def stacked_segments(counts: Sequence[tuple[str, int]]) -> tuple[ShareSegment, ...]:
    """Horizontal stacked bar on a 0-100 scale from (kind, count) pairs; zero counts omitted."""
    total = sum(count for _, count in counts)
    segments = []
    x = 0.0
    for kind, count in counts:
        if count and total:
            width = count / total * 100
            segments.append(ShareSegment(kind, round(x, 3), round(width, 3)))
            x += width
    return tuple(segments)


def share_bar(shares: Sequence[StatusShare]) -> tuple[ShareSegment, ...]:
    """Run-status shares as a horizontal stacked bar on a 0-100 scale."""
    return stacked_segments([(share.status.value, share.count) for share in shares])
