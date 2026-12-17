"""Display formatting used by templates (registered as Jinja2 filters).

Kept as plain functions so the exact output can be unit-tested. ``None`` always displays as
an em dash, which templates use for "not available".
"""

from datetime import date, datetime, timedelta
from enum import StrEnum

from agentic_sdlc.domain.models import AgentRole, Stage
from agentic_sdlc.services.agents import agent_name

MISSING = "—"


def format_duration(value: timedelta | None) -> str:
    """Compact duration: ``45s``, ``12m 5s``, ``3h 20m`` or ``2d 4h``."""
    if value is None:
        return MISSING
    seconds = max(0, int(value.total_seconds()))
    days, seconds = divmod(seconds, 86_400)
    hours, seconds = divmod(seconds, 3_600)
    minutes, seconds = divmod(seconds, 60)
    if days:
        return f"{days}d {hours}h"
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


def format_usd(value: float | None) -> str:
    """US dollars with two decimals; tiny non-zero amounts show as ``<$0.01``."""
    if value is None:
        return MISSING
    if 0 < value < 0.01:
        return "<$0.01"
    return f"${value:,.2f}"


def format_percent(value: float | None) -> str:
    """A 0-to-1 share as a whole-number percentage: ``0.7667`` -> ``77%``."""
    return MISSING if value is None else f"{value * 100:.0f}%"


def format_number(value: int | None) -> str:
    """Whole number with thousands separators: ``12345`` -> ``12,345``."""
    return MISSING if value is None else f"{value:,}"


def format_datetime(value: datetime | None) -> str:
    """Date and time in UTC: ``15 Dec 2026, 14:05 UTC``."""
    if value is None:
        return MISSING
    return f"{value.day} {value:%b %Y, %H:%M} UTC"


def format_time(value: datetime | None) -> str:
    """Time of day with seconds, for event logs: ``14:05:09``."""
    return MISSING if value is None else f"{value:%H:%M:%S}"


def format_date(value: date | None) -> str:
    """Calendar date: ``15 Dec 2026``."""
    return MISSING if value is None else f"{value.day} {value:%b %Y}"


def humanize(value: str | StrEnum) -> str:
    """Readable label from an identifier: ``awaiting_approval`` -> ``Awaiting approval``."""
    text = str(value).replace("_", " ")
    return text[:1].upper() + text[1:]


STAGE_LABELS: dict[Stage, str] = {
    Stage.INTAKE: "Intake",
    Stage.REQUIREMENTS: "Requirements",
    Stage.DESIGN: "Design",
    Stage.CODING: "Code",
    Stage.REVIEW: "Review",
    Stage.TESTING: "Test",
    Stage.RELEASE: "Release",
}


def stage_label(stage: Stage) -> str:
    """Short display name of an SDLC stage: ``coding`` -> ``Code``."""
    return STAGE_LABELS[stage]


def format_agent(role: AgentRole) -> str:
    """Display name of an agent: ``coding_agent`` -> ``Coding Agent``."""
    return agent_name(role)


FILTERS = {
    "duration": format_duration,
    "usd": format_usd,
    "percent": format_percent,
    "number": format_number,
    "datetime": format_datetime,
    "time": format_time,
    "date": format_date,
    "humanize": humanize,
    "stage_label": stage_label,
    "agent": format_agent,
}
