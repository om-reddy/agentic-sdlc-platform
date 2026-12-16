"""Web application settings, loaded from environment variables.

None of these settings are secrets. The demo needs no API key: it only reads its own
SQLite database.

Environment variables (all optional):
- ``AGENTIC_SDLC_DB_PATH``: SQLite database file. Default ``data/demo.sqlite3``.
- ``AGENTIC_SDLC_SEED_DEMO``: refresh simulated demo data at startup. Default ``true``.
- ``AGENTIC_SDLC_DEMO_DATE``: fixed demo reference date, ``YYYY-MM-DD``. Default: today (UTC).
"""

import os
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict

_ENV_FIELDS: dict[str, str] = {
    "AGENTIC_SDLC_DB_PATH": "database_path",
    "AGENTIC_SDLC_SEED_DEMO": "seed_demo_data",
    "AGENTIC_SDLC_DEMO_DATE": "demo_reference_date",
}


class WebSettings(BaseModel):
    """Validated configuration for the web application."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    database_path: Path = Path("data/demo.sqlite3")
    seed_demo_data: bool = True
    demo_reference_date: date | None = None  # None means "today" (UTC) at startup

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Self:
        """Build settings from environment variables; unset variables keep their defaults."""
        env = os.environ if environ is None else environ
        values: dict[str, Any] = {
            field: env[name] for name, field in _ENV_FIELDS.items() if env.get(name)
        }
        return cls.model_validate(values)
