"""Limits that the workspace owns (ADR-0009, section 7).

Limits on tool calls, blocked attempts and total tool content belong to the agent loop, not here.
Loading these values from environment variables is left to the step that connects the CLI.
"""

from pydantic import BaseModel, ConfigDict, Field


class WorkspaceSettings(BaseModel):
    """Validated workspace limits. No setting can choose another project or location."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_project_entries: int = Field(default=500, ge=1, le=10_000)
    """Files and folders found while copying, including those that are skipped.

    A write must also leave at most this many entries in the project."""

    max_project_bytes: int = Field(default=5 * 1024 * 1024, ge=1, le=100 * 1024 * 1024)
    """Total content copied into one run. A write must also leave at most this many bytes."""

    max_read_bytes: int = Field(default=24 * 1024, ge=1, le=1024 * 1024)
    """Largest file that can be read or written. A larger one is refused, never cut short."""

    max_listed_files: int = Field(default=200, ge=1, le=10_000)
    """Files returned by one listing."""

    retention_days: int = Field(default=30, ge=1, le=3650)
    """Age at which a run's folder is deleted."""
