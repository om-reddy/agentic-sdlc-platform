"""Database rules that a CHECK or foreign key can't express, as SQLite triggers.

A trigger is a small rule stored in the database file. These all run *before* a change and
refuse it with an error, whatever code or connection makes the change. ADR-0011 (section 8)
explains why: live records are the source of truth, so a mistake in our own code must not be
able to damage them.

What belongs here: facts that must hold for stored records, such as "a finished attempt never
changes". What doesn't: how the workflow proceeds. Whether every step is complete, whether
attempt numbers have gaps, whether another attempt is allowed and how much budget is left are
decided in Python, by the orchestrator and the run store.

Limits: triggers stop mistakes, not someone who edits the file and removes them. Refusing
``INSERT OR REPLACE`` also needs the protected tables to be ``WITHOUT ROWID`` (``schema.py``).
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from agentic_sdlc.domain.models import ExecutionMode, RunStatus
from agentic_sdlc.domain.transitions import (
    ATTEMPT_TRANSITIONS,
    INITIAL_ATTEMPT_STATUS,
    INITIAL_RUN_STATUS,
    RUN_TRANSITIONS,
)


@dataclass(frozen=True)
class Trigger:
    """One rule: refuse ``operation`` on ``table`` when ``condition`` is true.

    In a condition, SQLite calls the row before the change ``OLD`` and the row after it ``NEW``.
    All SQL text here comes from constants and our own enums, never from input.
    """

    name: str
    operation: Literal["INSERT", "UPDATE", "DELETE"]
    table: str
    condition: str
    message: str  # must not contain a quote: it becomes an SQL text
    purpose: str

    @property
    def sql(self) -> str:
        """The statement that creates this trigger."""
        return (
            f"CREATE TRIGGER {self.name} BEFORE {self.operation} ON {self.table} "
            f"WHEN {self.condition} "
            f"BEGIN SELECT RAISE(ABORT, '{self.message}'); END"
        )


def _in(statuses: Iterable[StrEnum]) -> str:
    # Sorted, so the same rules always give the same SQL text.
    return "(" + ", ".join(sorted(f"'{status.value}'" for status in statuses)) + ")"


def _any_change(*columns: str) -> str:
    # IS NOT also compares correctly when a value is NULL; <> would not.
    return "(" + " OR ".join(f"OLD.{c} IS NOT NEW.{c}" for c in columns) + ")"


def _allowed_changes(transitions: Mapping[RunStatus, frozenset[RunStatus]]) -> str:
    return " OR ".join(
        f"(OLD.status = '{current.value}' AND NEW.status IN {_in(allowed)})"
        for current, allowed in transitions.items()
    )


_WAS_LIVE = "OLD.execution_mode = 'live'"
_IS_LIVE = "NEW.execution_mode = 'live'"
_LIVE = f"({_WAS_LIVE} OR {_IS_LIVE})"  # also stops a simulated record from becoming live
_USAGE = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


def triggers_for(mode: ExecutionMode) -> tuple[Trigger, ...]:
    """Every trigger of a database file that holds records of ``mode`` only."""
    return (
        # ----- Feature requests -----
        Trigger(
            "feature_requests_right_file",
            "INSERT",
            "feature_requests",
            f"NEW.execution_mode <> '{mode.value}'",
            f"this database holds only {mode.value} records",
            "Keeps demo and live data in separate files. One rule is enough: every run must "
            "match its feature request's mode, and every other record its run's mode.",
        ),
        Trigger(
            "feature_requests_no_overwrite",
            "INSERT",
            "feature_requests",
            "EXISTS (SELECT 1 FROM feature_requests WHERE id = NEW.id)",
            "feature request already exists",
            "Stops INSERT OR REPLACE, which would delete the old row without a delete trigger.",
        ),
        Trigger(
            "feature_requests_no_update",
            "UPDATE",
            "feature_requests",
            _LIVE,
            "a live feature request never changes",
            "Artifacts are traced back to the request, so it must stay as it was.",
        ),
        Trigger(
            "feature_requests_no_delete",
            "DELETE",
            "feature_requests",
            _WAS_LIVE,
            "a live feature request cannot be deleted",
            "Keeps the start of every trace.",
        ),
        # ----- Runs -----
        Trigger(
            "runs_no_overwrite",
            "INSERT",
            "workflow_runs",
            "EXISTS (SELECT 1 FROM workflow_runs WHERE id = NEW.id)",
            "run already exists",
            "Stops INSERT OR REPLACE.",
        ),
        Trigger(
            "runs_initial_state",
            "INSERT",
            "workflow_runs",
            f"{_IS_LIVE} AND NEW.status <> '{INITIAL_RUN_STATUS.value}'",
            "a live run must start as running",
            "A live run reaches every other state through a checked change.",
        ),
        Trigger(
            "runs_fixed_fields",
            "UPDATE",
            "workflow_runs",
            f"{_LIVE} AND "
            + _any_change(
                "id",
                "feature_request_id",
                "execution_mode",
                "started_at",
                "workflow_version",
                "max_attempts_per_step",
                "token_budget",
                "min_output_tokens",
            ),
            "the identity and limits of a live run never change",
            "Nobody can raise a run's budget or attempts after work was reserved against them.",
        ),
        Trigger(
            "runs_finished",
            "UPDATE",
            "workflow_runs",
            f"{_WAS_LIVE} AND OLD.status IN {_in(s for s in RunStatus if s.is_terminal)}",
            "a finished run never changes",
            "A result that was reported stays true.",
        ),
        Trigger(
            "runs_allowed_change",
            "UPDATE",
            "workflow_runs",
            f"{_WAS_LIVE} AND OLD.status <> NEW.status "
            f"AND NOT ({_allowed_changes(RUN_TRANSITIONS)})",
            "run state change is not allowed",
            "Generated from domain/transitions.py. Allows a legal change, but doesn't confirm "
            "that the workflow is complete.",
        ),
        Trigger(
            "runs_no_open_attempt",
            "UPDATE",
            "workflow_runs",
            f"{_WAS_LIVE} AND OLD.status = 'running' AND NEW.status <> 'running' AND EXISTS "
            "(SELECT 1 FROM stage_executions WHERE run_id = OLD.id AND status = 'running')",
            "an attempt of this run is still running",
            "A stopped run can't own a running attempt. Necessary for success, but never "
            "proof of it: the orchestrator checks that every step has completed.",
        ),
        Trigger(
            "runs_no_delete",
            "DELETE",
            "workflow_runs",
            _WAS_LIVE,
            "a live run cannot be deleted",
            "Also protects attempts and artifacts from cascading deletion.",
        ),
        # ----- Attempts -----
        Trigger(
            "attempts_no_overwrite",
            "INSERT",
            "stage_executions",
            "EXISTS (SELECT 1 FROM stage_executions WHERE id = NEW.id "
            "OR workspace_id = NEW.workspace_id "
            "OR (run_id = NEW.run_id AND stage = NEW.stage AND attempt = NEW.attempt) "
            "OR (run_id = NEW.run_id AND status = 'running' AND NEW.status = 'running' "
            "AND execution_mode = 'live'))",
            "attempt already exists or another one is running",
            "Stops INSERT OR REPLACE through any of the table's four unique keys.",
        ),
        Trigger(
            "attempts_initial_state",
            "INSERT",
            "stage_executions",
            f"{_IS_LIVE} AND (NEW.status <> '{INITIAL_ATTEMPT_STATUS.value}' OR "
            "(SELECT status FROM workflow_runs WHERE id = NEW.run_id) IS NOT 'running')",
            "a live attempt must start as running, in a running run",
            "The allowance is saved before any paid request, and a finished run gets no more work.",
        ),
        Trigger(
            "attempts_fixed_fields",
            "UPDATE",
            "stage_executions",
            f"{_LIVE} AND "
            + _any_change(
                "id",
                "run_id",
                "stage",
                "agent_role",
                "execution_mode",
                "attempt",
                "started_at",
                "trigger_kind",
                "workspace_id",
                "prompt_version",
                "allowance_tokens",
            ),
            "the identity and allowance of a live attempt never change",
            "The reserved allowance is what a crash is charged, so it can't be lowered later.",
        ),
        Trigger(
            "attempts_usage_never_drops",
            "UPDATE",
            "stage_executions",
            f"{_WAS_LIVE} AND ({' OR '.join(f'NEW.{c} < OLD.{c}' for c in _USAGE)})",
            "measured usage never decreases",
            "Usage that is already known can't disappear before the charge is calculated.",
        ),
        Trigger(
            "attempts_finished",
            "UPDATE",
            "stage_executions",
            f"{_WAS_LIVE} AND OLD.status NOT IN {_in(ATTEMPT_TRANSITIONS)}",
            "a finished attempt never changes",
            "Keeps the agent, prompt version, model and charge behind each artifact. Generated "
            "from domain/transitions.py; a CHECK limits the states a running attempt can reach.",
        ),
        Trigger(
            "attempts_no_delete",
            "DELETE",
            "stage_executions",
            _WAS_LIVE,
            "a live attempt cannot be deleted",
            "Deleting an attempt would hide its charge from the run's budget.",
        ),
        # ----- Artifacts -----
        Trigger(
            "artifacts_no_overwrite",
            "INSERT",
            "artifacts",
            "EXISTS (SELECT 1 FROM artifacts WHERE id = NEW.id "
            "OR (feature_request_id = NEW.feature_request_id "
            "AND artifact_type = NEW.artifact_type AND content_version = NEW.content_version) "
            "OR (execution_id = NEW.execution_id AND artifact_type = NEW.artifact_type))",
            "artifact already exists",
            "Stops INSERT OR REPLACE through any of the table's unique keys.",
        ),
        Trigger(
            "artifacts_open_attempt",
            "INSERT",
            "artifacts",
            f"{_IS_LIVE} AND (SELECT status FROM stage_executions WHERE id = NEW.execution_id) "
            "IS NOT 'running'",
            "an artifact needs a running attempt",
            "Nothing can be added to a finished attempt, so its set of results is final too.",
        ),
        Trigger(
            "artifacts_no_update",
            "UPDATE",
            "artifacts",
            _LIVE,
            "a live artifact never changes",
            "An artifact ID always means the same content. A correction is a new version.",
        ),
        Trigger(
            "artifacts_no_delete",
            "DELETE",
            "artifacts",
            _WAS_LIVE,
            "a live artifact cannot be deleted",
            "Other artifacts and people may refer to it.",
        ),
        # ----- Links between artifacts -----
        Trigger(
            "links_before_child",
            "INSERT",
            "artifact_links",
            "EXISTS (SELECT 1 FROM artifacts WHERE id = NEW.child_id) OR EXISTS "
            "(SELECT 1 FROM artifact_links WHERE child_id = NEW.child_id "
            "AND parent_id = NEW.parent_id AND relation = NEW.relation)",
            "the parents of an artifact are fixed when it is created",
            "Links are saved just before their child. Also stops INSERT OR REPLACE.",
        ),
        Trigger(
            "links_parent_exists",
            "INSERT",
            "artifact_links",
            "NOT EXISTS (SELECT 1 FROM artifacts WHERE id = NEW.parent_id "
            "AND feature_request_id = NEW.feature_request_id)",
            "the parent must already exist in the same feature request",
            "With the rule above, every parent is older than its child, so links can't form a "
            "loop. The foreign key alone isn't enough: PRAGMA defer_foreign_keys postpones it.",
        ),
        Trigger(
            "links_no_update",
            "UPDATE",
            "artifact_links",
            "1",
            "a link never changes",
            "Keeps the recorded origin of an artifact.",
        ),
        Trigger(
            "links_no_delete",
            "DELETE",
            "artifact_links",
            "1",
            "a link cannot be deleted",
            "Keeps the recorded origin of an artifact.",
        ),
    )
