"""The state changes that a live run and its attempts may make (ADR-0011, section 3).

This module is the single source of truth: the database rules in ``storage/triggers.py`` are
generated from these tables, so Python and SQL can't disagree.

An allowed change isn't the same as a justified one. "A running run may become succeeded" says
only that the change is legal. Whether every step has really completed needs the workflow
definition, so the orchestrator decides that and never infers it from these tables.

Simulated runs are stored as complete records and never change state, so these rules don't
apply to them.
"""

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType

from agentic_sdlc.domain.models import RunStatus, StageStatus

INITIAL_RUN_STATUS = RunStatus.RUNNING
INITIAL_ATTEMPT_STATUS = StageStatus.RUNNING

# MappingProxyType is a read-only view of a dict, so no code can change the rules by accident.
RUN_TRANSITIONS: Mapping[RunStatus, frozenset[RunStatus]] = MappingProxyType(
    {
        RunStatus.RUNNING: frozenset({RunStatus.PAUSED, RunStatus.SUCCEEDED, RunStatus.FAILED}),
        RunStatus.PAUSED: frozenset({RunStatus.RUNNING, RunStatus.FAILED}),
    }
)
"""Allowed next states of a live run. A state that isn't a key here can't be left."""

ATTEMPT_TRANSITIONS: Mapping[StageStatus, frozenset[StageStatus]] = MappingProxyType(
    {
        StageStatus.RUNNING: frozenset(
            {StageStatus.SUCCEEDED, StageStatus.FAILED, StageStatus.INTERRUPTED}
        ),
    }
)
"""Allowed next states of a live attempt. An attempt never restarts: a new one is created."""


class InvalidTransitionError(ValueError):
    """A state change that the tables above don't allow."""


def check_run_transition(current: RunStatus, new: RunStatus) -> None:
    """Raise ``InvalidTransitionError`` unless a live run may go from ``current`` to ``new``."""
    _check("run", RUN_TRANSITIONS, current, new)


def check_attempt_transition(current: StageStatus, new: StageStatus) -> None:
    """Raise ``InvalidTransitionError`` unless an attempt may go from ``current`` to ``new``."""
    _check("attempt", ATTEMPT_TRANSITIONS, current, new)


def _check[S: StrEnum](what: str, allowed: Mapping[S, frozenset[S]], current: S, new: S) -> None:
    if new not in allowed.get(current, frozenset()):
        raise InvalidTransitionError(f"{what} cannot change from {current} to {new}")
