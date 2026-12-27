"""Tests for the allowed state changes of live runs and attempts (Python side).

The expected pairs are written out here on purpose, instead of being read from the module, so
a wrong edit to the tables fails a test. ``test_schema.py`` tries the same pairs in SQL.
"""

from itertools import product

import pytest

from agentic_sdlc.domain.models import RunStatus, StageStatus
from agentic_sdlc.domain.transitions import (
    ATTEMPT_TRANSITIONS,
    RUN_TRANSITIONS,
    InvalidTransitionError,
    check_attempt_transition,
    check_run_transition,
)

ALLOWED_RUN_CHANGES = {
    ("running", "paused"),
    ("running", "succeeded"),
    ("running", "failed"),
    ("paused", "running"),
    ("paused", "failed"),
}
ALLOWED_ATTEMPT_CHANGES = {
    ("running", "succeeded"),
    ("running", "failed"),
    ("running", "interrupted"),
}


@pytest.mark.parametrize(("current", "new"), list(product(RunStatus, RunStatus)))
def test_every_pair_of_run_states(current: RunStatus, new: RunStatus) -> None:
    if (current.value, new.value) in ALLOWED_RUN_CHANGES:
        check_run_transition(current, new)
    else:
        with pytest.raises(InvalidTransitionError, match=f"run cannot change from {current}"):
            check_run_transition(current, new)


@pytest.mark.parametrize(("current", "new"), list(product(StageStatus, StageStatus)))
def test_every_pair_of_attempt_states(current: StageStatus, new: StageStatus) -> None:
    if (current.value, new.value) in ALLOWED_ATTEMPT_CHANGES:
        check_attempt_transition(current, new)
    else:
        with pytest.raises(InvalidTransitionError, match=f"attempt cannot change from {current}"):
            check_attempt_transition(current, new)


def test_finished_states_cannot_be_left() -> None:
    assert not any(status.is_terminal for status in RUN_TRANSITIONS)


def test_the_tables_cannot_be_changed_at_runtime() -> None:
    with pytest.raises(TypeError):
        RUN_TRANSITIONS[RunStatus.FAILED] = frozenset({RunStatus.RUNNING})  # type: ignore[index]
    with pytest.raises(TypeError):
        ATTEMPT_TRANSITIONS[StageStatus.FAILED] = frozenset()  # type: ignore[index]
