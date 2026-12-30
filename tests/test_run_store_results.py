"""Tests for completing attempts with an artifact, and for marking a run as damaged."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from agentic_sdlc.domain.models import (
    ChargeBasis,
    RunFailureReason,
    RunStatus,
    Stage,
    StageStatus,
    WorkflowRun,
    hash_content,
)
from agentic_sdlc.storage import run_store
from agentic_sdlc.storage.database import connect
from agentic_sdlc.storage.run_store import (
    NotSavedError,
    RunNotFoundError,
    RunStore,
    StateConflictError,
    StoredDataError,
)
from agentic_sdlc.storage.schema import DatabaseKind, open_database
from factories import (
    DESIGN,
    T0,
    make_complete,
    make_counts,
    make_new_artifact,
    make_new_attempt,
    make_new_run,
    make_stop,
)
from test_run_store import content, run_sql
from test_run_store_attempts import Clock, read, spend, start


@pytest.fixture
def path(tmp_path: Path) -> Path:
    file = tmp_path / "live.sqlite3"
    open_database(file, DatabaseKind.LIVE).close()
    return file


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def store(path: Path, clock: Clock) -> RunStore:
    """A store with a new run, so only the work after intake is left."""
    created = RunStore(path, clock=clock, wait_seconds=0.05)
    created.create_run(make_new_run())
    return created


@pytest.fixture
def unprotected(path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The store accepts a changed schema, so a test can remove a rule and damage a record."""
    monkeypatch.setattr(run_store, "require_current_database", lambda conn, kind: None)
    monkeypatch.setattr(run_store, "open_existing_database", lambda file, *_, **__: connect(file))
    return path


@pytest.fixture
def started(store: RunStore) -> RunStore:
    """The first attempt at the requirements step is running."""
    start(store)
    return store


@pytest.fixture
def designing(started: RunStore) -> RunStore:
    """Requirements are done (``art_1``), and the design step (``att_2``) is running."""
    started.complete_attempt(make_complete(last_step=False))
    start(started, 2, stage=Stage.DESIGN, attempt=1)
    return started


def links(file: Path) -> list[tuple[Any, ...]]:
    return content(file)["artifact_links"]


class TestComplete:
    def test_the_last_step_saves_everything_and_finishes_the_run(self, started: RunStore) -> None:
        usage = make_counts(10, 20, 40, 80)
        run = started.complete_attempt(make_complete(usage=usage))
        detail = read(started)
        assert detail.run == run
        assert (run.status, run.failure_reason) == (RunStatus.SUCCEEDED, None)
        assert run.finished_at == run.updated_at
        assert (run.input_tokens, run.output_tokens) == (130, 20)

        attempt = detail.stages[-1]
        assert (attempt.status, attempt.error_code) == (StageStatus.SUCCEEDED, None)
        assert attempt.model == "test-model"
        assert (attempt.charged_tokens, attempt.charge_basis) == (150, ChargeBasis.MEASURED)

        (artifact,) = detail.artifacts
        assert (artifact.id, artifact.execution_id, artifact.stage) == (
            "art_1",
            "att_1",
            Stage.REQUIREMENTS,
        )
        assert artifact.feature_request_id == detail.feature_request.id
        assert (artifact.content_version, artifact.schema_version) == (1, "requirements/1")
        assert artifact.created_at == attempt.finished_at == run.finished_at

    def test_the_run_continues_if_steps_remain(self, started: RunStore) -> None:
        run = started.complete_attempt(make_complete(last_step=False))
        assert (run.status, run.finished_at) == (RunStatus.RUNNING, None)
        assert start(started, 2, stage=Stage.DESIGN, attempt=1).allowance_tokens == 100_000

    @pytest.mark.parametrize(
        "text",
        [
            "plain",
            " spaces \n\n",
            "Zoë 日本語 🎉",
            "e\u0301 and é",
            "line\r\nend",
            "zero\x00byte",
            "'; DROP",
        ],
        ids=ascii,
    )
    def test_the_hash_belongs_to_exactly_the_stored_text(
        self,
        path: Path,
        started: RunStore,
        text: str,
    ) -> None:
        started.complete_attempt(make_complete(artifact={"content": text}))
        conn = connect(path, read_only=True)
        stored, digest = conn.execute("SELECT content, content_sha256 FROM artifacts").fetchone()
        conn.close()
        assert stored == text
        assert digest == hash_content(stored)

    @pytest.mark.parametrize(
        ("usage", "open_reserved", "charge"),
        [(make_counts(500), 9_000, 9_500), (make_counts(500), None, 100_000)],
    )
    def test_an_answer_with_incomplete_usage_is_saved(
        self, started: RunStore, usage: Any, open_reserved: int | None, charge: int
    ) -> None:
        run = started.complete_attempt(make_complete(usage=usage, open_reserved=open_reserved))
        assert run.status is RunStatus.SUCCEEDED
        attempt = read(started).stages[-1]
        assert (attempt.charged_tokens, attempt.charge_basis) == (charge, ChargeBasis.CONSERVATIVE)

    @pytest.mark.parametrize(
        ("used", "last_step", "status"),
        [
            (198_000, False, RunStatus.RUNNING),
            (198_001, False, RunStatus.FAILED),
            (250_000, False, RunStatus.FAILED),
            (250_000, True, RunStatus.SUCCEEDED),
        ],
    )
    def test_the_budget_decides_only_if_steps_remain(
        self, started: RunStore, used: int, last_step: bool, status: RunStatus
    ) -> None:
        done = make_complete(usage=make_counts(used), last_step=last_step)
        run = started.complete_attempt(done)
        assert run.status is status
        failed = status is RunStatus.FAILED
        assert run.failure_reason is (RunFailureReason.BUDGET_EXHAUSTED if failed else None)
        detail = read(started)
        assert len(detail.artifacts) == 1  # what was paid for is kept in every case
        assert detail.stages[-1].status is StageStatus.SUCCEEDED

    def test_earlier_attempts_count_towards_the_budget(self, store: RunStore) -> None:
        spend(store, 1, 150_000)
        start(store, 2)
        done = make_complete(2, usage=make_counts(48_001), last_step=False)
        assert store.complete_attempt(done).status is RunStatus.FAILED

    def test_a_completed_step_never_starts_again(self, started: RunStore) -> None:
        started.complete_attempt(make_complete(last_step=False))
        with pytest.raises(StateConflictError, match="already succeeded"):
            started.start_attempt(make_new_attempt(2))


class TestLineage:
    def test_the_parents_are_saved(self, path: Path, designing: RunStore) -> None:
        done = make_complete(2, artifact={**DESIGN, "derived_from": ("art_1",)})
        designing.complete_attempt(done)
        assert links(path) == [("art_2", "art_1", "fr_test", "derived_from")]
        assert [a.id for a in read(designing).artifacts] == ["art_1", "art_2"]

    def test_no_parents_is_allowed(self, path: Path, designing: RunStore) -> None:
        designing.complete_attempt(make_complete(2, artifact=DESIGN))
        assert links(path) == []

    @pytest.mark.parametrize("parents", [("nope",), ("art_1", "nope"), ("art_other",)])
    def test_an_unknown_parent_is_refused(
        self,
        path: Path,
        designing: RunStore,
        parents: tuple[str, ...],
    ) -> None:
        other = {"run_id": "r2", "feature_request_id": "f2", "intake_attempt_id": "a2"}
        designing.create_run(make_new_run(**other))
        start(designing, 9, run_id="r2", attempt=1)
        designing.complete_attempt(make_complete(9, artifact={"artifact_id": "art_other"}))
        before = content(path)
        done = make_complete(2, artifact={**DESIGN, "derived_from": parents})
        with pytest.raises(StateConflictError, match="parent"):
            designing.complete_attempt(done)
        assert content(path) == before

    @pytest.mark.parametrize("parents", [("a", "a"), ("art_1",), ("",)])
    def test_invalid_parents(self, parents: tuple[str, ...]) -> None:
        with pytest.raises(ValidationError):
            make_new_artifact(artifact_id="art_1", derived_from=parents)


class TestCompleteIsRefused:
    def test_an_unknown_attempt(self, store: RunStore) -> None:
        with pytest.raises(RunNotFoundError):
            store.complete_attempt(make_complete())

    def test_a_stopped_attempt(self, path: Path, started: RunStore) -> None:
        usage = make_counts(1_000, 500)
        started.stop_attempt(make_stop(usage=usage, open_reserved=0, model="test-model"))
        before = content(path)
        with pytest.raises(StateConflictError, match="another way"):
            started.complete_attempt(make_complete())
        assert content(path) == before

    def test_a_second_artifact_of_the_same_type(
        self,
        path: Path,
        designing: RunStore,
    ) -> None:
        before = content(path)
        with pytest.raises(StateConflictError, match="of type requirements"):
            designing.complete_attempt(make_complete(2, artifact={"artifact_id": "new"}))
        assert content(path) == before

    def test_an_artifact_id_that_is_in_use(
        self,
        path: Path,
        designing: RunStore,
    ) -> None:
        before = content(path)
        with pytest.raises(NotSavedError):
            designing.complete_attempt(
                make_complete(2, artifact={**DESIGN, "artifact_id": "art_1"})
            )
        assert content(path) == before

    @pytest.mark.parametrize(
        "change",
        [{"content": ""}, {"content": "\ud800"}, {"content_sha256": "0" * 64}, {"version": 2}],
        ids=ascii,
    )
    def test_invalid_input(self, change: dict[str, Any]) -> None:
        with pytest.raises(ValidationError) as caught:
            make_new_artifact(**change)
        assert "wishlist" not in str(caught.value)


class TestAfterEveryLaterOutcome:
    """Repeating an earlier end, whatever a later attempt has done to the run."""

    @pytest.mark.parametrize("later", ["running", "paused", "failed", "succeeded", "damaged"])
    def test_the_end_that_continued_the_run_is_confirmed(
        self, path: Path, designing: RunStore, later: str
    ) -> None:
        if later == "succeeded":
            designing.complete_attempt(make_complete(2, artifact=DESIGN))
        elif later != "running":
            used = 200_000 if later == "failed" else 1
            designing.stop_attempt(make_stop(2, usage=make_counts(used), open_reserved=0))
        if later == "damaged":
            designing.mark_run_damaged("run_live", expected=RunStatus.PAUSED)
        before = content(path)
        run = designing.complete_attempt(make_complete(last_step=False))
        assert run.status == ("failed" if later == "damaged" else later)
        # An end that would have finished the run can't be followed by another attempt.
        with pytest.raises(StateConflictError, match="doesn't match"):
            designing.complete_attempt(make_complete(last_step=True))
        assert content(path) == before


class TestCompleteAgain:
    DONE = make_complete(2, artifact={**DESIGN, "derived_from": ("art_1",)})

    def test_the_same_result_changes_nothing(
        self,
        path: Path,
        designing: RunStore,
    ) -> None:
        run = designing.complete_attempt(self.DONE)
        before = content(path)
        assert designing.complete_attempt(self.DONE) == run
        assert content(path) == before

    @pytest.mark.parametrize(
        "change",
        [
            {"content": "other"},
            {"title": "other"},
            {"schema_version": "design/2"},
            {"artifact_id": "other"},
            {"artifact_type": "code_diff"},
            {"derived_from": ()},
        ],
        ids=str,
    )
    def test_another_artifact_is_refused(
        self,
        path: Path,
        designing: RunStore,
        change: dict[str, Any],
    ) -> None:
        designing.complete_attempt(self.DONE)
        before = content(path)
        artifact = {**DESIGN, "derived_from": ("art_1",), **change}
        with pytest.raises(StateConflictError, match="another way"):
            designing.complete_attempt(make_complete(2, artifact=artifact))
        assert content(path) == before

    @pytest.mark.parametrize(
        "change", [{"model": "other"}, {"usage": make_counts(1_001, 500)}, {"open_reserved": 1}]
    )
    def test_another_end_is_refused(self, started: RunStore, change: dict[str, Any]) -> None:
        started.complete_attempt(make_complete())
        with pytest.raises(StateConflictError, match="another way"):
            started.complete_attempt(make_complete(**change))

    @pytest.mark.parametrize("last_step", [True, False])
    def test_another_claim_about_the_last_step_is_refused(
        self, started: RunStore, last_step: bool
    ) -> None:
        started.complete_attempt(make_complete(last_step=last_step))
        with pytest.raises(StateConflictError, match="doesn't match"):
            started.complete_attempt(make_complete(last_step=not last_step))

    def test_it_is_recognized_after_the_run_has_moved_on(
        self,
        path: Path,
        designing: RunStore,
    ) -> None:
        first = make_complete(last_step=False)
        before = content(path)
        assert designing.complete_attempt(first).status is RunStatus.RUNNING
        designing.complete_attempt(self.DONE)
        assert designing.complete_attempt(first).status is RunStatus.SUCCEEDED
        assert content(path)["artifacts"][0] == before["artifacts"][0]
        with pytest.raises(StateConflictError, match="doesn't match"):
            designing.complete_attempt(make_complete(last_step=True))

    def test_damaged_content_is_not_confirmed(self, unprotected: Path, started: RunStore) -> None:
        # The hash still fits the original text, but the text is no longer the same.
        started.complete_attempt(make_complete())
        run_sql(unprotected, "DROP TRIGGER artifacts_no_update")
        run_sql(unprotected, "UPDATE artifacts SET content = 'damaged'")
        with pytest.raises(StateConflictError, match="another way"):
            started.complete_attempt(make_complete())

    def test_an_invalid_link_is_reported(self, unprotected: Path, designing: RunStore) -> None:
        designing.complete_attempt(self.DONE)
        run_sql(unprotected, "DROP TRIGGER links_no_update")
        conn = connect(unprotected)
        conn.execute("PRAGMA ignore_check_constraints = ON")
        conn.execute("UPDATE artifact_links SET relation = 'secret'")
        conn.commit()
        conn.close()
        with pytest.raises(StoredDataError) as caught:
            designing.complete_attempt(self.DONE)
        assert "secret" not in str(caught.value)
        assert caught.value.__context__ is None


class TestMarkDamaged:
    def test_a_paused_run(self, store: RunStore) -> None:
        spend(store, 1, 10)
        run = store.mark_run_damaged("run_live", expected=RunStatus.PAUSED)
        assert read(store).run == run
        assert run.status is RunStatus.FAILED
        assert run.failure_reason is RunFailureReason.DAMAGED_DATA
        assert run.finished_at == run.updated_at
        assert run.input_tokens == 10
        with pytest.raises(StateConflictError, match="run is failed"):
            store.start_attempt(make_new_attempt(2))

    def test_a_running_run_between_two_steps(self, path: Path, started: RunStore) -> None:
        started.complete_attempt(make_complete(last_step=False))
        started.mark_run_damaged("run_live", expected=RunStatus.RUNNING)
        before = content(path)
        for expected in (RunStatus.RUNNING, RunStatus.PAUSED):  # already marked, so confirmed
            started.mark_run_damaged("run_live", expected=expected)
        assert content(path) == before
        assert len(before["artifacts"]) == 1  # nothing is removed

    def test_the_end_of_an_attempt_is_still_recognized_afterwards(self, store: RunStore) -> None:
        start(store, agent_token_limit=200_000)
        stop = make_stop(usage=make_counts(1), open_reserved=0)
        store.stop_attempt(stop)
        store.mark_run_damaged("run_live", expected=RunStatus.PAUSED)
        assert store.stop_attempt(stop).failure_reason is RunFailureReason.DAMAGED_DATA
        # This stop would have failed the run by itself, so it can't be the stored one.
        other = make_stop(usage=make_counts(1), open_reserved=0, token_limit_reached=True)
        with pytest.raises(StateConflictError, match="doesn't match"):
            store.stop_attempt(other)

    @pytest.mark.parametrize(
        "change",
        ["input_tokens = 7", "output_tokens = 7"],
    )
    @pytest.mark.parametrize("ending", ["stop", "complete"])
    def test_a_marked_run_that_differs_otherwise_is_not_confirmed(
        self, path: Path, started: RunStore, ending: str, change: str
    ) -> None:
        # Marking changes only a few fields, so the rest must still be what the end has saved.
        stop = make_stop(usage=make_counts(1), open_reserved=0)
        done = make_complete(last_step=False)

        def end() -> WorkflowRun:
            stopping = ending == "stop"
            return started.stop_attempt(stop) if stopping else started.complete_attempt(done)

        before = end()
        run_sql(path, f"UPDATE workflow_runs SET {change}")
        started.mark_run_damaged("run_live", expected=before.status)  # type: ignore[arg-type]
        with pytest.raises(StateConflictError, match="doesn't match"):
            end()

    @pytest.mark.parametrize("last_step", [True, False])
    def test_a_result_is_confirmed_after_the_mark_only_if_it_left_the_run_unfinished(
        self, started: RunStore, last_step: bool
    ) -> None:
        started.complete_attempt(make_complete(last_step=False))
        started.mark_run_damaged("run_live", expected=RunStatus.RUNNING)
        if last_step:
            with pytest.raises(StateConflictError, match="doesn't match"):
                started.complete_attempt(make_complete(last_step=True))
        else:
            run = started.complete_attempt(make_complete(last_step=False))
            assert run.failure_reason is RunFailureReason.DAMAGED_DATA

    def test_a_running_attempt_must_be_stopped_first(
        self,
        path: Path,
        started: RunStore,
    ) -> None:
        before = content(path)
        with pytest.raises(StateConflictError, match="still running"):
            started.mark_run_damaged("run_live", expected=RunStatus.RUNNING)
        assert content(path) == before

    @pytest.mark.parametrize("outcome", ["running", "succeeded", "failed"])
    def test_another_state_is_refused(
        self,
        path: Path,
        store: RunStore,
        outcome: str,
    ) -> None:
        if outcome == "succeeded":
            start(store)
            store.complete_attempt(make_complete())
        if outcome == "failed":
            spend(store, 1, 200_000)
        before = content(path)
        with pytest.raises(StateConflictError, match=f"run is {outcome}, not paused"):
            store.mark_run_damaged("run_live", expected=RunStatus.PAUSED)
        assert content(path) == before

    def test_only_an_unfinished_state_can_be_expected(self, store: RunStore) -> None:
        finished: Any = RunStatus.SUCCEEDED
        with pytest.raises(ValueError, match="running or paused"):
            store.mark_run_damaged("run_live", expected=finished)

    def test_an_unknown_run(self, store: RunStore) -> None:
        with pytest.raises(RunNotFoundError):
            store.mark_run_damaged("nope", expected=RunStatus.RUNNING)


def test_the_time_of_an_artifact_counts_for_the_next_time(store: RunStore, clock: Clock) -> None:
    start(store)
    store.complete_attempt(make_complete(last_step=False))
    detail = read(store)
    late = detail.artifacts[0].model_copy(update={"created_at": clock.now.replace(year=2030)})
    changed = detail.model_copy(update={"artifacts": (late,)})
    assert run_store._next_time(changed, T0) > late.created_at
