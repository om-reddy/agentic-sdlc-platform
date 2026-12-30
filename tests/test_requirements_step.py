"""Tests for the requirements step with the real engine, agent, tools, workspace and database."""

import logging
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agentic_sdlc.agents import ModelOptions, RunEvent, RunLimits, RunSummary
from agentic_sdlc.agents.requirements import PROMPT_VERSION
from agentic_sdlc.domain.models import FeatureRequest, RunFailureReason, RunStatus, StageStatus
from agentic_sdlc.domain.requirements import Requirements
from agentic_sdlc.llm import errors as llm_errors
from agentic_sdlc.llm.errors import (
    LLMConnectionError,
    LLMError,
    LLMOutputTruncatedError,
    LLMRateLimitError,
    LLMRefusalError,
    LLMTimeoutError,
)
from agentic_sdlc.llm.models import TokenUsage
from agentic_sdlc.orchestration.engine import OutputNotSavedError
from agentic_sdlc.orchestration.step import StepContext, StepFailure
from agentic_sdlc.orchestration.steps.requirements import ERROR_CODES, RequirementsStep
from agentic_sdlc.storage.run_store import NotSavedError, RunStore, SaveUncertainError
from agentic_sdlc.storage.schema import UnsupportedDatabaseError
from agentic_sdlc.web.app import create_app
from agentic_sdlc.web.settings import WebSettings
from agentic_sdlc.workspace import WorkspaceError
from ask_helpers import ANSWER, IDEA, INVALID_ANSWER, answer, read, tool_calls
from factories import make_feature_request
from requirements_step_helpers import ScriptedClient, StepWorld
from workspace_helpers import open_descriptors, run_folders

USED = 1_460  # what each scripted answer reports, in all four categories
RESERVED = 11 + 8_000  # 10 counted tokens, 10% margin, and the most output
WORKSPACE = "c" * 32


@pytest.fixture
def world(tmp_path: Path) -> StepWorld:
    return StepWorld(tmp_path)


def context(idea: str = IDEA, allowance: int = 100_000) -> StepContext:
    request: FeatureRequest = make_feature_request(summary=idea)
    return StepContext(request, {}, WORKSPACE, allowance)


class TestSuccess:
    def test_a_run_from_start_to_saved_artifact(self, world: StepWorld) -> None:
        outcome = world.start(read("README.md"), answer())
        assert (outcome.run.status, outcome.cleanup_failed) == (RunStatus.SUCCEEDED, False)
        (artifact,) = world.detail().artifacts
        assert Requirements.model_validate_json(artifact.content or "") == (
            Requirements.model_validate_json(ANSWER)
        )
        assert artifact.title == "Requirements"
        (attempt,) = world.attempts
        assert (attempt.model, attempt.prompt_version) == ("claude-haiku-5-5", PROMPT_VERSION)
        assert world.charges() == [(2 * USED, "measured")]
        assert (attempt.input_tokens, attempt.output_tokens) == (1_624, 1_280)
        assert (attempt.cache_read_input_tokens, attempt.cache_creation_input_tokens) == (10, 6)
        assert run_folders(world.root) == []

    def test_the_agent_gets_the_idea_and_works_in_the_saved_workspace(
        self, world: StepWorld
    ) -> None:
        folders: list[str] = []
        world.during = lambda: folders.extend(folder.name for folder in run_folders(world.root))
        world.start(answer(), title="A short label")
        assert folders == [world.attempts[0].workspace_id]
        assert f"<idea>{IDEA}</idea>" in str(world.client.requests[0].messages)
        assert "A short label" not in str(world.client.requests[0])

    def test_the_events_reach_the_observer_and_agree_with_the_charge(
        self, world: StepWorld
    ) -> None:
        world.start(answer(INVALID_ANSWER), answer())
        summary = world.events[-1]
        assert isinstance(summary, RunSummary)
        assert world.charges() == [(summary.usage.total_tokens, "measured")]

    def test_a_failing_observer_costs_neither_the_result_nor_the_numbers(
        self, world: StepWorld
    ) -> None:
        def broken(event: RunEvent) -> None:
            raise OSError("disk full")

        world.observer = broken
        assert world.start(answer()).run.status is RunStatus.SUCCEEDED
        assert world.charges() == [(USED, "measured")]
        world.start(LLMTimeoutError("x"))
        assert world.charges() == [(RESERVED, "conservative")]


class TestPreparing:
    def test_it_uses_neither_the_client_nor_the_disk(
        self, world: StepWorld, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def forbidden(*_: Any) -> Any:
            raise AssertionError("must not be used")

        monkeypatch.setattr(world.client, "complete", forbidden)
        monkeypatch.setattr(world.client, "count_input_tokens", forbidden)
        run = world.step().prepare(context())
        report = run.usage()
        assert report.usage is not None
        assert (report.usage.total, report.open_reserved_tokens) == (0, 0)
        assert run_folders(world.root) == []

    @pytest.mark.parametrize("idea", ["a\nb", "x" * 501, "hi", "<idea>x</idea>"])
    def test_an_invalid_idea_costs_nothing(self, world: StepWorld, idea: str) -> None:
        with pytest.raises(StepFailure, match="invalid_input"):  # already here, not in execute
            world.step().prepare(context(idea))
        outcome = world.start(summary=idea)
        assert (outcome.run.status, outcome.error_code) == (RunStatus.PAUSED, "invalid_input")
        assert (world.client.paid, world.client.count_requests) == (0, ())
        assert (world.charges(), outcome.cleanup_failed) == ([(0, "measured")], False)

    @pytest.mark.parametrize(("allowance", "limit"), [(50_000, 50_000), (900_000, 100_000)])
    def test_the_smaller_token_limit_counts(
        self, world: StepWorld, allowance: int, limit: int
    ) -> None:
        # Input that leaves exactly one token less than the minimum for an answer.
        counted = (limit - 2_000) * 10 // 11 + 1
        world.client = ScriptedClient([], [counted])
        run = world.step().prepare(context(allowance=allowance))
        with pytest.raises(StepFailure) as caught:
            run.execute()
        assert (caught.value.error_code, caught.value.token_limit_reached) == ("limit_tokens", True)
        world.client = ScriptedClient([answer()], [counted - 1])
        step = world.step()
        step.clean_up(WORKSPACE)
        step.prepare(context(allowance=allowance)).execute()
        step.clean_up(WORKSPACE)


class TestFailures:
    @pytest.mark.parametrize(
        ("script", "code", "paid", "charge"),
        [
            ([LLMRateLimitError("x")], "llm_rate_limit", 1, (RESERVED, "conservative")),
            ([LLMTimeoutError("x")], "llm_timeout", 1, (RESERVED, "conservative")),
            (
                [read("README.md"), LLMConnectionError("x")],
                "llm_connection",
                2,
                (USED + RESERVED, "conservative"),
            ),
            (
                [LLMRefusalError("x", usage=TokenUsage(input_tokens=900, output_tokens=1))],
                "llm_refusal",
                1,
                (901, "measured"),
            ),
            (
                [LLMOutputTruncatedError("x", usage=TokenUsage(input_tokens=9, output_tokens=8))],
                "llm_output_truncated",
                1,
                (17, "measured"),
            ),
            (
                [answer(usage=TokenUsage(input_tokens=0, output_tokens=0))],
                "llm_invalid_response",
                1,
                (RESERVED, "conservative"),
            ),
            ([answer(INVALID_ANSWER)] * 2, "invalid_output", 2, (2 * USED, "measured")),
            (
                [tool_calls(*[("read_file", {"path": "../x"})] * 3)],
                "limit_blocked_paths",
                1,
                (USED, "measured"),
            ),
        ],
        ids=lambda value: value if isinstance(value, str) else "",
    )
    def test_each_one_pauses_the_run_with_its_code_and_charge(
        self, world: StepWorld, script: list[Any], code: str, paid: int, charge: tuple[int, str]
    ) -> None:
        outcome = world.start(*script)
        assert (outcome.run.status, outcome.error_code) == (RunStatus.PAUSED, code)
        assert (outcome.error_type, outcome.cleanup_failed) == (None, False)
        assert (world.client.paid, world.charges()) == (paid, [charge])
        assert run_folders(world.root) == []
        assert world.resume(answer()).run.status is RunStatus.SUCCEEDED
        assert world.charges() == [charge, (USED, "measured")]

    def test_a_failed_token_count_costs_nothing(self, world: StepWorld) -> None:
        assert world.start(counts=[LLMConnectionError("x")]).error_code == "llm_connection"
        assert (world.client.paid, world.charges()) == (0, [(0, "measured")])

    def test_every_error_of_the_client_has_its_own_code(self) -> None:
        classes = {
            value
            for value in vars(llm_errors).values()
            if isinstance(value, type) and issubclass(value, LLMError)
        }
        assert classes <= ERROR_CODES.keys()
        assert len(set(ERROR_CODES.values())) == len(ERROR_CODES)

    def test_an_unexpected_error_is_the_engines_and_keeps_the_usage(
        self, world: StepWorld, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken(*_: Any) -> Any:
            raise RuntimeError("s3cret-marker")

        monkeypatch.setattr("agentic_sdlc.workspace.files.ProjectFiles.read_text", broken)
        outcome = world.start(read("README.md"))
        assert (outcome.error_code, outcome.error_type) == ("internal_error", "ToolExecutionError")
        assert world.charges() == [(USED, "measured")]


class TestBudget:
    def test_input_that_does_not_fit_sends_no_paid_request(self, world: StepWorld) -> None:
        outcome = world.start(counts=[99_000])
        assert (outcome.run.status, outcome.error_code) == (RunStatus.PAUSED, "limit_tokens")
        assert (world.client.paid, world.charges()) == (0, [(0, "measured")])

    def test_a_whole_budget_that_is_too_small_ends_the_run(self, world: StepWorld) -> None:
        outcome = world.start(counts=[9_500], token_budget=10_000)
        assert outcome.run.failure_reason is RunFailureReason.BUDGET_EXHAUSTED
        assert world.client.paid == 0

    def test_usage_above_the_reservation_and_the_whole_budget_is_charged_in_full(
        self, world: StepWorld
    ) -> None:
        much = TokenUsage(input_tokens=250_000, output_tokens=9_000)
        outcome = world.start(answer(INVALID_ANSWER, usage=much), answer())
        assert outcome.run.failure_reason is RunFailureReason.BUDGET_EXHAUSTED
        assert (world.client.paid, world.charges()) == (1, [(259_000, "measured")])
        again = world.resume(answer())  # a finished run is only returned
        assert (again.run.status, world.client.paid) == (RunStatus.FAILED, 0)

    def test_a_valid_answer_above_the_budget_is_kept_and_charged_in_full(
        self, world: StepWorld
    ) -> None:
        much = TokenUsage(input_tokens=250_000, output_tokens=9_000)
        assert world.start(answer(usage=much)).run.status is RunStatus.SUCCEEDED
        assert world.charges() == [(259_000, "measured")]

    def test_open_reservations_reduce_what_later_attempts_get(self, world: StepWorld) -> None:
        world.start(LLMTimeoutError("x"), token_budget=20_000)
        world.resume(LLMTimeoutError("x"))
        assert world.attempts[1].allowance_tokens == 20_000 - RESERVED
        outcome = world.resume(LLMTimeoutError("x"))
        assert sum(charge or 0 for charge, _ in world.charges()) <= 20_000
        assert outcome.run.failure_reason is not None


class TestInterruption:
    @pytest.mark.parametrize(
        ("script", "charge"),
        [
            ([KeyboardInterrupt()], RESERVED),
            ([read("README.md"), KeyboardInterrupt()], USED + RESERVED),
        ],
    )
    def test_ctrl_c_in_a_request_charges_it_and_the_run_can_continue(
        self, world: StepWorld, script: list[Any], charge: int
    ) -> None:
        with pytest.raises(KeyboardInterrupt):
            world.start(*script)
        assert world.attempts[0].status is StageStatus.INTERRUPTED
        assert world.charges() == [(charge, "conservative")]
        assert run_folders(world.root) == []
        assert world.resume(answer()).run.status is RunStatus.SUCCEEDED

    def test_ctrl_c_in_the_observer_keeps_the_measured_usage(self, world: StepWorld) -> None:
        def interrupted(event: RunEvent) -> None:
            raise KeyboardInterrupt

        world.observer = interrupted
        with pytest.raises(KeyboardInterrupt):
            world.start(answer())
        assert world.charges() == [(USED, "measured")]

    @pytest.mark.parametrize("position", ["before", "after"])
    def test_ctrl_c_while_the_workspace_is_created_costs_nothing_and_leaves_nothing(
        self, world: StepWorld, monkeypatch: pytest.MonkeyPatch, position: str
    ) -> None:
        real: Callable[..., Any] = world.workspaces.create_run

        def interrupted(run_id: str) -> Any:
            if position == "before":
                raise KeyboardInterrupt
            self.left = real(run_id)
            self.left.__enter__()  # the folder exists, but the step never hears of it
            raise KeyboardInterrupt

        monkeypatch.setattr(world.workspaces, "create_run", interrupted)
        with pytest.raises(KeyboardInterrupt):
            world.start(answer())
        assert (world.client.paid, world.charges()) == (0, [(0, "measured")])
        assert run_folders(world.root) == []

    left: Any = None


class TestSaving:
    def test_the_workspace_is_deleted_only_after_the_result_is_saved(
        self, world: StepWorld, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        order: list[tuple[str, int]] = []
        real_save, real_clean = RunStore.complete_attempt, type(world.step()).clean_up

        def save(store: RunStore, done: Any) -> Any:
            order.append(("save", len(run_folders(world.root))))
            return real_save(store, done)

        def clean(step: Any, workspace_id: str) -> None:
            order.append(("clean", len(run_folders(world.root))))
            real_clean(step, workspace_id)

        monkeypatch.setattr(RunStore, "complete_attempt", save)
        monkeypatch.setattr(type(world.step()), "clean_up", clean)
        world.start(answer())
        assert order == [("save", 1), ("clean", 1)]
        assert run_folders(world.root) == []

    @pytest.mark.parametrize(
        ("error", "certain"), [(NotSavedError("x"), True), (SaveUncertainError("x"), False)]
    )
    def test_an_unsaved_result_is_handed_over_and_the_agent_never_repeated(
        self, world: StepWorld, monkeypatch: pytest.MonkeyPatch, error: Exception, certain: bool
    ) -> None:
        def fail(*_: Any) -> Any:
            raise error

        monkeypatch.setattr(RunStore, "complete_attempt", fail)
        with pytest.raises(OutputNotSavedError) as caught:
            world.start(answer(), answer())
        assert caught.value.certain is certain
        assert Requirements.model_validate_json(caught.value.artifact.content)
        assert world.client.paid == 1
        assert run_folders(world.root) == []

    def test_a_completed_step_never_sends_another_request(self, world: StepWorld) -> None:
        world.start(answer())
        assert world.resume().run.status is RunStatus.SUCCEEDED
        assert (world.client.paid, world.client.count_requests) == (0, ())


class TestWorkspaceOwnership:
    def test_an_existing_folder_is_refused_and_not_deleted(
        self, world: StepWorld, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        folder = world.root / ".workspaces" / WORKSPACE
        folder.mkdir(parents=True)
        folder.parent.chmod(0o700)
        (folder / ".owner").write_text(WORKSPACE)  # even if it looks like the attempt's own
        step = world.step()
        run = step.prepare(context())
        with pytest.raises(StepFailure, match="workspace_exists"):
            run.execute()
        step.clean_up(WORKSPACE)
        assert (folder / ".owner").is_file()
        assert (world.client.paid, world.client.count_requests) == (0, ())

    def test_a_prepared_attempt_deletes_nothing(self, world: StepWorld) -> None:
        folder = world.root / ".workspaces" / WORKSPACE
        folder.mkdir(parents=True)
        step = world.step()
        step.prepare(context())
        step.clean_up(WORKSPACE)
        assert folder.is_dir()

    def test_recovery_deletes_only_a_folder_with_proof(self, world: StepWorld) -> None:
        open_run = world.workspaces.create_run(WORKSPACE)
        open_run.__enter__()
        folder = world.root / ".workspaces" / WORKSPACE
        owner = (folder / ".owner").read_text()
        (folder / ".owner").write_text("d" * 32)
        with pytest.raises(WorkspaceError):
            world.step().clean_up(WORKSPACE)
        assert (folder / "project").is_dir()
        (folder / ".owner").write_text(owner)
        world.step().clean_up(WORKSPACE)
        assert run_folders(world.root) == []
        world.step().clean_up(WORKSPACE)  # a missing one is fine
        open_run.__exit__(None, None, None)

    def test_a_replaced_folder_is_reported_and_kept_but_the_result_counts(
        self, world: StepWorld
    ) -> None:
        def replace(event: RunEvent) -> None:
            if isinstance(event, RunSummary):
                (folder,) = run_folders(world.root)
                folder.rename(world.root / "moved")
                (folder / "keep").mkdir(parents=True)

        world.observer = replace
        outcome = world.start(answer())
        assert (outcome.run.status, outcome.cleanup_failed) == (RunStatus.SUCCEEDED, True)
        (folder,) = run_folders(world.root)
        assert (folder / "keep").is_dir()

    def test_the_folders_of_other_runs_are_not_touched(self, world: StepWorld) -> None:
        with world.workspaces.create_run() as other:
            world.start(LLMTimeoutError("x"))
            world.resume(answer())
            assert [f.name for f in run_folders(world.root)] == [other.run_id]

    def test_no_file_stays_open(self, world: StepWorld) -> None:
        before = open_descriptors()
        world.start(LLMTimeoutError("x"))
        with pytest.raises(KeyboardInterrupt):
            world.resume(KeyboardInterrupt())
        world.resume(answer())
        assert open_descriptors() == before

    def test_a_missing_project_costs_nothing(self, world: StepWorld) -> None:
        (world.root / "examples").rename(world.root / "gone")
        assert world.start(answer()).error_code == "workspace_error"
        assert (world.client.paid, world.charges()) == (0, [(0, "measured")])


class TestPrivacy:
    MARKERS = ("idea-s3cret", "file-s3cret", "answer-s3cret", "error-s3cret")

    def run_everything(self, world: StepWorld) -> list[str]:
        """Runs that end in many ways, with a marker in every text that isn't ours."""
        idea, file, output, error = self.MARKERS
        (world.root / "examples" / "acme-bookstore" / "note.md").write_text(file)
        good = answer(ANSWER.replace("Signed-in", output))
        bad = answer(INVALID_ANSWER.replace("Signed-in", output))
        scripts: list[list[Any]] = [
            [read("note.md"), good],
            [read("note.md"), bad, bad],
            [LLMRefusalError(error)],
            [tool_calls((output, {"path": output}))],
        ]
        texts, runs = [], []
        for script in scripts:
            texts.append(repr(world.start(*script, summary=f"A wishlist {idea}")))
            runs.append(world.run_id)
        texts.append(repr(world.start(summary=f"{idea}\n")))
        assert len(set(runs)) == 4
        return [*texts, repr(world.events)]

    def test_no_content_gets_into_logs_messages_or_events(
        self,
        world: StepWorld,
        caplog: pytest.LogCaptureFixture,
        capfd: pytest.CaptureFixture[str],
    ) -> None:
        caplog.set_level(logging.DEBUG)
        texts = self.run_everything(world)
        printed = capfd.readouterr()
        for marker in self.MARKERS:
            assert marker not in "".join(texts) + caplog.text + printed.out + printed.err
        assert "attempt started" in caplog.text

    def test_the_database_has_the_idea_and_the_result_only_where_they_belong(
        self, world: StepWorld
    ) -> None:
        self.run_everything(world)
        found = set()
        conn = sqlite3.connect(world.path)
        tables = [
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        ]
        for table in tables:
            rows = conn.execute(f'SELECT * FROM "{table}"')
            names = [column[0] for column in rows.description]
            for row in rows:
                for name, value in zip(names, row, strict=True):
                    found |= {(table, name, m) for m in self.MARKERS if m in str(value)}
        conn.close()
        assert found == {
            ("feature_requests", "summary", "idea-s3cret"),
            ("artifacts", "content", "answer-s3cret"),
        }

    def test_the_website_refuses_the_database_and_shows_nothing_of_it(
        self, world: StepWorld
    ) -> None:
        world.start(answer(), summary="A wishlist idea-s3cret")
        for seed in (True, False):
            app = create_app(WebSettings(database_path=world.path, seed_demo_data=seed))
            with pytest.raises(UnsupportedDatabaseError) as caught, TestClient(app):
                pytest.fail("the website must not start")
            assert "s3cret" not in str(caught.value)
        assert world.detail().run.status is RunStatus.SUCCEEDED


class TestCompatibility:
    def test_another_prompt_and_model_can_continue_a_run_and_are_saved_with_the_attempt(
        self, world: StepWorld, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        world.start(LLMTimeoutError("x"))
        monkeypatch.setattr(RequirementsStep, "prompt_version", "requirements-v9")
        world.model = ModelOptions(model="claude-sonnet-5-6", max_tokens=8_000)
        outcome = world.resume(answer(model="claude-sonnet-5-6"))
        assert outcome.run.status is RunStatus.SUCCEEDED
        assert world.client.requests[0].model == "claude-sonnet-5-6"
        saved = [(attempt.prompt_version, attempt.model) for attempt in world.attempts]
        assert saved == [(PROMPT_VERSION, None), ("requirements-v9", "claude-sonnet-5-6")]


class TestLimitsOfAnAttempt:
    def test_the_configured_limits_reach_the_agent(self, world: StepWorld) -> None:
        world.limits = RunLimits(max_tool_calls=1, max_estimated_tokens=30_000)
        outcome = world.start(read("README.md", "README.md"), token_budget=30_000)
        # Not the token limit, so the run can continue although the attempt had the whole budget.
        assert (outcome.run.status, outcome.error_code) == (RunStatus.PAUSED, "limit_tool_calls")
        assert world.attempts[0].allowance_tokens == 30_000
