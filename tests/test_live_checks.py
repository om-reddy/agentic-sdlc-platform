"""Offline tests of the live test's own checks, so that a live pass means what it says."""

import json
from pathlib import Path
from typing import Any

import pytest

from agentic_sdlc.agents import Requirements
from agentic_sdlc.agents.requirements import REQUIREMENTS_PROMPT
from agentic_sdlc.llm.errors import LLMServiceError
from agentic_sdlc.llm.models import (
    ConversationItem,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    MessageRole,
    TokenUsage,
    ToolResult,
    ToolResults,
)
from ask_helpers import IDEA, PROJECT_ROOT, Factory, answer, read, requirements, tool_calls
from live_checks import (
    MAX_ESTIMATED_TOKENS,
    SYNTHETIC_LIMIT,
    SYNTHETIC_RULE,
    RecordingClient,
    _read_the_rule,
    _replayed,
    add_synthetic_rule,
    is_grounded,
    run_live_check,
)

HAS_37 = "a signed-in customer has 37 saved books"


def criterion(given: str, when: str, then: str) -> dict[str, Any]:
    return {"given": given, "when": when, "then": then, "assumption_labels": []}


def with_criterion(given: str, when: str, then: str) -> dict[str, Any]:
    story = requirements()["user_stories"][0] | {
        "acceptance_criteria": [criterion(given, when, then)]
    }
    return requirements(assumptions=[], user_stories=[story])


GROUNDED = with_criterion(HAS_37, "they try to save another book", "the book is not saved")


def check(data: dict[str, Any]) -> bool:
    return is_grounded(Requirements.model_validate_json(json.dumps(data)))


class TestGrounding:
    @pytest.mark.parametrize(
        ("given", "when", "then"),
        [
            (HAS_37, "they try to save another book", "the book is not saved"),
            (HAS_37, "they save a 38th book", "the system rejects it and explains the limit"),
            ("a wishlist with thirty-seven books", "a customer adds one more", "it is refused"),
            ("a customer with 37 books on the wishlist", "they add a book", "it can’t be added"),
            ("a signed-in customer", "they save books", "the wishlist holds at most 37 books"),
            ("a signed-in customer", "they save books", "they can save up to 37 different books"),
            ("a signed-in customer", "they save books", "they cannot save more than 37 books"),
            ("a full wishlist", "they save a book", "a message states the limit of 37 books"),
            ("a full wishlist", "they save a book", "a message states the 37-book limit"),
        ],
    )
    def test_accepts_the_limit_and_its_boundary(self, given: str, when: str, then: str) -> None:
        assert check(with_criterion(given, when, then))

    @pytest.mark.parametrize(
        ("given", "when", "then"),
        [
            # The number is there, but doesn't mean the limit.
            (HAS_37, "they open the wishlist", "all 37 books are shown"),
            (HAS_37, "they remove one book", "it is not shown"),
            (HAS_37, "they save another book", "the 38th book is saved without a limit"),
            ("a customer has fewer than 37 saved books", "they save one", "it is not refused"),
            ("a signed-in customer", "they save books", "they can save at least 37 books"),
            ("a signed-in customer", "they save books", "they can save more than 37 books"),
            # A limit on something else.
            ("a wishlist", "they move it to the cart", "the cart holds at most 37 copies"),
            ("a wishlist", "37 days have passed", "the saved book is not shown"),
            ("a cart", "they fill it", "it holds at most 37 books"),
            # Another number.
            ("a signed-in customer", "they save books", "they can save at most 137 books"),
            ("a signed-in customer", "they save books", "they can save at most 370 books"),
            ("a saved book at $37", "they save another", "it is not added"),
            ("a signed-in customer", "they save books", "they can save at most 37.5 books"),
        ],
    )
    def test_the_number_alone_is_not_enough(self, given: str, when: str, then: str) -> None:
        assert not check(with_criterion(given, when, then))

    def test_only_stories_and_criteria_count(self) -> None:
        text = "A customer can save at most 37 books."
        assumption = [{"text": text, "label": "A1"}]
        assert not check(requirements(summary=text, assumptions=assumption, open_questions=[text]))

    def test_a_story_can_state_the_limit(self) -> None:
        story = requirements()["user_stories"][0] | {"capability": "to save up to 37 books"}
        assert check(requirements(user_stories=[story]))


class TestSyntheticRule:
    def test_the_repository_never_contains_the_rule_or_its_number(self) -> None:
        for path in (PROJECT_ROOT / "examples").rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                assert str(SYNTHETIC_LIMIT) not in path.read_text(encoding="utf-8"), path
        assert str(SYNTHETIC_LIMIT) not in REQUIREMENTS_PROMPT + IDEA

    def test_the_repositorys_own_sample_project_is_refused(self) -> None:
        document = PROJECT_ROOT / "examples" / "acme-bookstore" / "docs" / "product.md"
        before = document.read_bytes()
        with pytest.raises(ValueError, match="temporary copy"):
            add_synthetic_rule(PROJECT_ROOT)
        assert document.read_bytes() == before


SCRIPT = (tool_calls(("list_files", {})), read("docs/product.md"), answer(json.dumps(GROUNDED)))


def problems(root: Path, *outcomes: Any, **options: Any) -> list[str]:
    return run_live_check(root, Factory(*outcomes, **options))


class TestRunLiveCheck:
    def test_a_correct_run_has_no_problems(self, tmp_path: Path) -> None:
        factory = Factory(*SCRIPT)
        assert run_live_check(tmp_path, factory) == []
        assert factory.settings[0].max_tokens == 4_000
        assert len(factory.requests) == 3

    @pytest.mark.parametrize(
        ("outcomes", "expected"),
        [
            ([answer(json.dumps(GROUNDED))], ["tools:", "conversation:"]),
            ([read("README.md"), answer(json.dumps(GROUNDED))], ["tools:"]),
            ([read("../docs/product.md"), answer(json.dumps(GROUNDED))], ["tools:"]),
            ([read("docs/product.md"), answer()], ["grounding:"]),
            (
                [read("docs/product.md"), LLMServiceError("Overloaded.", status_code=529)],
                ["conversation:", "command:", "saving:"],
            ),
            (
                [
                    read("docs/product.md").model_copy(
                        update={"usage": TokenUsage(input_tokens=28_100, output_tokens=0)}
                    )
                ],
                ["communication:", "tools:", "conversation:", "command:", "saving:"],
            ),
            (
                [*SCRIPT[:2], SCRIPT[2].model_copy(update={"request_id": None})],
                [],
            ),
        ],
        ids=["no-tools", "other-file", "blocked", "ungrounded", "failed", "budget", "one-id"],
    )
    def test_each_level_is_checked(
        self, outcomes: list[LLMResponse], expected: list[str], tmp_path: Path
    ) -> None:
        found = problems(tmp_path, *outcomes)
        assert [problem.split(" ")[0] for problem in found] == expected

    def test_too_many_tokens_are_reported_even_after_a_success(self, tmp_path: Path) -> None:
        usage = TokenUsage(input_tokens=MAX_ESTIMATED_TOKENS, output_tokens=1)
        found = problems(tmp_path, *SCRIPT[:2], SCRIPT[2].model_copy(update={"usage": usage}))
        assert [problem.split(":")[0] for problem in found] == ["budget"]

    def test_a_failure_names_only_safe_codes(self, tmp_path: Path) -> None:
        error = LLMServiceError("Overloaded.", request_id="req_x", status_code=529)
        found = " ".join(problems(tmp_path, error))
        assert "exit code 1, outcome llm_error, error_type LLMServiceError" in found
        assert "status_code 529, request_id req_x" in found
        assert IDEA not in found and str(tmp_path) not in found

    def test_unexpected_errors_show_only_their_type(self, tmp_path: Path) -> None:
        (tmp_path / "examples" / "acme-bookstore").mkdir(parents=True)  # the copy now fails
        assert problems(tmp_path) == ["unexpected FileExistsError (details withheld)"]

    def test_content_exposing_variables_stop_it_before_anything_runs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ANTHROPIC_LOG", "debug")
        factory = Factory()
        (problem,) = run_live_check(tmp_path, factory)
        assert "ANTHROPIC_LOG is set" in problem and factory.settings == []
        assert list(tmp_path.iterdir()) == []


class TestConversationChecks:
    """The two checks that a normal run can't fail, tested with constructed conversations."""

    CALL = read("docs/product.md")

    def client(self, *added: ConversationItem) -> RecordingClient:
        """Two answered requests. The second one repeats the first and adds the given items."""
        question = LLMMessage(role=MessageRole.USER, content="Question")
        first = LLMRequest(model="m", system="s", max_tokens=10, messages=(question,))
        # model_copy skips validation: the request model itself refuses such conversations.
        second = first.model_copy(update={"messages": (question, *added)})
        return RecordingClient(None, [first, second], [self.CALL, answer()])

    def results(self, *, is_error: bool) -> ToolResults:
        result = ToolResult(call_id="call_0", content=SYNTHETIC_RULE, is_error=is_error)
        return ToolResults(results=(result,))

    def test_only_an_unchanged_turn_counts_as_a_replay(self) -> None:
        turn, other = self.CALL.turn, read("README.md").turn
        assert turn is not None and other is not None
        results = self.results(is_error=False)
        assert _replayed(self.client(turn, results))
        assert not _replayed(self.client(other, results))

    def test_a_rejected_replay_does_not_count(self) -> None:
        turn = self.CALL.turn
        assert turn is not None
        client = self.client(turn, self.results(is_error=False))
        client.responses.pop()
        assert not _replayed(client)

    def test_only_a_successful_result_counts_as_reading(self) -> None:
        turn = self.CALL.turn
        assert turn is not None
        assert _read_the_rule(self.client(turn, self.results(is_error=False)))
        assert not _read_the_rule(self.client(turn, self.results(is_error=True)))
