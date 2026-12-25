"""Tests for the structured requirements models (ADR-0009, section 5)."""

import json
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from agentic_sdlc.domain.requirements import (
    MAX_ASSUMPTIONS,
    MAX_CRITERIA_PER_STORY,
    MAX_LONG_TEXT_CHARS,
    MAX_OPEN_QUESTIONS,
    MAX_SHORT_TEXT_CHARS,
    MAX_SUMMARY_CHARS,
    MAX_USER_STORIES,
    MAX_USER_TYPE_CHARS,
    AcceptanceCriterion,
    Assumption,
    Requirements,
    UserStory,
)

MARKER = "SECRET-MARKER"

Data = dict[str, Any]


def assumption(**overrides: Any) -> Data:
    return {"text": "The user is signed in.", "label": "A1", **overrides}


def criterion(**overrides: Any) -> Data:
    return {
        "given": "a signed-in user is viewing a book",
        "when": "they add it to the wishlist",
        "then": "the book appears on their wishlist",
        "assumption_labels": ["A1"],
        **overrides,
    }


def story(**overrides: Any) -> Data:
    return {
        "label": "US1",
        "user_type": "user",
        "capability": "save a book to my wishlist",
        "benefit": "I can find it again later",
        "acceptance_criteria": [criterion()],
        **overrides,
    }


def requirements(**overrides: Any) -> Data:
    return {
        "summary": "Lets a user save books to a wishlist.",
        "assumptions": [assumption()],
        "user_stories": [story()],
        "open_questions": ["Is there a maximum number of books?"],
        **overrides,
    }


def with_criterion(**overrides: Any) -> Data:
    """Requirements whose first criterion is changed and whose second is always valid.

    The valid one keeps an invalid first criterion from also being reported as a missing one
    (see ``test_a_story_whose_only_criterion_is_invalid_also_reports_too_short``).
    """
    criteria = [criterion(**overrides), criterion(assumption_labels=[])]
    return requirements(user_stories=[story(acceptance_criteria=criteria)])


def parse(data: Data) -> Requirements:
    """Validate through JSON, the way model output will arrive."""
    return Requirements.model_validate_json(json.dumps(data))


def failure(data: Data) -> ValidationError:
    with pytest.raises(ValidationError) as caught:
        parse(data)
    return caught.value


def problems(data: Data) -> list[tuple[tuple[int | str, ...], str]]:
    """The location and type of every validation error."""
    return [(error["loc"], error["type"]) for error in failure(data).errors()]


VAGUE_IDEA = requirements(
    summary="The idea does not name a feature.",
    assumptions=[],
    user_stories=[],
    open_questions=["Which part of the shop should change?"],
)

CRITERION_LOC = ("user_stories", 0, "acceptance_criteria", 0)


class TestValidRequirements:
    def test_a_complete_example_is_parsed_into_typed_models(self) -> None:
        result = parse(requirements())
        assert isinstance(result.assumptions[0], Assumption)
        assert isinstance(result.user_stories[0], UserStory)
        assert isinstance(result.user_stories[0].acceptance_criteria[0], AcceptanceCriterion)
        assert result.user_stories[0].label == "US1"

    @pytest.mark.parametrize("data", [requirements(), VAGUE_IDEA], ids=["complete", "vague"])
    def test_json_round_trip_changes_nothing(self, data: Data) -> None:
        result = parse(data)
        assert json.loads(result.model_dump_json()) == data
        assert Requirements.model_validate_json(result.model_dump_json()) == result

    def test_a_vague_idea_may_have_no_stories_if_it_asks_a_question(self) -> None:
        assert parse(VAGUE_IDEA).user_stories == ()

    def test_stories_need_no_open_questions_or_assumptions(self) -> None:
        data = with_criterion(assumption_labels=[])
        result = parse({**data, "assumptions": [], "open_questions": []})
        assert (result.assumptions, result.open_questions) == ((), ())

    def test_unused_assumptions_and_numbering_gaps_are_allowed(self) -> None:
        data = requirements(
            assumptions=[assumption(label="A7"), assumption(label="A1")],
            user_stories=[story(label="US9"), story(label="US2")],
        )
        assert [s.label for s in parse(data).user_stories] == ["US9", "US2"]

    def test_different_criteria_may_reference_the_same_assumption(self) -> None:
        parse(requirements(user_stories=[story(acceptance_criteria=[criterion(), criterion()])]))

    def test_surrounding_whitespace_is_trimmed(self) -> None:
        assert parse(requirements(summary="  A wishlist.\n")).summary == "A wishlist."


MODELS: list[tuple[type[BaseModel], Callable[[], Data]]] = [
    (Assumption, assumption),
    (AcceptanceCriterion, criterion),
    (UserStory, story),
    (Requirements, requirements),
]
FIELDS = [(model, build, name) for model, build in MODELS for name in model.model_fields]


class TestRequiredUnknownAndFrozenFields:
    @pytest.mark.parametrize(
        ("model", "build", "name"), FIELDS, ids=[f"{m.__name__}.{n}" for m, _, n in FIELDS]
    )
    def test_every_field_is_required(
        self, model: type[BaseModel], build: Callable[[], Data], name: str
    ) -> None:
        data = build()
        del data[name]
        with pytest.raises(ValidationError) as caught:
            model.model_validate_json(json.dumps(data))
        assert [(e["loc"], e["type"]) for e in caught.value.errors()] == [((name,), "missing")]

    @pytest.mark.parametrize(("model", "build"), MODELS, ids=[m.__name__ for m, _ in MODELS])
    def test_unknown_fields_are_rejected(
        self, model: type[BaseModel], build: Callable[[], Data]
    ) -> None:
        with pytest.raises(ValidationError) as caught:
            model.model_validate_json(json.dumps({**build(), "priority": "high"}))
        assert [e["type"] for e in caught.value.errors()] == ["extra_forbidden"]

    @pytest.mark.parametrize(
        ("model", "build", "name"), FIELDS, ids=[f"{m.__name__}.{n}" for m, _, n in FIELDS]
    )
    def test_no_field_can_be_reassigned(
        self, model: type[BaseModel], build: Callable[[], Data], name: str
    ) -> None:
        instance = model.model_validate_json(json.dumps(build()))
        with pytest.raises(ValidationError) as caught:
            setattr(instance, name, getattr(instance, name))
        assert [e["type"] for e in caught.value.errors()] == ["frozen_instance"]

    def test_collections_are_tuples_at_every_level(self) -> None:
        result = parse(requirements())
        first_story = result.user_stories[0]
        for value in (
            result.assumptions,
            result.user_stories,
            result.open_questions,
            first_story.acceptance_criteria,
            first_story.acceptance_criteria[0].assumption_labels,
        ):
            assert type(value) is tuple


TEXT_LIMITS: list[tuple[Callable[[str], Data], int]] = [
    (lambda text: requirements(summary=text), MAX_SUMMARY_CHARS),
    (lambda text: requirements(open_questions=[text]), MAX_LONG_TEXT_CHARS),
    (lambda text: requirements(assumptions=[assumption(text=text)]), MAX_LONG_TEXT_CHARS),
    (lambda text: requirements(user_stories=[story(user_type=text)]), MAX_USER_TYPE_CHARS),
    (lambda text: requirements(user_stories=[story(capability=text)]), MAX_SHORT_TEXT_CHARS),
    (lambda text: requirements(user_stories=[story(benefit=text)]), MAX_SHORT_TEXT_CHARS),
    (lambda text: with_criterion(given=text), MAX_LONG_TEXT_CHARS),
    (lambda text: with_criterion(when=text), MAX_LONG_TEXT_CHARS),
    (lambda text: with_criterion(then=text), MAX_LONG_TEXT_CHARS),
]
TEXT_IDS = [
    "summary",
    "open_question",
    "assumption_text",
    "user_type",
    "capability",
    "benefit",
    "given",
    "when",
    "then",
]


def many_assumptions(count: int) -> Data:
    labels = [f"A{n}" for n in range(1, count + 1)]
    return requirements(assumptions=[assumption(label=label) for label in labels])


def many_stories(count: int) -> Data:
    return requirements(user_stories=[story(label=f"US{n}") for n in range(1, count + 1)])


COLLECTION_LIMITS: list[tuple[Callable[[int], Data], int]] = [
    (many_assumptions, MAX_ASSUMPTIONS),
    (many_stories, MAX_USER_STORIES),
    (
        lambda count: requirements(user_stories=[story(acceptance_criteria=[criterion()] * count)]),
        MAX_CRITERIA_PER_STORY,
    ),
    (lambda count: requirements(open_questions=["Why?"] * count), MAX_OPEN_QUESTIONS),
]
COLLECTION_IDS = ["assumptions", "user_stories", "acceptance_criteria", "open_questions"]


class TestLimits:
    def test_the_approved_limits(self) -> None:
        # Pinned, because the other tests use the constants and would follow a changed value.
        assert (MAX_SUMMARY_CHARS, MAX_LONG_TEXT_CHARS) == (1_000, 500)
        assert (MAX_SHORT_TEXT_CHARS, MAX_USER_TYPE_CHARS) == (300, 100)
        assert (MAX_ASSUMPTIONS, MAX_USER_STORIES) == (20, 10)
        assert (MAX_CRITERIA_PER_STORY, MAX_OPEN_QUESTIONS) == (8, 20)

    @pytest.mark.parametrize(("build", "limit"), TEXT_LIMITS, ids=TEXT_IDS)
    def test_text_length_boundaries(self, build: Callable[[str], Data], limit: int) -> None:
        parse(build("x"))
        parse(build("x" * limit))
        assert [kind for _, kind in problems(build("x" * (limit + 1)))] == ["string_too_long"]

    @pytest.mark.parametrize("text", ["", " \t\n"], ids=["empty", "whitespace"])
    @pytest.mark.parametrize(("build", "limit"), TEXT_LIMITS, ids=TEXT_IDS)
    def test_blank_text_is_rejected(
        self, build: Callable[[str], Data], limit: int, text: str
    ) -> None:
        assert [kind for _, kind in problems(build(text))] == ["string_too_short"]

    @pytest.mark.parametrize(("build", "limit"), COLLECTION_LIMITS, ids=COLLECTION_IDS)
    def test_collection_maximums(self, build: Callable[[int], Data], limit: int) -> None:
        parse(build(limit))
        assert [kind for _, kind in problems(build(limit + 1))] == ["too_long"]

    def test_a_criterion_may_reference_at_most_every_possible_assumption(self) -> None:
        labels = [f"A{n}" for n in range(1, MAX_ASSUMPTIONS + 1)]
        everything = [assumption(label=label) for label in labels]
        parse({**with_criterion(assumption_labels=labels), "assumptions": everything})
        too_many = with_criterion(assumption_labels=[*labels, "A21"])
        assert problems(too_many) == [((*CRITERION_LOC, "assumption_labels"), "too_long")]

    def test_a_story_needs_at_least_one_criterion(self) -> None:
        assert problems(requirements(user_stories=[story(acceptance_criteria=[])])) == [
            (("user_stories", 0, "acceptance_criteria"), "too_short")
        ]

    def test_a_story_whose_only_criterion_is_invalid_also_reports_too_short(self) -> None:
        # Pydantic counts only valid items towards the minimum, so it adds a second error.
        data = requirements(user_stories=[story(acceptance_criteria=[criterion(given="")])])
        assert problems(data) == [
            ((*CRITERION_LOC, "given"), "string_too_short"),
            (("user_stories", 0, "acceptance_criteria"), "too_short"),
        ]


class TestLabels:
    @pytest.mark.parametrize("number", [1, 9, 10, 99])
    def test_labels_in_range_are_accepted(self, number: int) -> None:
        data = with_criterion(assumption_labels=[f"A{number}"])
        data["assumptions"] = [assumption(label=f"A{number}")]
        data["user_stories"][0]["label"] = f"US{number}"
        parse(data)

    @pytest.mark.parametrize(
        "label", ["", "1", "a1", "A0", "A01", "A100", "A1 ", " A1", "A1\n", "AA1", "US1", "A١"]
    )
    def test_malformed_assumption_labels_are_rejected(self, label: str) -> None:
        mismatch = "string_pattern_mismatch"
        assert problems(requirements(assumptions=[assumption(label=label)])) == [
            (("assumptions", 0, "label"), mismatch)
        ]
        assert problems(with_criterion(assumption_labels=[label])) == [
            ((*CRITERION_LOC, "assumption_labels", 0), mismatch)
        ]

    @pytest.mark.parametrize(
        "label", ["", "1", "us1", "US0", "US01", "US100", "US1 ", " US1", "US1\n", "S1", "A1"]
    )
    def test_malformed_story_labels_are_rejected(self, label: str) -> None:
        assert problems(requirements(user_stories=[story(label=label)])) == [
            (("user_stories", 0, "label"), "string_pattern_mismatch")
        ]


class TestNamedRules:
    def test_duplicate_assumption_labels(self) -> None:
        data = requirements(assumptions=[assumption(), assumption(text="Another.")])
        assert problems(data) == [(("assumptions",), "duplicate_assumption_label")]

    def test_duplicate_story_labels(self) -> None:
        data = requirements(user_stories=[story(), story(benefit="Another.")])
        assert problems(data) == [(("user_stories",), "duplicate_story_label")]

    def test_duplicate_references_within_one_criterion(self) -> None:
        assert problems(with_criterion(assumption_labels=["A1", "A1"])) == [
            ((*CRITERION_LOC, "assumption_labels"), "duplicate_assumption_reference")
        ]

    @pytest.mark.parametrize("assumptions", [[], [assumption()]], ids=["none", "another"])
    def test_references_to_assumptions_that_are_not_listed(self, assumptions: list[Data]) -> None:
        data = {**with_criterion(assumption_labels=["A2"]), "assumptions": assumptions}
        assert problems(data) == [((), "unknown_assumption_label")]

    def test_no_stories_and_no_questions(self) -> None:
        data = requirements(user_stories=[], open_questions=[])
        assert problems(data) == [((), "open_question_required")]

    def test_duplicates_in_several_fields_are_reported_together(self) -> None:
        data = requirements(
            assumptions=[assumption(), assumption()], user_stories=[story(), story()]
        )
        assert problems(data) == [
            (("assumptions",), "duplicate_assumption_label"),
            (("user_stories",), "duplicate_story_label"),
        ]


class TestStrictTypes:
    @pytest.mark.parametrize("value", [5, 1.5, True, None, ["x"], {"x": "y"}])
    def test_json_values_are_not_converted_to_text(self, value: Any) -> None:
        assert problems(requirements(summary=value)) == [(("summary",), "string_type")]

    @pytest.mark.parametrize("value", ["x", 5, None, {"0": "x"}])
    @pytest.mark.parametrize("name", ["assumptions", "user_stories", "open_questions"])
    def test_only_json_arrays_become_tuples(self, name: str, value: Any) -> None:
        assert problems(requirements(**{name: value})) == [((name,), "tuple_type")]

    def test_python_bytes_are_not_decoded_to_text(self) -> None:
        with pytest.raises(ValidationError) as caught:
            Assumption.model_validate({"text": b"bytes", "label": "A1"})
        assert [e["type"] for e in caught.value.errors()] == ["string_type"]

    def test_python_lists_are_not_converted_to_tuples(self) -> None:
        with pytest.raises(ValidationError) as caught:
            AcceptanceCriterion.model_validate(criterion(assumption_labels=["A1"]))
        assert [e["type"] for e in caught.value.errors()] == ["tuple_type"]
        AcceptanceCriterion.model_validate(criterion(assumption_labels=("A1",)))

    @pytest.mark.parametrize(
        "text",
        ["", "None.", '{"summary": "cut o', "```json\n{}\n```", '{"summary": "\\ud800"}'],
        ids=["empty", "prose", "cut_off", "fenced", "lone_surrogate"],
    )
    def test_text_that_is_not_valid_json_is_rejected(self, text: str) -> None:
        with pytest.raises(ValidationError) as caught:
            Requirements.model_validate_json(text)
        assert [e["type"] for e in caught.value.errors()] == ["json_invalid"]


class TestValidationErrorsAreNotSafeToLog:
    """Documents what ``hide_input_in_errors`` does and does not protect.

    The leaks shown here are known behaviour, not approved behaviour: code that handles these
    errors must build its own safe message instead of logging them.
    """

    def test_rejected_values_are_hidden_from_the_error_text(self) -> None:
        for data in (
            requirements(summary=[MARKER]),
            requirements(assumptions=[assumption(label=MARKER)]),
            requirements(assumptions=[assumption(text=MARKER), assumption(text=MARKER)]),
            with_criterion(given=MARKER, assumption_labels=["A2"]),
        ):
            error = failure(data)
            assert MARKER not in str(error)
            assert MARKER not in repr(error)

    def test_rejected_values_are_still_in_the_error_details(self) -> None:
        error = failure(requirements(summary=[MARKER]))
        assert MARKER in str(error.errors())
        assert MARKER in error.json()
        assert MARKER not in str(error.errors(include_input=False))

    def test_unexpected_field_names_leak_everywhere(self) -> None:
        error = failure(requirements(**{MARKER: "x"}))
        assert MARKER in str(error)
        assert MARKER in repr(error)
        # Even with every optional detail removed, the name remains in the location.
        details = error.errors(include_input=False, include_context=False, include_url=False)
        assert details[0]["loc"] == (MARKER,)

    def test_invalid_json_is_hidden_from_the_text_but_not_the_details(self) -> None:
        with pytest.raises(ValidationError) as caught:
            Requirements.model_validate_json(f'{{"summary": "{MARKER}')
        assert MARKER not in str(caught.value)
        assert MARKER in str(caught.value.errors())
