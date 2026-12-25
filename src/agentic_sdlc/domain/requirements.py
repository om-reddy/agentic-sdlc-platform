"""Structured requirements: what the requirements agent returns (ADR-0009, section 5).

These models are the application's authority on whether requirements are acceptable. A provider
may shape its answer with a JSON Schema, but only validation here enforces every rule.

Conventions, in addition to those of ``DomainModel`` (frozen, unknown fields rejected):
- Every field is required. A list may be empty, but it must be present.
- Validation is strict, so values are never converted to another type. A JSON array still
  becomes a tuple, because JSON has no tuple type. Python code must pass tuples.
- Each cross-field rule has a named error type, so a failure can be explained without
  repeating the rejected text.
- Class docstrings become descriptions in the JSON Schema, which may be sent to a model, so
  they are short and contain no internal details.

Validation errors are NOT safe to log. ``hide_input_in_errors`` removes rejected values from
the error's text, but not from ``errors()``, and the name of an unexpected field, which the
model chose, appears in both.
"""

from collections.abc import Iterable
from typing import Annotated, LiteralString, Self

from pydantic import ConfigDict, Field, StringConstraints, field_validator, model_validator
from pydantic_core import PydanticCustomError

from agentic_sdlc.domain.models import DomainModel

MAX_SUMMARY_CHARS = 1_000
MAX_LONG_TEXT_CHARS = 500
MAX_SHORT_TEXT_CHARS = 300
MAX_USER_TYPE_CHARS = 100

MAX_ASSUMPTIONS = 20
MAX_USER_STORIES = 10
MAX_CRITERIA_PER_STORY = 8
MAX_OPEN_QUESTIONS = 20


def _text(max_length: int) -> StringConstraints:
    # Whitespace is trimmed before the length is checked, so blank text is rejected.
    return StringConstraints(strip_whitespace=True, min_length=1, max_length=max_length)


SummaryText = Annotated[str, _text(MAX_SUMMARY_CHARS)]
LongText = Annotated[str, _text(MAX_LONG_TEXT_CHARS)]
ShortText = Annotated[str, _text(MAX_SHORT_TEXT_CHARS)]
UserType = Annotated[str, _text(MAX_USER_TYPE_CHARS)]

AssumptionLabel = Annotated[str, StringConstraints(pattern=r"^A[1-9][0-9]?$")]
"""``A1`` to ``A99``."""

StoryLabel = Annotated[str, StringConstraints(pattern=r"^US[1-9][0-9]?$")]
"""``US1`` to ``US99``."""


def _has_duplicates(labels: Iterable[str]) -> bool:
    values = list(labels)
    return len(set(values)) != len(values)


def _rule_error(error_type: LiteralString, message: LiteralString) -> PydanticCustomError:
    # LiteralString: the message must be fixed text in the source, never built from input.
    return PydanticCustomError(error_type, message)


class _RequirementsModel(DomainModel):
    """Base class: adds strict types and hides rejected values in error text."""

    # Merged with DomainModel's configuration, so frozen and extra="forbid" still apply.
    model_config = ConfigDict(strict=True, hide_input_in_errors=True)


class Assumption(_RequirementsModel):
    """Something a requirement relies on that neither the idea nor the project states."""

    # The label comes last on purpose: with structured output, a list can stop after one item
    # when each item ends in long free text (Anthropic troubleshooting guide).
    text: LongText
    label: AssumptionLabel


class AcceptanceCriterion(_RequirementsModel):
    """A check that a tester can make by observing the system."""

    given: LongText
    when: LongText
    then: LongText
    assumption_labels: tuple[AssumptionLabel, ...] = Field(max_length=MAX_ASSUMPTIONS)

    @field_validator("assumption_labels")
    @classmethod
    def _check_references_are_unique(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if _has_duplicates(value):
            raise _rule_error(
                "duplicate_assumption_reference",
                "a criterion must not reference the same assumption twice",
            )
        return value


class UserStory(_RequirementsModel):
    """One capability a type of user wants, why, and how to check it."""

    label: StoryLabel
    user_type: UserType
    capability: ShortText
    benefit: ShortText
    acceptance_criteria: tuple[AcceptanceCriterion, ...] = Field(
        min_length=1, max_length=MAX_CRITERIA_PER_STORY
    )


class Requirements(_RequirementsModel):
    """Requirements for one feature idea."""

    summary: SummaryText
    assumptions: tuple[Assumption, ...] = Field(max_length=MAX_ASSUMPTIONS)
    user_stories: tuple[UserStory, ...] = Field(max_length=MAX_USER_STORIES)
    open_questions: tuple[LongText, ...] = Field(max_length=MAX_OPEN_QUESTIONS)

    # Duplicate labels are checked per field rather than in the model validator below, so one
    # failed validation reports both kinds, each with its location.

    @field_validator("assumptions")
    @classmethod
    def _check_assumption_labels(cls, value: tuple[Assumption, ...]) -> tuple[Assumption, ...]:
        if _has_duplicates(assumption.label for assumption in value):
            raise _rule_error("duplicate_assumption_label", "assumption labels must be unique")
        return value

    @field_validator("user_stories")
    @classmethod
    def _check_story_labels(cls, value: tuple[UserStory, ...]) -> tuple[UserStory, ...]:
        if _has_duplicates(story.label for story in value):
            raise _rule_error("duplicate_story_label", "user story labels must be unique")
        return value

    @model_validator(mode="after")
    def _check_relationships(self) -> Self:
        defined = {assumption.label for assumption in self.assumptions}
        referenced = {
            label
            for story in self.user_stories
            for criterion in story.acceptance_criteria
            for label in criterion.assumption_labels
        }
        if not referenced <= defined:
            raise _rule_error(
                "unknown_assumption_label",
                "criteria may reference only assumptions that are listed",
            )
        if not self.user_stories and not self.open_questions:
            raise _rule_error(
                "open_question_required",
                "requirements without user stories need at least one open question",
            )
        return self
