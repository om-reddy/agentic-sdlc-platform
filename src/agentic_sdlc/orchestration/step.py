"""The contract between the engine and a step that runs an agent (ADR-0013, section 5).

The engine knows only these types. It never sees a model client, a prompt or a file. A step knows
nothing about runs, the database or other steps.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import BaseModel

from agentic_sdlc.domain.budget import UsageReport
from agentic_sdlc.domain.models import FeatureRequest, Stage

_ERROR_CODE = re.compile(r"[a-z0-9_]{1,64}")


@dataclass(frozen=True)
class StepContext:
    """What a step gets for one attempt. Ideas and artifacts stay out of its text form."""

    feature_request: FeatureRequest = field(repr=False)
    inputs: Mapping[Stage, BaseModel] = field(repr=False)  # checked just before the attempt
    workspace_id: str
    allowance_tokens: int  # the attempt must not plan to use more


@dataclass(frozen=True)
class StepOutput:
    """The result of a successful attempt."""

    output: BaseModel = field(repr=False)
    title: str = field(repr=False)
    model: str


class StepFailure(Exception):
    """An expected failure, such as a timeout. It has only a fixed code, never a detail.

    ``token_limit_reached`` says that the attempt used up its allowance.
    """

    def __init__(
        self, error_code: str, *, token_limit_reached: bool = False, model: str | None = None
    ) -> None:
        if not _ERROR_CODE.fullmatch(error_code):
            raise ValueError("error_code must be a short fixed code")
        super().__init__(error_code)
        self.error_code = error_code
        self.token_limit_reached = token_limit_reached
        self.model = model or None


class StepRun(Protocol):
    """One prepared attempt."""

    def execute(self) -> StepOutput:
        """Do the work, once. Raises ``StepFailure`` for an expected failure."""

    def usage(self) -> UsageReport:
        """What is known about the tokens used so far.

        The engine calls this after ``execute`` has ended in any way, also with Ctrl+C. What isn't
        known must be ``None``. Zero means that certainly nothing was used.
        """


class Step(Protocol):
    """An agent step. It can be used for several attempts and runs."""

    @property
    def prompt_version(self) -> str:
        """Saved with each attempt."""

    @property
    def agent_token_limit(self) -> int:
        """The most tokens that one attempt may get."""

    def prepare(self, context: StepContext) -> StepRun:
        """Get ready for one attempt. **Must not send a paid request.**

        If the attempt ends before ``execute`` is called, it is charged nothing.
        """

    def clean_up(self, workspace_id: str) -> None:
        """Remove what an ended attempt left behind. It may never have created anything."""
