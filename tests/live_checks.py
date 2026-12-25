"""The checks of the live test, kept apart so that they are tested offline (``test_live_checks``).

``run_live_check`` runs the real ``ask`` command in a temporary checkout, with tight limits, and
returns problems as fixed sentences. It never returns or raises the prompt, a file, the model's
answer or a credential.

**Grounding test.** One business rule is added to the *temporary copy* of the sample project's
product document: customers can save at most ``SYNTHETIC_LIMIT`` books. The rule isn't in the idea,
the prompt or the repository, so a requirement that states it correctly can only come from the
file. The number is fixed, so a failed run can be repeated and explained.
"""

import io
import json
import os
import re
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path

from agentic_sdlc.agents import Requirements
from agentic_sdlc.agents.requirements import ALLOWED_TOOLS
from agentic_sdlc.cli import (
    CONTENT_EXPOSING_VARIABLES,
    ExitCode,
    anthropic_client_factory,
    main,
)
from agentic_sdlc.llm.errors import LLMError
from agentic_sdlc.llm.models import AssistantTurn, LLMRequest, LLMResponse, ToolResults
from agentic_sdlc.llm.settings import AnthropicSettings
from ask_helpers import IDEA, copy_sample_project

SYNTHETIC_LIMIT = 37
SYNTHETIC_RULE = f"7. A signed-in customer can save at most {SYNTHETIC_LIMIT} books for later.\n"
_LAST_RULE = "6. An order keeps the price that the customer paid"

MAX_REQUESTS = 4
MAX_ESTIMATED_TOKENS = 30_000
MAX_OUTPUT_TOKENS = 4_000
LIVE_LIMITS = {
    "AGENTIC_SDLC_RUN_MAX_MODEL_REQUESTS": str(MAX_REQUESTS),
    "AGENTIC_SDLC_RUN_MAX_TOOL_CALLS": "6",
    "AGENTIC_SDLC_RUN_MAX_ESTIMATED_TOKENS": str(MAX_ESTIMATED_TOKENS),
    "AGENTIC_SDLC_RUN_MIN_OUTPUT_TOKENS": "2000",
    "AGENTIC_SDLC_RUN_MAX_SECONDS": "300",
}


def add_synthetic_rule(project_root: Path) -> None:
    """Add the rule to a temporary copy of the sample project. Refuses any other folder."""
    document = project_root / "examples" / "acme-bookstore" / "docs" / "product.md"
    if not document.resolve().is_relative_to(Path(tempfile.gettempdir()).resolve()):
        raise ValueError("the sample project must be a temporary copy")
    lines = document.read_text(encoding="utf-8").splitlines(keepends=True)
    (position,) = [number for number, line in enumerate(lines) if line.startswith(_LAST_RULE)]
    lines.insert(position + 1, SYNTHETIC_RULE)
    document.write_text("".join(lines), encoding="utf-8")


# --- Grounding ---------------------------------------------------------------------------------

_N = rf"(?<![\w.,$£€-]){SYNTHETIC_LIMIT}(?![\w%]|[.,]\d)"
_BOOKS = (
    r"(?:(?:saved|different|distinct|unique|wishlist|wishlisted)[ -])*(?:books?|items?|titles?)"
)
_COUNT = rf"{_N}(?:[ -]{_BOOKS})?(?![ -](?:cop(?:y|ies)|days?|minutes?|cents?|orders?|characters?))"
_AT_MOST = (
    r"(?:at most|up to|no more than|not more than|(?:not|n't|never) exceed|"
    r"(?:maximum|limit|max|cap)(?: number)?(?: of| is|:)*)"
)
_STATES_LIMIT = re.compile(
    rf"\b{_AT_MOST} (?:the )?{_COUNT}|{_COUNT}[ -](?:is the )?(?:limit|maximum)\b"
    rf"|(?:cannot|can't|can not|not|unable to|prevented from|refused?)\b[^.;]*\bmore than {_COUNT}"
)
_REFUSES = re.compile(
    r"\b(?:not|cannot|can't|isn't|won't|doesn't|refused?|refuses|rejected|rejects|prevented|"
    r"prevents|declined|declines|blocked|blocks|unchanged|full|limit|maximum)\b"
)
_SAVES_MORE = re.compile(r"\b(?:sav(?:e|es|ing)|add(?:s|ing)?)\b")
_SAVING = re.compile(r"\b(?:sav(?:e|es|ed|ing)|wish-?lists?|wish-?listed|for later)\b")


def _normalized(text: str) -> str:
    text = " ".join(text.casefold().replace("\u2019", "'").split())
    return re.sub(r"\bthirty[- ]seven\b", str(SYNTHETIC_LIMIT), text)


def is_grounded(requirements: Requirements) -> bool:
    """Whether a story or criterion says that at most ``SYNTHETIC_LIMIT`` books can be saved.

    The number alone isn't enough. Either the text states it as a limit ("up to 37 books"), or a
    criterion describes the boundary: a customer who has 37 saved books is refused another one. A
    limit on something else, such as copies in a cart, doesn't count. An unusual but correct wording
    can be missed; the opposite mistake matters more here.
    """
    for story in requirements.user_stories:
        capability = _normalized(story.capability)
        if _SAVING.search(capability) and _STATES_LIMIT.search(capability):
            return True
        for criterion in story.acceptance_criteria:
            before = _normalized(f"{criterion.given}, {criterion.when}")
            then = _normalized(criterion.then)
            if not _SAVING.search(f"{before}, {then}"):
                continue
            if _STATES_LIMIT.search(then):
                return True
            reached = re.search(_COUNT, before) and not re.search(
                rf"\b(?:fewer|less) than {SYNTHETIC_LIMIT}\b", before
            )
            saves_another = _SAVES_MORE.search(_normalized(criterion.when))
            if reached and saves_another and _REFUSES.search(then) and not _accepts_more(then):
                return True
    return False


def _accepts_more(then: str) -> bool:
    """Whether an outcome says that the extra book is accepted: "the 38th book is saved"."""
    return bool(re.search(r"\b(?:is|are|gets?) (?:saved|added|accepted)\b", then))


# --- The run -------------------------------------------------------------------------------------


@dataclass
class RecordingClient:
    """Passes everything to the real client, and keeps it to check the conversation afterwards."""

    client: object
    requests: list[LLMRequest] = field(default_factory=list)
    responses: list[LLMResponse] = field(default_factory=list)

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        response: LLMResponse = self.client.complete(request)  # type: ignore[attr-defined]
        self.responses.append(response)
        return response

    def count_input_tokens(self, request: LLMRequest) -> int:
        count: int = self.client.count_input_tokens(request)  # type: ignore[attr-defined]
        return count

    def close(self) -> None:
        self.client.close()  # type: ignore[attr-defined]


def find_problems(
    client: RecordingClient, code: int, output: str, ending: str, root: Path
) -> list[str]:
    """Check the evidence of one run, level by level. Every returned sentence is fixed text."""
    checks = {
        "communication: no response with token usage and a request ID": any(
            response.usage.input_tokens > 0
            and response.usage.output_tokens > 0
            and response.request_id
            for response in client.responses
        ),
        "tools: the product document was not read successfully": _read_the_rule(client),
        "tools: a tool other than the two read-only ones was offered": all(
            {tool.name for tool in request.tools} == ALLOWED_TOOLS for request in client.requests
        ),
        "conversation: no answer followed an unchanged replay of a tool request": _replayed(client),
        "budget: more requests or tokens were used than approved": (
            len(client.requests) <= MAX_REQUESTS
            and sum(response.usage.total_tokens for response in client.responses)
            <= MAX_ESTIMATED_TOKENS
        ),
        f"command: it did not end with success (exit code {int(code)}, {ending})": code
        == ExitCode.OK,
    }
    problems = [problem for problem, passed in checks.items() if not passed]

    folders = list((root / ".workspaces").glob("*"))
    files = [folder / "output" / "requirements.json" for folder in folders]
    if len(files) != 1 or not files[0].is_file():
        return [*problems, "saving: there is not exactly one saved result"]
    if (folders[0] / "project").exists():
        problems.append("cleanup: the project copy still exists")
    if f"Saved: {files[0]}\n" not in output:
        problems.append("saving: the output does not name the saved file")
    try:
        saved = Requirements.model_validate_json(files[0].read_text(encoding="utf-8"))
    except ValueError:
        return [*problems, "structure: the saved result is not a valid Requirements object"]
    if not is_grounded(saved):
        problems.append(
            f"grounding: no story or criterion states the synthetic limit of {SYNTHETIC_LIMIT} "
            "saved books correctly"
        )
    return problems


def _read_the_rule(client: RecordingClient) -> bool:
    """Whether a successful tool result with the synthetic rule was sent to the model."""
    return any(
        SYNTHETIC_RULE.strip() in result.content and not result.is_error
        for request in client.requests
        for item in request.messages
        if isinstance(item, ToolResults)
        for result in item.results
    )


def _replayed(client: RecordingClient) -> bool:
    """Whether the service answered a request that repeats an earlier tool request exactly.

    Only answered requests count, so a rejected replay fails. ``zip`` stops at the last response.
    """
    earlier: list[AssistantTurn] = []
    for request, response in zip(client.requests, client.responses, strict=False):
        turns = [item for item in request.messages if isinstance(item, AssistantTurn)]
        if turns and turns == earlier and any(turn.tool_calls for turn in turns):
            return True
        if response.turn is not None:
            earlier.append(response.turn)
    return False


def _ending(log: str) -> str:
    """How the run ended, from the log's fixed codes and identifiers, for diagnosis."""
    records = [json.loads(line) for line in log.splitlines() if line.startswith("{")]
    names = ("outcome", "error_type", "limit", "status_code", "request_id")
    return ", ".join(f"{name} {records[-1][name]}" for name in names) if records else "no log"


@contextmanager
def _environment(changes: dict[str, str]) -> Iterator[None]:
    previous = {name: os.environ.get(name) for name in changes}
    os.environ.update(changes)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def run_live_check(
    root: Path, client_factory: Callable[[AnthropicSettings], object] = anthropic_client_factory
) -> list[str]:
    """Run ``ask`` once in a temporary folder and return the problems found, safe to print."""
    exposing = [name for name in CONTENT_EXPOSING_VARIABLES if os.environ.get(name)]
    if exposing:
        return [f"{', '.join(exposing)} is set, so the SDK could record prompts; unset it"]
    recorder: list[RecordingClient] = []

    def recording_factory(settings: AnthropicSettings) -> RecordingClient:
        recorder.append(RecordingClient(client_factory(settings)))
        return recorder[0]

    output, log = io.StringIO(), io.StringIO()
    try:
        copy_sample_project(root)
        add_synthetic_rule(root)
        configured = AnthropicSettings.from_env().max_tokens
        limits = LIVE_LIMITS | {
            "AGENTIC_SDLC_LLM_MAX_TOKENS": str(min(configured, MAX_OUTPUT_TOKENS))
        }
        with _environment(limits), redirect_stdout(output), redirect_stderr(log):
            code = main(["ask", IDEA], client_factory=recording_factory, project_root=root)
        if not recorder:
            return [f"command: no client was created (exit code {int(code)}); run check"]
        return find_problems(recorder[0], code, output.getvalue(), _ending(log.getvalue()), root)
    except LLMError as error:  # its messages are fixed sentences
        return [f"{type(error).__name__}: {error.message}"]
    except Exception as error:
        return [f"unexpected {type(error).__name__} (details withheld)"]
