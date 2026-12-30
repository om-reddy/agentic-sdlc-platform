"""``BoundedAgent``: an agent that may use tools, within fixed limits (ADR-0009).

The model decides *what* to look at. This module decides *how far* it can go: how many requests,
tool calls, tokens and seconds a run may use, when tools are switched off, and whether an answer is
acceptable. Every run ends: with a valid answer, or with one typed error.

It is the only base class for agents (ADR-0011).
"""

import json
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, final

from pydantic import BaseModel, ConfigDict, ValidationError

from agentic_sdlc.agents.errors import AgentLimitError, AgentOutputError, RunLimit
from agentic_sdlc.agents.ledger import TokenLedger, with_input_margin
from agentic_sdlc.agents.models import ModelOptions, PromptVersion
from agentic_sdlc.agents.runs import (
    MAX_BLOCKED_PATHS,
    RESERVED_REQUESTS,
    BoundedResult,
    ModelRequestEvent,
    RequestPurpose,
    RunEvent,
    RunLimits,
    RunObserver,
    RunSummary,
    ToolCallEvent,
    ToolCallStatus,
)
from agentic_sdlc.domain.models import AgentRole
from agentic_sdlc.llm.client import LLMClient
from agentic_sdlc.llm.errors import LLMError, LLMResponseError
from agentic_sdlc.llm.models import (
    AssistantTurn,
    ConversationItem,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    MessageRole,
    OutputSchema,
    StopReason,
    SystemText,
    ToolCall,
    ToolChoice,
    ToolDefinition,
    ToolResult,
    ToolResults,
    normalize_json,
)
from agentic_sdlc.tools import ToolErrorReason, ToolExecutionError, ToolOutcome, ToolSet

MAX_CORRECTION_ENTRIES = 20
"""Most problems listed in a correction request."""

UNKNOWN_TOOL = "unknown"
INTERNAL_ERROR = "internal_error"

_NO_ROOM = ToolOutcome(
    content="The result does not fit in what is left for this run.",
    reason=ToolErrorReason.RESULT_LIMIT,
)


def _ignore(event: RunEvent) -> None:
    """The default observer."""


class _Definition(BaseModel):
    """The validated parts of an agent's definition, so a mistake shows at construction."""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    role: AgentRole
    system_prompt: SystemText
    prompt_version: PromptVersion


class BoundedAgent[OutputT: BaseModel](ABC):
    """Base class for agents that use tools and return a validated ``OutputT``.

    ``OutputT`` stands for the agent's own output model, so mypy knows what ``run`` returns.

    An agent holds only what never changes. Everything about one run is kept in a separate object,
    so an agent can be used again after a success or a failure. It uses the client it is given but
    doesn't close it.
    """

    def __init__(
        self,
        client: LLMClient,
        options: ModelOptions,
        tools: ToolSet,
        *,
        limits: RunLimits | None = None,
        observer: RunObserver = _ignore,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Check the agent's definition and the tools it was granted.

        Args:
            client: sends the requests. Bounded requests are never retried automatically.
            options: the model, the most output tokens per request, and the effort.
            tools: what this agent may use. At least one tool.
            limits: the limits of each run.
            observer: receives each event. If it fails, the run continues (see ``_Run._notify``).
            clock: seconds from any starting point. Replaced in tests.

        Raises:
            ValueError: no tools, or a tool that this agent must not have. Pydantic's
                ``ValidationError``, which is a ``ValueError``, means a faulty definition.
        """
        names = {tool.name for tool in tools.tools}
        if not names:
            raise ValueError("a bounded agent needs at least one tool")
        if not names <= self.allowed_tools:
            raise ValueError("the agent was given a tool that it must not have")
        self._client = client
        self._options = options
        self._tools = tools
        self._limits = limits or RunLimits()
        self._observer = observer
        self._clock = clock
        # Built once: a conversation is only valid while these stay the same.
        self._definition = _Definition(
            role=self.role, system_prompt=self.system_prompt, prompt_version=self.prompt_version
        )
        self._output_model = self.output_model
        schema = self._output_model.model_json_schema()
        self._output_schema = OutputSchema(json_schema=json.dumps(schema))
        self._field_names = _field_names(schema)
        self._tool_definitions = tuple(
            ToolDefinition(
                name=tool.name, description=tool.description, input_schema=tool.input_schema
            )
            for tool in tools.tools
        )

    @property
    @abstractmethod
    def role(self) -> AgentRole:
        """Which agent this is, recorded on every result."""

    @property
    @abstractmethod
    def system_prompt(self) -> str:
        """The system prompt."""

    @property
    @abstractmethod
    def prompt_version(self) -> str:
        """A short label for the system prompt's version."""

    @property
    @abstractmethod
    def allowed_tools(self) -> frozenset[str]:
        """Names of the only tools this agent may ever be given."""

    @property
    @abstractmethod
    def output_model(self) -> type[OutputT]:
        """The model that decides whether an answer is acceptable."""

    @abstractmethod
    def build_user_message(self, task: str) -> str:
        """Validate the input and return the text of the first message.

        Raises:
            AgentInputError: the input cannot be used. No request is sent.
        """

    @final
    def run(self, task: str, ledger: TokenLedger | None = None) -> BoundedResult[OutputT]:
        """Run the agent until it gives a valid answer or a limit or error ends the run.

        Args:
            task: the input, validated by ``build_user_message``.
            ledger: counts the run's tokens. A caller that passes its own can read it however the
                run ends. It must be new, because its numbers belong to one run.

        Raises:
            ValueError: the ledger was used before; nothing is sent.
            LedgerError: the tokens couldn't be counted. Never ignored, and nothing more is sent.
            AgentInputError: from ``build_user_message``; no request is sent.
            AgentLimitError: a limit was reached.
            AgentOutputError: the answer was still invalid after its one correction.
            LLMError: a completion or token-count request failed; passed through unchanged.
            ToolExecutionError: a tool failed unexpectedly.
        """
        ledger = TokenLedger() if ledger is None else ledger
        if not ledger.is_unused:
            raise ValueError("a run needs a new ledger")
        return _Run(self, ledger).execute(task)


class _Run[OutputT: BaseModel]:
    """The changing state of one run, and the loop that uses it."""

    def __init__(self, agent: BoundedAgent[OutputT], ledger: TokenLedger) -> None:
        self._agent = agent
        self._ledger = ledger  # the only place where tokens are counted
        self._limits = agent._limits
        self._started = agent._clock()
        self._messages: tuple[ConversationItem, ...] = ()  # only ever added to
        self._correcting = False
        self._requests = 0
        self._executed = 0
        self._not_executed = 0
        self._blocked = 0
        self._corrections = 0
        self._result_bytes = 0
        self._observer_failures = 0

    def execute(self, task: str) -> BoundedResult[OutputT]:
        error: BaseException | None = None
        try:
            output, model = self._loop(task)
        except BaseException as caught:  # also Ctrl+C: noted for the summary, and raised again
            error = caught
            raise
        finally:
            summary = self._summary(error)
            self._notify(summary)
        return BoundedResult(
            role=self._agent._definition.role,
            prompt_version=self._agent._definition.prompt_version,
            model=model,
            output=output,
            # The observer may have failed to handle the summary itself.
            summary=summary.model_copy(update={"observer_failures": self._observer_failures}),
        )

    def _loop(self, task: str) -> tuple[OutputT, str]:
        text = self._agent.build_user_message(task)
        self._messages = (LLMMessage(role=MessageRole.USER, content=text),)
        for number in range(1, self._limits.max_model_requests + 1):
            purpose = self._purpose(number)
            response = self._send(number, purpose)
            turn = _expected_turn(response, purpose)
            if turn.tool_calls:
                self._messages += (turn, self._run_tools(turn.tool_calls))
                continue
            output, problems = _parse(
                self._agent._output_model, response.text, self._agent._field_names
            )
            self._time_left()  # a late answer isn't accepted, even if it is valid
            if output is not None:
                return output, response.model
            if purpose is RequestPurpose.CORRECTION:
                raise AgentOutputError
            self._correcting = True
            self._messages += (turn, _correction(problems))
        # The rules in _purpose always end a run earlier. This guards against a mistake in them.
        raise AgentLimitError(RunLimit.MODEL_REQUESTS)

    def _purpose(self, number: int) -> RequestPurpose:
        """What request ``number`` is for. The last two never allow tools (ADR-0009, section 4)."""
        if self._correcting:
            return RequestPurpose.CORRECTION
        no_tools_left = (
            self._executed >= self._limits.max_tool_calls
            or self._result_bytes >= self._limits.max_tool_result_bytes
        )
        if no_tools_left or number > self._limits.max_model_requests - RESERVED_REQUESTS:
            return RequestPurpose.FINAL
        return RequestPurpose.TOOLS

    # --- Requests ---------------------------------------------------------------------------

    def _send(self, number: int, purpose: RequestPurpose) -> LLMResponse:
        """Estimate the input, reserve tokens, send one completion request and record its usage."""
        client = self._agent._client
        most = self._agent._options.max_tokens
        self._check_budget()
        estimate = client.count_input_tokens(self._build_request(purpose, most))
        self._time_left()
        planned_input = with_input_margin(estimate)
        max_tokens = min(most, self._check_budget(planned_input))
        request = self._build_request(purpose, max_tokens)

        # Reserved until the provider reports the actual usage. If it never does, because the
        # request failed or was interrupted, the summary shows this amount as unconfirmed.
        self._ledger.reserve(planned_input + max_tokens)
        self._requests = number
        self._corrections += purpose is RequestPurpose.CORRECTION  # True counts as 1
        started = self._agent._clock()
        try:
            response = client.complete(request)
        except LLMError as error:
            measured = self._ledger.settle(error.usage)  # before anything else can fail
            self._notify(
                ModelRequestEvent(
                    sequence=number,
                    purpose=purpose,
                    estimated_input_tokens=estimate,
                    max_tokens=max_tokens,
                    duration_ms=self._milliseconds_since(started),
                    usage=error.usage if measured else None,
                    request_id=error.request_id,
                    error_type=type(error).__name__,
                )
            )
            raise
        measured = self._ledger.settle(response.usage)
        self._notify(
            ModelRequestEvent(
                sequence=number,
                purpose=purpose,
                estimated_input_tokens=estimate,
                max_tokens=max_tokens,
                duration_ms=self._milliseconds_since(started),
                model=response.model,
                stop_reason=response.stop_reason,
                usage=response.usage if measured else None,
                request_id=response.request_id,
            )
        )
        if not measured:  # another request could go over the budget unnoticed
            raise LLMResponseError(
                "The model service returned invalid token usage.", request_id=response.request_id
            )
        self._time_left()
        return response

    def _build_request(self, purpose: RequestPurpose, max_tokens: int) -> LLMRequest:
        agent = self._agent
        return LLMRequest(
            model=agent._options.model,
            system=agent._definition.system_prompt,
            messages=self._messages,
            max_tokens=max_tokens,
            effort=agent._options.effort,
            output_schema=agent._output_schema,
            tools=agent._tool_definitions,
            tool_choice=ToolChoice.AUTO if purpose is RequestPurpose.TOOLS else ToolChoice.NONE,
            timeout_seconds=min(self._limits.request_timeout_seconds, self._time_left()),
            allow_retries=False,  # a hidden retry could use tokens and time unseen
        )

    # --- Limits -----------------------------------------------------------------------------

    def _time_left(self) -> float:
        """Seconds left. Checked between operations, so a running one is never interrupted."""
        left = self._limits.max_seconds - (self._agent._clock() - self._started)
        if left <= 0:
            raise AgentLimitError(RunLimit.TIME)
        return left

    def _check_budget(self, planned_input: int = 0) -> int:
        """Tokens available for an answer. Ends the run if they are too few for any request."""
        committed = self._ledger.state.committed_tokens
        available = self._limits.max_estimated_tokens - committed - planned_input
        if available < self._limits.min_output_tokens:
            raise AgentLimitError(RunLimit.TOKENS)
        return available

    # --- Tools ------------------------------------------------------------------------------

    def _run_tools(self, calls: tuple[ToolCall, ...]) -> ToolResults:
        """Run a whole batch in order. If the run ends partway, no result of it is ever sent."""
        self._not_executed = len(calls)
        self._check_budget()  # no request could follow, so the results would be useless
        if len(calls) > self._limits.max_tool_calls - self._executed:
            raise AgentLimitError(RunLimit.TOOL_CALLS)
        return ToolResults(results=tuple(self._run_tool(call) for call in calls))

    def _run_tool(self, call: ToolCall) -> ToolResult:
        self._time_left()
        self._executed += 1
        self._not_executed -= 1
        granted = any(tool.name == call.name for tool in self._agent._tools.tools)
        name = call.name if granted else UNKNOWN_TOOL
        started = self._agent._clock()
        try:
            outcome = self._agent._tools.run(call.name, call.arguments)
        except ToolExecutionError:
            self._report_tool(name, ToolCallStatus.FAILED, INTERNAL_ERROR, 0, started)
            raise

        room = self._limits.max_tool_result_bytes - self._result_bytes
        if outcome.reason is None and _size(outcome) > room:
            outcome = _NO_ROOM
        fits = _size(outcome) <= room
        added = _size(outcome) if fits else 0
        self._result_bytes += added
        self._blocked += outcome.is_blocked
        self._report_tool(name, _status(outcome), outcome.reason, added, started)

        self._time_left()
        if self._blocked >= MAX_BLOCKED_PATHS:
            raise AgentLimitError(RunLimit.BLOCKED_PATHS)
        if not fits:
            raise AgentLimitError(RunLimit.TOOL_RESULTS)
        return ToolResult(
            call_id=call.call_id, content=outcome.content, is_error=outcome.reason is not None
        )

    # --- Reporting --------------------------------------------------------------------------

    def _report_tool(
        self, name: str, status: ToolCallStatus, reason: str | None, size: int, started: float
    ) -> None:
        self._notify(
            ToolCallEvent(
                sequence=self._executed,
                tool=name,
                status=status,
                reason=reason,
                result_bytes=size,
                duration_ms=self._milliseconds_since(started),
            )
        )

    def _notify(self, event: RunEvent) -> None:
        """Pass an event to the observer. Its failure is counted, but never changes the run.

        Otherwise a full disk could lose a paid answer, or hide the error that ended the run.
        Only ordinary exceptions are held back. Ctrl+C still interrupts.
        """
        try:
            self._agent._observer(event)
        except Exception:
            self._observer_failures += 1

    def _summary(self, error: BaseException | None) -> RunSummary:
        tokens = self._ledger.state
        return RunSummary(
            model_requests=self._requests,
            tool_calls_executed=self._executed,
            tool_calls_not_executed=self._not_executed,
            blocked_paths=self._blocked,
            corrections=self._corrections,
            usage=tokens.usage,
            budget_overrun_tokens=max(
                0, tokens.usage.total_tokens - self._limits.max_estimated_tokens
            ),
            unconfirmed_tokens=tokens.open_reserved_tokens,
            duration_ms=self._milliseconds_since(self._started),
            observer_failures=self._observer_failures,
            error_type=None if error is None else type(error).__name__,
            limit=error.limit if isinstance(error, AgentLimitError) else None,
        )

    def _milliseconds_since(self, moment: float) -> int:
        return round((self._agent._clock() - moment) * 1000)


def _expected_turn(response: LLMResponse, purpose: RequestPurpose) -> AssistantTurn:
    """The response's turn, if the response is one that this request allows.

    ``AnthropicClient`` refuses most of these cases itself. Another client might not.
    """
    turn = response.turn
    if (
        turn is None
        or response.stop_reason is StopReason.STOP_SEQUENCE  # the loop never sets one
        or (turn.tool_calls and purpose is not RequestPurpose.TOOLS)
    ):
        raise LLMResponseError(
            "The model's response was not expected at this point.",
            request_id=response.request_id,
            usage=response.usage,
        )
    return turn


def _size(outcome: ToolOutcome) -> int:
    return len(outcome.content.encode("utf-8"))


def _status(outcome: ToolOutcome) -> ToolCallStatus:
    if outcome.reason is None:
        return ToolCallStatus.SUCCESS
    return ToolCallStatus.BLOCKED if outcome.is_blocked else ToolCallStatus.ERROR


# --- Answers ---------------------------------------------------------------------------------


def _parse[OutputT: BaseModel](
    model: type[OutputT], text: str, field_names: frozenset[str]
) -> tuple[OutputT | None, tuple[str, ...]]:
    """Validate an answer. Returns it, or a description of each problem that is safe to repeat.

    Nothing is raised for an invalid answer, because the errors contain the model's output.
    """
    try:
        # Pydantic alone would accept duplicate keys, and keep the last one.
        _, normalized = normalize_json(text)
    except ValueError:
        return None, (
            "- (whole answer): not valid JSON with unique keys, finite numbers and valid Unicode",
        )
    try:
        return model.model_validate_json(normalized), ()
    except ValidationError as error:
        errors = error.errors(include_url=False, include_context=False, include_input=False)
    return None, tuple(
        f"- {_describe_location(problem['loc'], field_names)}: {problem['type']}"
        for problem in errors[:MAX_CORRECTION_ENTRIES]
    )


def _describe_location(location: tuple[int | str, ...], field_names: frozenset[str]) -> str:
    """Where a problem is, using only list positions and names from our own schema."""
    parts = (
        str(part) if isinstance(part, int) or part in field_names else "(unlisted field)"
        for part in location
    )
    return ".".join(parts) or "(whole answer)"


def _field_names(schema: Any) -> frozenset[str]:
    """Every field name that a JSON Schema defines, at any level."""
    names: set[str] = set()
    if isinstance(schema, dict):
        properties = schema.get("properties")
        if isinstance(properties, dict):
            names.update(properties)
        children = list(schema.values())
    else:
        children = schema if isinstance(schema, list) else []
    return frozenset(names.union(*(_field_names(child) for child in children)))


def _correction(problems: tuple[str, ...]) -> LLMMessage:
    lines = (
        "Your answer was not valid. Fix these problems and give the complete answer again:",
        *problems,
    )
    return LLMMessage(role=MessageRole.USER, content="\n".join(lines))
