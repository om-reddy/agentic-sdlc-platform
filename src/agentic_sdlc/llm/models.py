"""Provider-neutral request and response models for one LLM request (ADR-0008, ADR-0009).

These models describe what an agent asks for and what it gets back, without any provider's
types. A provider adapter (for example the Anthropic adapter, added in a later step) maps
them to and from its own API.

Conventions, shared with the domain models:
- Models are immutable (``frozen``) and reject unknown fields (``extra="forbid"``).
- Every limit is validated when a model is created, so an invalid request can never reach a
  provider and an invalid response can never reach an agent.
- Validation errors hide the rejected input in their text, and fields that hold tool data or
  provider content are left out of ``repr``. Neither makes serialization safe: ``model_dump``
  and ``ValidationError.errors()`` still contain everything, so neither may be logged.

A conversation is a tuple of ``LLMMessage``, ``AssistantTurn`` and ``ToolResults``. The caller
owns it and only ever adds to the end; clients keep no state between requests.
"""

import json
from enum import StrEnum
from typing import Annotated, Any, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

MAX_OUTPUT_TOKENS = 16_000
"""Project ceiling for ``max_tokens`` (ADR-0008). The 8,000 default belongs to the settings."""

MAX_SYSTEM_CHARS = 20_000
"""Sanity limit for the system prompt. Cost is bounded by the agent's own input limits."""

MAX_MESSAGE_CHARS = 100_000
"""Sanity limit for the text of one message."""

MAX_MESSAGES = 50
"""Sanity limit for the number of messages in one request."""

MAX_MODEL_ID_CHARS = 100

MAX_OUTPUT_SCHEMA_CHARS = 50_000
"""Sanity limit for a schema's JSON text, before and after normalization."""

MAX_TOOLS = 20
"""Sanity limit for the tools in one request."""

MAX_TOOL_NAME_CHARS = 128
MAX_TOOL_DESCRIPTION_CHARS = 5_000

MAX_TOOL_CALL_ID_CHARS = 256
"""Sanity limit for a call ID. Providers choose the format, so only the length is limited."""

MAX_TOOL_ARGUMENTS_CHARS = 250_000
"""Sanity limit for one call's arguments: well above what ``MAX_OUTPUT_TOKENS`` should produce."""

MAX_PROVIDER_CONTENT_CHARS = 2_000_000
"""Sanity limit for one turn's provider content, which also holds encrypted reasoning."""

MAX_TOOL_RESULT_BYTES = 32 * 1024
"""Limit for one tool result, as UTF-8 (ADR-0009)."""


def _not_blank(value: str) -> str:
    # Whitespace is kept as written (it can matter in prompts); only all-blank text is rejected.
    if not value.strip():
        raise ValueError("must not be empty or only whitespace")
    return value


def _no_whitespace(value: str) -> str:
    if any(character.isspace() for character in value):
        raise ValueError("must not contain whitespace")
    return value


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # json.loads would silently keep only the last of two equal keys.
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def normalize_json(value: str) -> tuple[Any, str]:
    """Parse JSON text strictly. Returns the value and its text without optional whitespace.

    Key order is kept, because a provider may write its answer in schema order.

    Raises:
        ValueError: malformed JSON, duplicate keys, a non-finite number, invalid Unicode or
            nesting that is too deep. The message is fixed.
    """
    try:
        parsed = json.loads(value, object_pairs_hook=_unique_keys)
        # allow_nan=False rejects NaN and infinities, which json.loads accepts.
        normalized = json.dumps(parsed, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        normalized.encode("utf-8")  # rejects lone surrogates, which could not be sent
    except (ValueError, RecursionError):
        # Fixed text, so the message never quotes the input. "from None" only hides the
        # original error from tracebacks: it stays in __context__, and may hold the input.
        raise ValueError(
            "must be valid JSON with unique keys, finite numbers and valid Unicode"
        ) from None
    return parsed, normalized


def _normalize_schema(value: str) -> str:
    schema, normalized = normalize_json(value)
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise ValueError("must declare an object as its root type")
    if len(normalized) > MAX_OUTPUT_SCHEMA_CHARS:  # for example, 1e15 is written out in full
        raise ValueError("must not exceed the size limit after normalization")
    return normalized


def _normalize_arguments(value: str) -> str:
    arguments, normalized = normalize_json(value)
    if not isinstance(arguments, dict):
        raise ValueError("must be a JSON object")
    return normalized


def _normalize_provider_content(value: str) -> str:
    return normalize_json(value)[1]


def _within_result_limit(value: str) -> str:
    if len(value.encode("utf-8")) > MAX_TOOL_RESULT_BYTES:
        raise ValueError(f"must not exceed {MAX_TOOL_RESULT_BYTES} bytes as UTF-8")
    return value


ModelId = Annotated[
    str,
    Field(min_length=1, max_length=MAX_MODEL_ID_CHARS),
    AfterValidator(_no_whitespace),
]
SystemText = Annotated[str, Field(max_length=MAX_SYSTEM_CHARS), AfterValidator(_not_blank)]
MessageText = Annotated[str, Field(max_length=MAX_MESSAGE_CHARS), AfterValidator(_not_blank)]
ResponseText = Annotated[str, AfterValidator(_not_blank)]
TokenCount = Annotated[int, Field(strict=True, ge=0)]  # strict: "5" or True isn't a count
# Field's limits are checked first, so oversized text is never parsed.
SchemaText = Annotated[
    str,
    Field(max_length=MAX_OUTPUT_SCHEMA_CHARS, repr=False),
    AfterValidator(_normalize_schema),
]
ToolCallId = Annotated[str, Field(min_length=1, max_length=MAX_TOOL_CALL_ID_CHARS, repr=False)]


class _LLMModel(BaseModel):
    """Base class for the LLM models: immutable and strict about unknown fields."""

    # Prompts, schemas and tool data are kept out of the text of validation errors. Pydantic
    # applies this from the outermost model only, so every model needs it.
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)


class ReasoningEffort(StrEnum):
    """How much reasoning the caller asks for, from least to most.

    A provider-neutral preference, not a guarantee: models differ in which levels they
    accept, and some accept none. A provider adapter sends a level only to models it has
    verified to support that level, and omits it otherwise (ADR-0008).
    """

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"


class MessageRole(StrEnum):
    """Who wrote a message in the conversation."""

    USER = "user"
    ASSISTANT = "assistant"


class StopReason(StrEnum):
    """Why the model stopped writing."""

    END_TURN = "end_turn"  # finished normally
    STOP_SEQUENCE = "stop_sequence"  # reached a caller-defined stop sequence
    TOOL_USE = "tool_use"  # waiting for the results of its tool calls
    MAX_TOKENS = "max_tokens"  # cut off by max_tokens: raised as LLMOutputTruncatedError
    REFUSAL = "refusal"  # declined by a safety classifier: raised as LLMRefusalError


USABLE_STOP_REASONS: frozenset[StopReason] = frozenset(
    {StopReason.END_TURN, StopReason.STOP_SEQUENCE, StopReason.TOOL_USE}
)
"""Stop reasons that produce a usable response; the others are reported as errors."""


class LLMMessage(_LLMModel):
    """One plain-text message in the conversation sent to the model."""

    role: MessageRole
    content: MessageText


class ToolChoice(StrEnum):
    """Whether the model may call the tools offered in a request."""

    AUTO = "auto"  # the model decides
    NONE = "none"  # the tools stay declared, but the model must answer without them


class ToolDefinition(_LLMModel):
    """A tool the model may ask for: what it is called, what it does and what it accepts.

    It describes the tool only. Running it, and validating its arguments, is the caller's job.
    """

    # The characters and length that Anthropic documents; also safe to log.
    name: Annotated[str, Field(max_length=MAX_TOOL_NAME_CHARS, pattern=r"^[a-zA-Z0-9_-]+$")]
    description: Annotated[
        str, Field(max_length=MAX_TOOL_DESCRIPTION_CHARS), AfterValidator(_not_blank)
    ]
    input_schema: SchemaText  # JSON Schema text for the arguments, normalized


class ToolCall(_LLMModel):
    """The model's request to run one tool.

    Everything here is untrusted model output. The name may match no tool, and the arguments
    are only known to be a JSON object: the caller must validate both before running anything.
    """

    call_id: ToolCallId
    name: Annotated[str, Field(min_length=1, max_length=MAX_TOOL_NAME_CHARS)]
    arguments: Annotated[
        str,
        Field(max_length=MAX_TOOL_ARGUMENTS_CHARS, repr=False),
        AfterValidator(_normalize_arguments),
    ]


class ToolResult(_LLMModel):
    """What the caller reports back for one tool call."""

    call_id: ToolCallId
    # max_length rejects very long text early. It also makes Pydantic reject invalid Unicode,
    # which it does only for fields with a length limit.
    content: Annotated[
        str,
        Field(max_length=MAX_TOOL_RESULT_BYTES, repr=False),
        AfterValidator(_within_result_limit),
    ]
    is_error: bool = False


class ToolResults(_LLMModel):
    """The results for every tool call in the assistant turn just before them."""

    results: tuple[ToolResult, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_unique_ids(self) -> Self:
        if len({result.call_id for result in self.results}) != len(self.results):
            raise ValueError("a tool call must not have more than one result")
        return self


class OpaqueProviderContent(_LLMModel):
    """An assistant turn exactly as its provider returned it, to be sent back unchanged.

    It may hold encrypted reasoning and block types this package doesn't know. Only the adapter
    named by ``provider`` may read ``payload``; no other code should inspect, change or log it.
    """

    provider: Annotated[str, Field(min_length=1, max_length=50)]
    payload: Annotated[  # JSON text, so it is immutable at every level
        str,
        Field(max_length=MAX_PROVIDER_CONTENT_CHARS, repr=False),
        AfterValidator(_normalize_provider_content),
    ]


class AssistantTurn(_LLMModel):
    """One answer from the model, in a form that can be added to a conversation.

    ``text`` and ``tool_calls`` are a readable view of ``provider_content``, which is what an
    adapter sends back. This model can't compare the two, because only the adapter understands
    the payload: the adapter must check that they agree before it sends the turn.
    """

    text: Annotated[str, Field(repr=False)]  # may be blank only when there are tool calls
    tool_calls: tuple[ToolCall, ...] = ()
    provider_content: OpaqueProviderContent

    @model_validator(mode="after")
    def _check_content(self) -> Self:
        if not self.tool_calls and not self.text.strip():
            raise ValueError("a turn without tool calls must have text")
        if len({call.call_id for call in self.tool_calls}) != len(self.tool_calls):
            raise ValueError("tool call IDs must be unique within a turn")
        return self


ConversationItem = LLMMessage | AssistantTurn | ToolResults


def _role_of(item: ConversationItem) -> MessageRole:
    if isinstance(item, LLMMessage):
        return item.role
    return MessageRole.ASSISTANT if isinstance(item, AssistantTurn) else MessageRole.USER


def _call_ids(item: ConversationItem | None) -> set[str]:
    return {call.call_id for call in item.tool_calls} if isinstance(item, AssistantTurn) else set()


def _result_ids(item: ConversationItem) -> set[str]:
    return {result.call_id for result in item.results} if isinstance(item, ToolResults) else set()


class OutputSchema(_LLMModel):
    """The JSON Schema that a model's answer should follow.

    Held as normalized JSON text rather than a dictionary, so it is immutable at every level.
    Two schemas are equal when their normalized text is equal. That compares how they are
    written, not what they mean: the same keys in another order make a different schema.

    Only the basics are checked (see ``_normalize_schema``), not whether the text is a correct
    JSON Schema or whether a provider supports it. A provider adapter checks the latter.
    """

    json_schema: SchemaText

    @classmethod
    def from_model(cls, model: type[BaseModel]) -> Self:
        """Generate the schema from a Pydantic model, which stays the single source of truth."""
        return cls(json_schema=json.dumps(model.model_json_schema()))

    def to_dict(self) -> dict[str, Any]:
        """The schema as a new dictionary, which the caller owns and may change."""
        schema: dict[str, Any] = json.loads(self.json_schema)
        return schema


class LLMRequest(_LLMModel):
    """One logical request to a model: a system prompt and a conversation.

    The conversation must start with a user message, alternate between user and assistant,
    and end with a user message. Ending with an assistant message ("prefill") is rejected
    because current models refuse it, and catching it here avoids a wasted network call.

    ``ToolResults`` count as a user message. They must directly follow the assistant turn whose
    calls they answer, with exactly one result for each call. ``tools`` must be the same in
    every request of a conversation; this model sees one request, so the caller ensures that.

    With an ``output_schema``, the provider is asked to answer in JSON that follows it. The
    answer is still untrusted text: the caller must validate it.
    """

    model: ModelId
    system: SystemText
    messages: tuple[ConversationItem, ...] = Field(min_length=1, max_length=MAX_MESSAGES)
    max_tokens: int = Field(ge=1, le=MAX_OUTPUT_TOKENS)
    effort: ReasoningEffort | None = None  # None: use the provider's default
    output_schema: OutputSchema | None = None  # None: plain text
    tools: tuple[ToolDefinition, ...] = Field(default=(), max_length=MAX_TOOLS)
    tool_choice: ToolChoice = ToolChoice.AUTO  # has no effect without tools
    # None: use the client's setting. Not a deadline: a client may apply it to each wait for
    # data, so a slow answer can take longer in total.
    timeout_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    # False: the client must make at most one attempt, whatever its own setting is.
    allow_retries: bool = True

    @model_validator(mode="after")
    def _check_role_order(self) -> Self:
        roles = [_role_of(item) for item in self.messages]
        if roles[0] is not MessageRole.USER:
            raise ValueError("the first message must come from the user")
        for previous, current in zip(roles, roles[1:], strict=False):
            if previous is current:
                raise ValueError("messages must alternate between user and assistant")
        if roles[-1] is not MessageRole.USER:
            raise ValueError("the last message must come from the user")
        return self

    @model_validator(mode="after")
    def _check_tool_protocol(self) -> Self:
        for previous, current in zip((None, *self.messages), self.messages, strict=False):
            if _call_ids(previous) != _result_ids(current):
                raise ValueError(
                    "tool results must directly follow the calls they answer, "
                    "with exactly one result for each call"
                )
        if len({tool.name for tool in self.tools}) != len(self.tools):
            raise ValueError("tool names must be unique")
        if not self.tools and any(_call_ids(item) for item in self.messages):
            raise ValueError("a conversation with tool calls must declare its tools")
        if not self.tools and self.tool_choice is ToolChoice.NONE:
            raise ValueError("tool_choice 'none' needs tools to disable")
        return self


class TokenUsage(_LLMModel):
    """Tokens counted by the provider for one logical request."""

    input_tokens: TokenCount
    output_tokens: TokenCount  # includes any reasoning ("thinking") tokens
    cache_read_input_tokens: TokenCount = 0
    cache_creation_input_tokens: TokenCount = 0

    @property
    def total_tokens(self) -> int:
        """All tokens counted for the request: input, output and both cache counts."""
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_input_tokens
            + self.cache_creation_input_tokens
        )


class LLMResponse(_LLMModel):
    """A usable answer from the model.

    Only normal completions and complete tool requests are responses. A refusal or a truncated
    answer is raised as an error instead (see ``errors.py``), so callers never use partial or
    declined output by mistake.

    To continue the conversation, add ``turn`` to it unchanged. Clients always set it. It is
    optional only so that code that reads just ``text`` can build a response without one.
    """

    text: str  # exactly as the model wrote it; may be blank only for TOOL_USE
    model: ModelId
    stop_reason: StopReason
    usage: TokenUsage
    request_id: str | None = None  # the provider's request ID, for logs and support
    turn: AssistantTurn | None = None

    @model_validator(mode="after")
    def _check_stop_reason(self) -> Self:
        if self.stop_reason not in USABLE_STOP_REASONS:
            raise ValueError(
                f"stop reason {self.stop_reason.value!r} must be raised as an error, "
                "not returned as a response"
            )
        return self

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        has_calls = self.turn is not None and bool(self.turn.tool_calls)
        if has_calls is not (self.stop_reason is StopReason.TOOL_USE):
            raise ValueError("a response has tool calls exactly when its stop reason is tool_use")
        if self.turn is not None and self.turn.text != self.text:
            raise ValueError("text must be the same as the turn's text")
        if not has_calls and not self.text.strip():
            raise ValueError("text must not be empty or only whitespace")
        return self
