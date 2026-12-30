"""Offline tests for AnthropicClient, the Anthropic Messages API adapter (ADR-0008).

Every request goes to an ``httpx2.MockTransport``: a local function that records the request
and returns a canned response, so nothing leaves the process. The conftest fixtures remove
ANTHROPIC_* variables and block non-local connections; ``HOME`` is also pointed at an empty
folder so the SDK cannot find a real ``ant auth login`` profile.
"""

import json
import logging
import os
import socket
import traceback
from collections.abc import Callable, Iterator
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal

import anthropic
import httpx2
import pytest
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from agentic_sdlc.domain.requirements import Requirements
from agentic_sdlc.llm.anthropic_client import EFFORT_SUPPORTED_MODELS, AnthropicClient
from agentic_sdlc.llm.client import LLMClient
from agentic_sdlc.llm.errors import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMConnectionError,
    LLMError,
    LLMModelNotFoundError,
    LLMOutputTruncatedError,
    LLMRateLimitError,
    LLMRefusalError,
    LLMRequestError,
    LLMResponseError,
    LLMServiceError,
    LLMTimeoutError,
)
from agentic_sdlc.llm.models import (
    MAX_TOOL_ARGUMENTS_CHARS,
    MAX_TOOL_CALL_ID_CHARS,
    AssistantTurn,
    ConversationItem,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    MessageRole,
    OpaqueProviderContent,
    OutputSchema,
    ReasoningEffort,
    StopReason,
    TokenUsage,
    ToolCall,
    ToolChoice,
    ToolDefinition,
    ToolResult,
    ToolResults,
)
from agentic_sdlc.llm.settings import (
    ADAPTIVE_THINKING_MODELS,
    UNSUPPORTED_CREDENTIAL_VARIABLES,
    AnthropicSettings,
)
from conftest import NetworkAccessBlockedError

PLANTED_KEY = "sk-ant-test-PLANTED-not-real-0000"
ENVIRONMENT_KEY = "sk-ant-test-PLANTED-environment-only-1111"
"""Planted in the process environment; the adapter must only ever use the settings' key."""
CONSOLE_TOKEN = "PLANTED-console-access-token"
PROMPT_TEXT = "Acme Bookstore needs a wishlist feature"
SECRET_DETAIL = "PLANTED-provider-detail"
"""Text placed in provider error bodies; it must never reach our error messages."""

Handler = Callable[[httpx2.Request], httpx2.Response]


@pytest.fixture(autouse=True)
def no_real_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point HOME at an empty folder, so the SDK finds no ``ant auth login`` profile."""
    monkeypatch.setenv("HOME", str(tmp_path))


class Recorder:
    """A mock transport handler that replays responses in order and records requests."""

    def __init__(self, *responses: httpx2.Response) -> None:
        self.responses = list(responses)
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.responses.pop(0)

    @property
    def body(self) -> dict[str, Any]:
        """The JSON body of the only request sent."""
        assert len(self.requests) == 1
        body: dict[str, Any] = json.loads(self.requests[0].content)
        return body


def message_json(
    *,
    content: list[dict[str, Any]] | None = None,
    stop_reason: str | None = "end_turn",
    model: str = "claude-haiku-5-5",
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": "msg_test_0001",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content if content is not None else [{"type": "text", "text": "Stories."}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": usage if usage is not None else {"input_tokens": 12, "output_tokens": 7},
    }


def ok(**kwargs: Any) -> httpx2.Response:
    return httpx2.Response(200, json=message_json(**kwargs), headers={"request-id": "req_ok_1"})


def failure(status: int, *, retry: bool = False) -> httpx2.Response:
    headers = {"request-id": f"req_err_{status}"}
    if retry:
        headers["retry-after-ms"] = "1"  # keeps SDK retries from sleeping in tests
    body = {"type": "error", "error": {"type": "api_error", "message": SECRET_DETAIL}}
    return httpx2.Response(status, json=body, headers=headers)


def write_console_profile(
    home: Path,
    *,
    config: str | None = None,
    name: str = "default",
    token: str = CONSOLE_TOKEN,
    config_dir: Path | None = None,
) -> Path:
    """Write a fake ``ant auth login`` profile and return its configuration directory.

    The profile goes in ``config_dir``, or the SDK's default location under ``home``. It has
    no ``client_id``, so the SDK reads the access token from the file and never tries to
    refresh it over the network.
    """
    config_dir = config_dir or home / ".config" / "anthropic"
    (config_dir / "configs").mkdir(parents=True, exist_ok=True)
    (config_dir / "credentials").mkdir(exist_ok=True)
    profile_config = config or json.dumps(
        {"authentication": {"type": "user_oauth"}, "workspace_id": "wrkspc_acme_test"}
    )
    config_file = config_dir / "configs" / f"{name}.json"
    config_file.write_text(profile_config, encoding="utf-8")
    config_file.chmod(0o644)
    credentials_file = config_dir / "credentials" / f"{name}.json"
    credentials_file.write_text(json.dumps({"access_token": token}), encoding="utf-8")
    credentials_file.chmod(0o600)
    return config_dir


def make_client(
    handler: Handler, *, api_key: str | None = PLANTED_KEY, **settings: Any
) -> AnthropicClient:
    settings.setdefault("max_retries", 0)
    config = AnthropicSettings(
        api_key=SecretStr(api_key) if api_key is not None else None, **settings
    )
    transport = httpx2.MockTransport(handler)
    return AnthropicClient(config, http_client=anthropic.DefaultHttpxClient(transport=transport))


def ask(
    *,
    model: str = "claude-haiku-5-5",
    effort: ReasoningEffort | None = None,
    messages: tuple[ConversationItem, ...] | None = None,
    output_schema: OutputSchema | None = None,
    **tool_values: Any,
) -> LLMRequest:
    return LLMRequest(
        model=model,
        system="You write user stories.",
        messages=messages or (LLMMessage(role=MessageRole.USER, content=PROMPT_TEXT),),
        max_tokens=500,
        effort=effort,
        output_schema=output_schema,
        **tool_values,
    )


def assert_safe(error: BaseException) -> None:
    """The error text contains no credential, provider detail or prompt."""
    for text in (str(error), repr(error)):
        assert PLANTED_KEY not in text
        assert "Bearer" not in text
        assert SECRET_DETAIL not in text
        assert PROMPT_TEXT not in text


class TestRequest:
    def test_sends_one_messages_request_to_the_configured_url(self) -> None:
        recorder = Recorder(ok())
        make_client(recorder).complete(ask())
        assert len(recorder.requests) == 1
        assert recorder.requests[0].method == "POST"
        assert str(recorder.requests[0].url) == "https://api.anthropic.com/v1/messages"

    def test_uses_the_request_values(self) -> None:
        recorder = Recorder(ok())
        make_client(recorder, model="claude-other", max_tokens=9_000).complete(ask())
        assert recorder.body["model"] == "claude-haiku-5-5"
        assert recorder.body["max_tokens"] == 500
        assert recorder.body["system"] == "You write user stories."
        assert recorder.body["messages"] == [{"role": "user", "content": PROMPT_TEXT}]

    def test_sends_a_whole_conversation_in_order(self) -> None:
        recorder = Recorder(ok())
        conversation = (
            LLMMessage(role=MessageRole.USER, content="first"),
            LLMMessage(role=MessageRole.ASSISTANT, content="reply"),
            LLMMessage(role=MessageRole.USER, content="second"),
        )
        make_client(recorder).complete(ask(messages=conversation))
        assert [m["role"] for m in recorder.body["messages"]] == ["user", "assistant", "user"]

    def test_sends_no_thinking_sampling_tools_or_streaming(self) -> None:
        recorder = Recorder(ok())
        make_client(recorder).complete(ask(effort=ReasoningEffort.LOW))
        for field in ("thinking", "temperature", "top_p", "top_k", "tools", "stream"):
            assert field not in recorder.body

    def test_uses_a_custom_base_url(self) -> None:
        recorder = Recorder(ok())
        client = make_client(recorder, base_url="https://llm-proxy.acme-bookstore.test")
        client.complete(ask())
        assert recorder.requests[0].url.host == "llm-proxy.acme-bookstore.test"

    def test_ignores_anthropic_base_url(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://elsewhere.example.test")
        recorder = Recorder(ok())
        make_client(recorder).complete(ask())
        assert recorder.requests[0].url.host == "api.anthropic.com"


class TestEffort:
    @pytest.mark.parametrize("level", list(ReasoningEffort))
    def test_is_sent_to_a_supported_model(self, level: ReasoningEffort) -> None:
        recorder = Recorder(ok())
        make_client(recorder).complete(ask(effort=level))
        assert recorder.body["output_config"] == {"effort": level.value}

    def test_is_omitted_for_an_unlisted_model(self) -> None:
        recorder = Recorder(ok(model="claude-unlisted"))
        make_client(recorder).complete(ask(model="claude-unlisted", effort=ReasoningEffort.HIGH))
        assert "output_config" not in recorder.body

    def test_is_omitted_when_the_request_has_none(self) -> None:
        recorder = Recorder(ok())
        make_client(recorder).complete(ask(effort=None))
        assert "output_config" not in recorder.body

    def test_supported_models_list_starts_with_haiku_5_5(self) -> None:
        assert frozenset({"claude-haiku-5-5"}) == EFFORT_SUPPORTED_MODELS


class Closed(BaseModel):
    """Base for test models: like the project's models, it forbids unlisted fields."""

    model_config = ConfigDict(extra="forbid")


class Book(Closed):
    title: str = Field(max_length=200)


class TextMap(Closed):
    notes: dict[str, str]


class AnyMap(Closed):
    notes: dict[str, Any]


class OptionalMap(Closed):
    notes: dict[str, int] | None


class NestedMap(Closed):
    pages: list[TextMap]


class PatternMap(Closed):
    notes: dict[Annotated[str, Field(pattern="^n")], str]


class ExtraAllowed(BaseModel):
    model_config = ConfigDict(extra="allow")
    title: str


class ExtraNotForbidden(BaseModel):
    title: str


class EverySupportedFeature(Closed):
    book: Book
    books: list[Book] = Field(min_length=2, max_length=5)
    subtitle: str | None = None
    status: Literal["draft", "final"]
    kind: Literal["book"]
    published: date
    pages: int = Field(ge=1, lt=5_000, multiple_of=2)
    price: float = Field(gt=0, le=100)
    tags: set[str]
    code: str = Field(pattern="^B[0-9]+$")


BOOK_SCHEMA = OutputSchema.from_model(Book)
SENT_BOOK_FORMAT = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "title": "Book",
        "properties": {
            "title": {"type": "string", "title": "Title", "description": "{maxLength: 200}"}
        },
        "required": ["title"],
        "additionalProperties": False,
    },
}


def raw_schema(**keywords: Any) -> OutputSchema:
    """A closed object with extra keywords that Pydantic would not normally generate."""
    closed = {"type": "object", "properties": {}, "additionalProperties": False}
    return OutputSchema(json_schema=json.dumps({**closed, **keywords}))


def subschemas(value: Any) -> Iterator[dict[str, Any]]:
    """Every schema in a sent schema, found without using the adapter's own code."""
    yield value
    children = [*value.get("$defs", {}).values(), *value.get("properties", {}).values()]
    for child in [*children, *([value["items"]] if "items" in value else [])]:
        yield from subschemas(child)


class TestPlainTextRequestsAreUnchanged:
    PLAIN_BODY = {
        "model": "claude-haiku-5-5",
        "system": "You write user stories.",
        "messages": [{"role": "user", "content": PROMPT_TEXT}],
        "max_tokens": 500,
    }

    def test_without_effort(self) -> None:
        recorder = Recorder(ok())
        make_client(recorder).complete(ask())
        assert recorder.body == self.PLAIN_BODY

    def test_with_effort(self) -> None:
        recorder = Recorder(ok())
        make_client(recorder).complete(ask(effort=ReasoningEffort.HIGH))
        assert recorder.body == {**self.PLAIN_BODY, "output_config": {"effort": "high"}}


class TestStructuredOutput:
    def test_sends_the_schema_without_effort(self) -> None:
        recorder = Recorder(ok())
        make_client(recorder).complete(ask(output_schema=BOOK_SCHEMA))
        assert recorder.body["output_config"] == {"format": SENT_BOOK_FORMAT}

    def test_sends_the_schema_with_effort(self) -> None:
        recorder = Recorder(ok())
        request = ask(output_schema=BOOK_SCHEMA, effort=ReasoningEffort.LOW)
        make_client(recorder).complete(request)
        assert recorder.body["output_config"] == {"effort": "low", "format": SENT_BOOK_FORMAT}

    def test_sends_only_the_schema_when_the_model_does_not_support_effort(self) -> None:
        recorder = Recorder(ok(model="claude-unlisted"))
        request = ask(
            model="claude-unlisted", output_schema=BOOK_SCHEMA, effort=ReasoningEffort.LOW
        )
        make_client(recorder).complete(request)
        assert recorder.body["output_config"] == {"format": SENT_BOOK_FORMAT}

    def test_the_answer_is_returned_as_unvalidated_text(self) -> None:
        text = '{"title": 5}'  # breaks the schema: checking it is the caller's job
        recorder = Recorder(ok(content=[{"type": "text", "text": text}]))
        assert make_client(recorder).complete(ask(output_schema=BOOK_SCHEMA)).text == text

    @pytest.mark.parametrize(
        ("stop_reason", "expected"),
        [
            ("max_tokens", LLMOutputTruncatedError),
            ("refusal", LLMRefusalError),
            ("schema_enforcement_failed", LLMResponseError),
        ],
    )
    def test_incomplete_answers_are_errors(
        self, stop_reason: str, expected: type[LLMError]
    ) -> None:
        recorder = Recorder(ok(stop_reason=stop_reason))
        with pytest.raises(expected) as caught:
            make_client(recorder).complete(ask(output_schema=BOOK_SCHEMA))
        assert type(caught.value) is expected

    def test_a_schema_the_provider_rejects_is_a_request_error(self) -> None:
        recorder = Recorder(failure(400))
        with pytest.raises(LLMRequestError) as caught:
            make_client(recorder).complete(ask(output_schema=BOOK_SCHEMA))
        assert caught.value.status_code == 400
        assert_safe(caught.value)


class TestRequirementsSchema:
    """The real Requirements schema, as it would be sent. Proves nothing about the live API."""

    SUPPORTED_KEYWORDS = {
        "$defs",
        "$ref",
        "additionalProperties",
        "description",
        "items",
        "minItems",
        "properties",
        "required",
        "title",
        "type",
    }

    def sent_schema(self) -> dict[str, Any]:
        recorder = Recorder(ok())
        request = ask(output_schema=OutputSchema.from_model(Requirements))
        make_client(recorder).complete(request)
        schema: dict[str, Any] = recorder.body["output_config"]["format"]["schema"]
        return schema

    def test_uses_only_supported_keywords(self) -> None:
        for schema in subschemas(self.sent_schema()):
            assert set(schema) <= self.SUPPORTED_KEYWORDS
            assert schema.get("minItems", 0) in (0, 1)

    def test_every_object_is_closed_and_requires_every_field_in_order(self) -> None:
        objects = [s for s in subschemas(self.sent_schema()) if s.get("type") == "object"]
        assert len(objects) == 4
        for schema in objects:
            assert schema["additionalProperties"] is False
            assert schema["required"] == list(schema["properties"])

    def test_limits_that_are_not_sent_as_rules_become_hints(self) -> None:
        schema = self.sent_schema()
        assert "maxLength: 1000" in schema["properties"]["summary"]["description"]
        assert "maxItems: 10" in schema["properties"]["user_stories"]["description"]
        story = schema["$defs"]["UserStory"]["properties"]
        assert "pattern: ^US[1-9][0-9]?$" in story["label"]["description"]
        assert story["acceptance_criteria"]["minItems"] == 1


class TestUnsupportedSchemas:
    @pytest.mark.parametrize(
        "model",
        [TextMap, AnyMap, OptionalMap, NestedMap, PatternMap, ExtraAllowed, ExtraNotForbidden],
        ids=lambda model: model.__name__,
    )
    def test_objects_that_allow_unlisted_fields_are_rejected_before_sending(
        self, model: type[BaseModel]
    ) -> None:
        recorder = Recorder()
        with pytest.raises(LLMRequestError, match="allows unlisted fields") as caught:
            make_client(recorder).complete(ask(output_schema=OutputSchema.from_model(model)))
        assert recorder.requests == []
        assert caught.value.status_code is None

    def test_the_sdk_would_silently_close_a_free_form_dictionary(self) -> None:
        # Why the adapter checks first. If this fails after an upgrade, review that check.
        sent = anthropic.transform_schema(TextMap.model_json_schema())["properties"]["notes"]
        assert sent["properties"] == {}
        assert sent["additionalProperties"] is False

    def test_the_supported_subset_covers_common_pydantic_fields(self) -> None:
        recorder = Recorder(ok())
        schema = OutputSchema.from_model(EverySupportedFeature)
        make_client(recorder).complete(ask(output_schema=schema))
        sent = recorder.body["output_config"]["format"]["schema"]["properties"]
        assert sent["book"] == {"$ref": "#/$defs/Book"}
        assert sent["books"]["description"] == "{maxItems: 5, minItems: 2}"
        assert [option["type"] for option in sent["subtitle"]["anyOf"]] == ["string", "null"]
        assert sent["status"]["enum"] == ["draft", "final"]
        assert sent["kind"]["const"] == "book"
        assert sent["published"]["format"] == "date"

    @pytest.mark.parametrize("name", ["type", "additionalProperties", "properties", "$ref"])
    def test_fields_named_like_schema_keywords_are_allowed(self, name: str) -> None:
        recorder = Recorder(ok())
        schema = raw_schema(properties={name: {"type": "string"}})
        make_client(recorder).complete(ask(output_schema=schema))
        assert len(recorder.requests) == 1

    @pytest.mark.parametrize(
        "part",
        [
            {},
            True,
            {"not": {"type": "string"}},
            {"type": "array", "items": True},
            {"type": "object", "properties": ["x"], "additionalProperties": False},
        ],
        ids=["any_value", "boolean", "not", "boolean_items", "malformed_properties"],
    )
    def test_malformed_or_untyped_schemas_are_rejected_before_sending(self, part: Any) -> None:
        recorder = Recorder()
        with pytest.raises(LLMRequestError, match="features that the model service"):
            make_client(recorder).complete(ask(output_schema=raw_schema(properties={"x": part})))
        assert recorder.requests == []

    @pytest.mark.parametrize(
        "part",
        [
            {"type": "array", "prefixItems": [{"type": "object"}]},
            {"type": "array", "contains": {"type": "string"}},
            {"allOf": [{"type": "string"}]},
            {"oneOf": [{"type": "string"}]},
            {"type": "string", "not": {"const": "x"}},
            {"type": "string", "if": {"const": "x"}, "then": {"minLength": 1}},
            {"properties": {"a": {"type": "string"}}},
            {"properties": {"a": {"type": "string"}}, "anyOf": [{"type": "string"}]},
            {"enum": ["x"], "additionalProperties": False},
            {"type": "string", "anyOf": [{"type": "string"}]},
            {"$ref": "#/$defs/Text", "maxLength": 3},
            {"$ref": "https://schemas.acme-bookstore.test/book.json"},
            {"$ref": "#"},
            {"type": "string", "x-internal": True},
        ],
        ids=[
            "prefix_items",
            "contains",
            "all_of",
            "one_of",
            "not",
            "conditional",
            "implicit_object",
            "implicit_object_with_any_of",
            "object_rule_without_object_type",
            "any_of_with_type",
            "reference_with_rule",
            "external_reference",
            "recursive_root_reference",
            "unknown_keyword",
        ],
    )
    @pytest.mark.parametrize("position", ["property", "item", "any_of", "definition"])
    def test_constructs_outside_the_subset_are_rejected_wherever_they_appear(
        self, part: dict[str, Any], position: str
    ) -> None:
        definitions: dict[str, Any] = {"Text": {"type": "string"}}
        properties: dict[str, Any] = {}
        if position == "property":
            properties["x"] = part
        elif position == "item":
            properties["x"] = {"type": "array", "items": part}
        elif position == "any_of":
            properties["x"] = {"anyOf": [part, {"type": "null"}]}
        else:
            definitions["Part"] = part
        schema = raw_schema(properties=properties, **{"$defs": definitions})
        recorder = Recorder()
        with pytest.raises(LLMRequestError, match="features that the model service"):
            make_client(recorder).complete(ask(output_schema=schema))
        assert recorder.requests == []

    @pytest.mark.parametrize(
        "keywords",
        [
            {"$ref": "#/$defs/Text", "$defs": {"Text": {"type": "string"}}},
            {"anyOf": [{"type": "string"}]},
            {"if": {"required": ["a"]}, "then": {"required": ["b"]}},
            {"dependentSchemas": {"a": {"type": "object"}}},
            {"propertyNames": {"type": "string"}},
            {"patternProperties": {"^a": {"type": "string"}}},
        ],
        ids=[
            "reference",
            "any_of",
            "conditional",
            "dependent_schemas",
            "property_names",
            "pattern_properties",
        ],
    )
    def test_constructs_outside_the_subset_are_rejected_on_a_closed_object(
        self, keywords: dict[str, Any]
    ) -> None:
        recorder = Recorder()
        with pytest.raises(LLMRequestError, match="features that the model service"):
            make_client(recorder).complete(ask(output_schema=raw_schema(**keywords)))
        assert recorder.requests == []

    def test_open_objects_are_rejected_before_the_sdk_converts_them(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def unexpected(schema: Any) -> Any:
            raise AssertionError("transform_schema was called")

        monkeypatch.setattr(anthropic, "transform_schema", unexpected)
        with pytest.raises(LLMRequestError, match="allows unlisted fields"):
            make_client(Recorder()).complete(ask(output_schema=OutputSchema.from_model(TextMap)))

    def test_a_schema_nested_too_deeply_is_rejected_before_sending(self) -> None:
        part: dict[str, Any] = {"type": "string"}
        for _ in range(1_500):  # beyond Python's default recursion limit
            part = {"type": "array", "items": part}
        recorder = Recorder()
        with pytest.raises(LLMRequestError):
            make_client(recorder).complete(ask(output_schema=raw_schema(properties={"x": part})))
        assert recorder.requests == []

    @pytest.mark.parametrize(
        "part",
        [
            {"title": SECRET_DETAIL},
            {"type": "object", "title": SECRET_DETAIL, "properties": SECRET_DETAIL},
            {"type": "object", "title": SECRET_DETAIL, "additionalProperties": True},
        ],
        ids=["no_type", "malformed", "open_object"],
    )
    def test_errors_and_logs_never_contain_the_schema(
        self, part: dict[str, Any], caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)
        schema = raw_schema(properties={SECRET_DETAIL: part})
        with pytest.raises(LLMRequestError) as caught:
            make_client(Recorder()).complete(ask(output_schema=schema))
        assert_safe(caught.value)
        assert caught.value.__cause__ is None
        assert SECRET_DETAIL not in "".join(traceback.format_exception(caught.value))
        assert SECRET_DETAIL not in caplog.text

    def test_the_original_error_is_hidden_from_tracebacks_but_still_attached(self) -> None:
        # Documents the limit of "raise ... from None": the message and a normal traceback are
        # safe, but the error object still leads to the original error through __context__.
        schema = raw_schema(properties={"x": {"title": SECRET_DETAIL}})
        with pytest.raises(LLMRequestError) as caught:
            make_client(Recorder()).complete(ask(output_schema=schema))
        error = caught.value
        assert error.__suppress_context__
        assert isinstance(error.__context__, ValueError)
        assert "direct cause" not in "".join(traceback.format_exception(error))
        assert "During handling" not in "".join(traceback.format_exception(error))


# --- Tool use and token counting (ADR-0009) -----------------------------------------------


class ReadFileInput(Closed):
    """What a fictional file tool accepts: one required and two optional arguments."""

    path: str = Field(min_length=1, max_length=200, description="Path inside the project.")
    encoding: Literal["utf-8", "ascii"] = "utf-8"
    max_lines: int | None = Field(default=None, ge=1)


READ_FILE = ToolDefinition(
    name="read_file",
    description="Read one text file of the project.",
    input_schema=json.dumps(ReadFileInput.model_json_schema()),
)
LIST_FILES = ToolDefinition(
    name="list_files",
    description="List the files of the project.",
    input_schema='{"type": "object", "properties": {}, "additionalProperties": false}',
)
TOOLS = (READ_FILE, LIST_FILES)
SECRET_OUTPUT = "PLANTED-model-output"


def tool_use(call_id: Any = "toolu_1", **overrides: Any) -> dict[str, Any]:
    block = {"type": "tool_use", "id": call_id, "name": "read_file", "input": {"path": "a.md"}}
    return {**block, **overrides}


CONTENT: list[dict[str, Any]] = [
    {"type": "thinking", "thinking": "", "signature": "EqQB+/=="},
    {"type": "text", "text": "Reading é😀\u2028 ", "citations": None},
    {"type": "redacted_thinking", "data": "opaque=="},
    tool_use("toolu_1", input={"path": "docs/é.md", "n": 1.0, "none": None}, caller=None),
    {"type": "future_block", "text": SECRET_OUTPUT, "nested": {"b": [1, None], "a": 1e3}},
    {"type": "thinking", "thinking": "Second.", "signature": "s2", "added_later": {"k": []}},
    tool_use("toolu_2", name="list_files", input={}),
    {"type": "text", "text": "now."},
]


def raw_ok(content: str, stop_reason: str = "tool_use") -> httpx2.Response:
    """A response with content given as JSON text, for JSON that Python would not write."""
    body = json.dumps(message_json(content=[], stop_reason=stop_reason))
    body = body.replace('"content": []', f'"content": {content}')
    return httpx2.Response(200, content=body.encode(), headers={"content-type": "application/json"})


def tool_reply(content: list[dict[str, Any]] | None = None) -> LLMResponse:
    recorder = Recorder(ok(content=content or CONTENT, stop_reason="tool_use"))
    return make_client(recorder).complete(ask(tools=TOOLS))


def follow_up(turn: AssistantTurn, **values: Any) -> LLMRequest:
    """The request that answers every call in ``turn``."""
    answers = tuple(ToolResult(call_id=c.call_id, content="ok") for c in turn.tool_calls)
    question = LLMMessage(role=MessageRole.USER, content=PROMPT_TEXT)
    return ask(messages=(question, turn, ToolResults(results=answers)), tools=TOOLS, **values)


class TestToolRequest:
    def test_sends_strict_tools_with_adaptive_thinking(self) -> None:
        recorder = Recorder(ok())
        make_client(recorder).complete(ask(tools=(LIST_FILES,)))
        assert recorder.body == {
            **TestPlainTextRequestsAreUnchanged.PLAIN_BODY,
            "tools": [
                {
                    "name": "list_files",
                    "description": "List the files of the project.",
                    "input_schema": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                    "strict": True,
                }
            ],
            "tool_choice": {"type": "auto"},
            "thinking": {"type": "adaptive"},
        }

    def test_the_sent_schema_keeps_the_argument_contract(self) -> None:
        recorder = Recorder(ok())
        make_client(recorder).complete(ask(tools=(READ_FILE,)))
        sent = recorder.body["tools"][0]["input_schema"]
        original = json.loads(READ_FILE.input_schema)

        # What is kept as a rule: names, order, types, choices, what is required, and no extras.
        assert sent["type"] == "object"
        assert sent["additionalProperties"] is False
        assert sent["required"] == original["required"] == ["path"]
        assert list(sent["properties"]) == ["path", "encoding", "max_lines"]
        assert sent["properties"]["path"]["type"] == "string"
        encoding = sent["properties"]["encoding"]
        assert encoding["enum"] == ["utf-8", "ascii"]  # the type is dropped, but implied
        max_lines = sent["properties"]["max_lines"]
        assert [option["type"] for option in max_lines["anyOf"]] == ["integer", "null"]

        # What is only a hint: limits and defaults. They are loosened, never tightened or lost.
        path = sent["properties"]["path"]
        assert path["description"].startswith("Path inside the project.")
        assert "maxLength: 200" in path["description"]
        assert "default: utf-8" in encoding["description"]
        assert "minimum: 1" in max_lines["anyOf"][0]["description"]
        for schema in subschemas(sent):
            assert schema.keys().isdisjoint({"minLength", "maxLength", "minimum"})

    def test_arguments_that_break_a_hint_are_returned_for_the_caller_to_reject(self) -> None:
        reply = tool_reply([tool_use(input={"path": "", "max_lines": 0})])
        assert reply.turn is not None
        with pytest.raises(ValueError, match="2 validation errors"):
            ReadFileInput.model_validate_json(reply.turn.tool_calls[0].arguments)

    def test_an_unsupported_tool_schema_is_rejected_before_sending(self) -> None:
        for schema in ('{"type": "object"}', json.dumps(TextMap.model_json_schema())):
            recorder = Recorder()
            with pytest.raises(LLMRequestError, match="tool schema"):
                tool = LIST_FILES.model_copy(update={"input_schema": schema})
                make_client(recorder).complete(ask(tools=(tool,)))
            assert recorder.requests == []

    @pytest.mark.parametrize("choice", list(ToolChoice))
    @pytest.mark.parametrize("schema", [None, BOOK_SCHEMA], ids=["text", "json"])
    def test_tool_choice_combines_with_an_output_schema(
        self, choice: ToolChoice, schema: OutputSchema | None
    ) -> None:
        recorder = Recorder(ok())
        request = ask(tools=TOOLS, tool_choice=choice, output_schema=schema)
        make_client(recorder).complete(request)
        assert recorder.body["tool_choice"] == {"type": choice.value}
        assert len(recorder.body["tools"]) == 2
        assert recorder.body["thinking"] == {"type": "adaptive"}
        expected = {"format": SENT_BOOK_FORMAT} if schema else None
        assert recorder.body.get("output_config") == expected

    def test_tools_with_an_unverified_model_fail_before_any_request(self) -> None:
        assert frozenset({"claude-haiku-5-5"}) == ADAPTIVE_THINKING_MODELS
        recorder = Recorder()
        request = ask(model="claude-unlisted", tools=TOOLS)
        for send in (make_client(recorder).complete, make_client(recorder).count_input_tokens):
            with pytest.raises(LLMConfigurationError, match="claude-haiku-5-5"):
                send(request)
        assert recorder.requests == []

    def test_results_are_sent_in_one_user_message(self) -> None:
        reply = tool_reply()
        assert reply.turn is not None
        request = ask(
            tools=TOOLS,
            messages=(
                LLMMessage(role=MessageRole.USER, content=PROMPT_TEXT),
                reply.turn,
                ToolResults(
                    results=(
                        ToolResult(call_id="toolu_1", content="# Acme Bookstore"),
                        ToolResult(call_id="toolu_2", content="Not found.", is_error=True),
                    )
                ),
            ),
        )
        recorder = Recorder(ok())
        make_client(recorder).complete(request)
        assert recorder.body["messages"][2] == {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": "# Acme Bookstore",
                    "is_error": False,
                },
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_2",
                    "content": "Not found.",
                    "is_error": True,
                },
            ],
        }

    def test_the_timeout_is_passed_on_only_when_set(self) -> None:
        recorder = Recorder(ok(), ok())
        client = make_client(recorder, timeout_seconds=30)
        client.complete(ask(timeout_seconds=2.5))
        client.complete(ask())
        limits = [request.extensions["timeout"] for request in recorder.requests]
        # Four separate limits, each for one wait. None of them covers the whole request.
        assert limits[0] == {"connect": 2.5, "read": 2.5, "write": 2.5, "pool": 2.5}
        assert limits[1]["read"] == 30


class TestToolResponse:
    def test_maps_text_and_calls_and_keeps_everything_else_opaque(self) -> None:
        reply = tool_reply()
        assert reply.stop_reason is StopReason.TOOL_USE
        assert reply.text == "Reading é😀\u2028 now."
        assert reply.turn is not None
        assert reply.turn.text == reply.text
        assert reply.turn.tool_calls == (
            ToolCall(
                call_id="toolu_1",
                name="read_file",
                arguments='{"path": "docs/é.md", "n": 1.0, "none": null}',
            ),
            ToolCall(call_id="toolu_2", name="list_files", arguments="{}"),
        )
        assert reply.turn.provider_content.provider == "anthropic"

    def test_text_may_be_empty(self) -> None:
        assert tool_reply([tool_use()]).text == ""

    def test_an_answer_is_possible_when_tools_are_offered(self) -> None:
        for choice in ToolChoice:
            reply = make_client(Recorder(ok())).complete(ask(tools=TOOLS, tool_choice=choice))
            assert reply.stop_reason is StopReason.END_TURN
            assert reply.turn is not None
            assert (reply.turn.text, reply.turn.tool_calls) == ("Stories.", ())

    def test_a_name_that_matches_no_tool_is_passed_on(self) -> None:
        reply = tool_reply([tool_use(name="delete_all")])
        assert reply.turn is not None
        assert reply.turn.tool_calls[0].name == "delete_all"

    @pytest.mark.parametrize(
        "values",
        [{}, {"tools": TOOLS, "tool_choice": ToolChoice.NONE}],
        ids=["not_offered", "disabled"],
    )
    @pytest.mark.parametrize("reason", ["tool_use", "end_turn"])
    def test_a_call_without_available_tools_is_an_error(
        self, values: dict[str, Any], reason: str
    ) -> None:
        recorder = Recorder(ok(content=[tool_use()], stop_reason=reason))
        with pytest.raises(LLMResponseError) as caught:
            make_client(recorder).complete(ask(**values))
        assert caught.value.usage is not None

    @pytest.mark.parametrize(
        ("reason", "content"),
        [
            ("tool_use", [{"type": "text", "text": "No call."}]),
            ("tool_use", []),
            ("end_turn", [{"type": "text", "text": "Hi."}, tool_use()]),
            ("stop_sequence", [tool_use()]),
        ],
    )
    def test_the_stop_reason_must_match_the_calls(
        self, reason: str, content: list[dict[str, Any]]
    ) -> None:
        recorder = Recorder(ok(content=content, stop_reason=reason))
        with pytest.raises(LLMResponseError, match="does not match its tool calls"):
            make_client(recorder).complete(ask(tools=TOOLS))

    @pytest.mark.parametrize(
        ("reason", "expected"),
        [("max_tokens", LLMOutputTruncatedError), ("refusal", LLMRefusalError)],
    )
    def test_a_cut_off_call_is_never_returned(self, reason: str, expected: type[LLMError]) -> None:
        recorder = Recorder(ok(content=[tool_use(input={"path": "do"})], stop_reason=reason))
        with pytest.raises(expected):
            make_client(recorder).complete(ask(tools=TOOLS))

    @pytest.mark.parametrize(
        "content",
        [
            json.dumps([tool_use(input=SECRET_OUTPUT)]),
            json.dumps([tool_use(input=[SECRET_OUTPUT])]),
            json.dumps([tool_use(input=None)]),
            '[{"type": "tool_use", "id": "toolu_1", "name": "read_file"}]',
            '[{"type": "tool_use", "name": "read_file", "input": {}}]',
            json.dumps([tool_use(None)]),
            json.dumps([tool_use(5)]),
            json.dumps([tool_use("")]),
            json.dumps([tool_use("i" * (MAX_TOOL_CALL_ID_CHARS + 1))]),
            json.dumps([tool_use("same"), tool_use("same")]),
            json.dumps([tool_use(name=None)]),
            json.dumps([tool_use(name="")]),
            json.dumps([tool_use(name="n" * 129)]),
            json.dumps([tool_use(input={"path": "x" * MAX_TOOL_ARGUMENTS_CHARS})]),
            '[{"type": "tool_use", "id": "a", "name": "n", "input": {"n": NaN}}]',
            '[{"type": "tool_use", "id": "a", "name": "n", "input": {"n": 1e400}}]',
            json.dumps([tool_use(input={"path": "\ud800"})]),
            json.dumps([tool_use(), {"type": "future_block", "data": "\ud800"}]),
            f'[{json.dumps(tool_use())}, {{"type": "future_block", "n": Infinity}}]',
            json.dumps([tool_use(), {"type": "text", "text": None}]),
            json.dumps([tool_use(), {"no_type": SECRET_OUTPUT}]),
            json.dumps([tool_use(), SECRET_OUTPUT]),
            json.dumps([None]),
            json.dumps(SECRET_OUTPUT),
            "null",
            "5",
        ],
    )
    def test_malformed_content_is_a_safe_error(
        self, content: str, caplog: pytest.LogCaptureFixture, recwarn: pytest.WarningsRecorder
    ) -> None:
        caplog.set_level(logging.INFO)
        with pytest.raises(LLMResponseError, match="could not be used") as caught:
            make_client(Recorder(raw_ok(content))).complete(ask(tools=TOOLS))
        assert caught.value.usage == TokenUsage(input_tokens=12, output_tokens=7)
        assert caught.value.__cause__ is None
        assert SECRET_OUTPUT not in "".join(traceback.format_exception(caught.value))
        assert SECRET_OUTPUT not in caplog.text
        assert not recwarn.list


class TestReplay:
    """An assistant turn goes back exactly as it came, whatever blocks it holds."""

    def test_every_block_is_sent_back_unchanged_and_in_order(
        self, recwarn: pytest.WarningsRecorder
    ) -> None:
        reply = tool_reply()
        assert reply.turn is not None
        recorder = Recorder(ok())
        make_client(recorder).complete(follow_up(reply.turn))
        sent = recorder.body["messages"][1]
        assert sent["role"] == "assistant"
        # As text, because Python considers 1, 1.0 and True equal. Only key order may differ.
        assert json.dumps(sent["content"], sort_keys=True) == json.dumps(CONTENT, sort_keys=True)
        assert not recwarn.list

    def test_a_longer_conversation_never_changes_what_was_sent_before(self) -> None:
        first = [{"type": "thinking", "thinking": "", "signature": "s1"}, tool_use("toolu_1")]
        second = [tool_use("toolu_2"), {"type": "future_block", "x": None}, tool_use("toolu_3")]
        recorder = Recorder(
            ok(content=first, stop_reason="tool_use"),
            ok(content=second, stop_reason="tool_use"),
            ok(content=[{"type": "text", "text": "not json"}]),
            ok(),
        )
        client = make_client(recorder)
        messages: tuple[ConversationItem, ...] = (
            LLMMessage(role=MessageRole.USER, content=PROMPT_TEXT),
        )
        while len(recorder.requests) < 3:
            turn = client.complete(ask(messages=messages, tools=TOOLS)).turn
            assert turn is not None
            answers = tuple(ToolResult(call_id=c.call_id, content="ok") for c in turn.tool_calls)
            correction = LLMMessage(role=MessageRole.USER, content="Not valid JSON.")
            messages += (turn, ToolResults(results=answers) if answers else correction)
        client.complete(ask(messages=messages, tools=TOOLS, tool_choice=ToolChoice.NONE))

        bodies = [json.loads(request.content) for request in recorder.requests]
        for earlier, later in zip(bodies, bodies[1:], strict=False):
            assert later["messages"][: len(earlier["messages"])] == earlier["messages"]
            for fixed in ("system", "tools", "thinking"):
                assert later[fixed] == earlier[fixed]
        assert [body["tool_choice"]["type"] for body in bodies] == ["auto"] * 3 + ["none"]
        assert bodies[-1]["messages"][3]["content"] == second

    @pytest.mark.parametrize(
        "change",
        [
            {"text": "Other text."},
            {"tool_calls": ()},
            {"tool_calls": "first_only"},
            {"tool_calls": "reversed"},
            {"tool_calls": "other_arguments"},
            {"provider_content": "[]"},
            {"provider_content": "{}"},
            {"provider_content": "5"},
            {"provider_content": '[{"type": "tool_use"}]'},
        ],
        ids=lambda change: str(*change.items()),
    )
    def test_a_turn_that_disagrees_with_its_content_is_never_sent(
        self, change: dict[str, Any]
    ) -> None:
        turn = tool_reply().turn
        assert turn is not None
        calls = turn.tool_calls
        variants = {
            "first_only": calls[:1],
            "reversed": calls[::-1],
            "other_arguments": (calls[0].model_copy(update={"arguments": "{}"}), calls[1]),
        }
        values: dict[str, Any] = {"text": turn.text, "tool_calls": calls, **change}
        if isinstance(values["tool_calls"], str):
            values["tool_calls"] = variants[values["tool_calls"]]
        content = turn.provider_content
        if "provider_content" in change:
            payload = change["provider_content"]
            content = OpaqueProviderContent(provider="anthropic", payload=payload)
        altered = AssistantTurn(**{**values, "provider_content": content})

        question = LLMMessage(role=MessageRole.USER, content=PROMPT_TEXT)
        request = (
            follow_up(altered)
            if altered.tool_calls
            else ask(messages=(question, altered, question), tools=TOOLS)
        )
        recorder = Recorder()
        client = make_client(recorder)
        for send in (client.complete, client.count_input_tokens):
            with pytest.raises(LLMRequestError, match="does not match") as caught:
                send(request)
            assert_safe(caught.value)
            assert SECRET_OUTPUT not in "".join(traceback.format_exception(caught.value))
        assert recorder.requests == []

    def test_content_from_another_provider_is_never_sent(self) -> None:
        turn = tool_reply().turn
        assert turn is not None
        content = turn.provider_content.model_copy(update={"provider": "other"})
        recorder = Recorder()
        with pytest.raises(LLMRequestError, match="another model service"):
            make_client(recorder).complete(
                follow_up(turn.model_copy(update={"provider_content": content}))
            )
        assert recorder.requests == []

    def test_repr_shows_no_unknown_block_or_tool_data(self) -> None:
        turn = tool_reply().turn
        assert turn is not None
        for text in (repr(turn), repr(follow_up(turn).messages[1:])):
            for hidden in (SECRET_OUTPUT, "EqQB", "opaque==", "docs/", "toolu_1"):
                assert hidden not in text


class TestCountInputTokens:
    @staticmethod
    def count(value: Any = 321) -> httpx2.Response:
        return httpx2.Response(200, json={"input_tokens": value})

    def test_sends_what_complete_sends_except_max_tokens(self) -> None:
        turn = tool_reply().turn
        assert turn is not None
        for request in (
            ask(),
            ask(effort=ReasoningEffort.LOW, output_schema=BOOK_SCHEMA),
            follow_up(turn, output_schema=BOOK_SCHEMA, timeout_seconds=4),
        ):
            recorder = Recorder(self.count(), ok())
            client = make_client(recorder)
            assert client.count_input_tokens(request) == 321
            client.complete(request)
            counted, completed = recorder.requests
            assert counted.url.path == "/v1/messages/count_tokens"
            assert counted.extensions["timeout"] == completed.extensions["timeout"]
            expected = json.loads(completed.content)
            assert expected.pop("max_tokens") == 500
            assert json.loads(counted.content) == expected

    def test_zero_is_a_valid_count(self) -> None:
        assert make_client(Recorder(self.count(0))).count_input_tokens(ask()) == 0

    @pytest.mark.parametrize("value", [-1, True, 1.5, "12", None, [1]])
    def test_an_invalid_count_is_a_response_error(self, value: Any) -> None:
        with pytest.raises(LLMResponseError, match="invalid token count"):
            make_client(Recorder(self.count(value))).count_input_tokens(ask())

    def test_a_missing_count_or_other_body_is_a_response_error(self) -> None:
        for response in (
            httpx2.Response(200, json={}),
            httpx2.Response(200, json=[1]),
            httpx2.Response(200, content=b"<html>", headers={"content-type": "text/html"}),
        ):
            with pytest.raises(LLMResponseError):
                make_client(Recorder(response)).count_input_tokens(ask())

    @pytest.mark.parametrize(
        ("status", "expected"),
        [(400, LLMRequestError), (429, LLMRateLimitError), (500, LLMServiceError)],
    )
    def test_failures_map_to_the_same_errors(self, status: int, expected: type[LLMError]) -> None:
        with pytest.raises(expected) as caught:
            make_client(Recorder(failure(status))).count_input_tokens(ask())
        assert_safe(caught.value)

    def test_a_timeout_maps_to_a_timeout_error(self) -> None:
        def handler(request: httpx2.Request) -> httpx2.Response:
            raise httpx2.ReadTimeout("timed out", request=request)

        with pytest.raises(LLMTimeoutError):
            make_client(handler).count_input_tokens(ask())


class TestCredentials:
    def test_the_api_key_is_sent_as_the_only_credential(self) -> None:
        recorder = Recorder(ok())
        make_client(recorder).complete(ask())
        headers = recorder.requests[0].headers
        assert headers["authorization"] == f"Bearer {PLANTED_KEY}"
        assert "x-api-key" not in headers

    @pytest.mark.parametrize("name", UNSUPPORTED_CREDENTIAL_VARIABLES)
    def test_unsupported_variables_are_rejected_at_construction(
        self, name: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(name, "PLANTED-unsupported-value")
        recorder = Recorder()
        with pytest.raises(LLMConfigurationError, match=name) as caught:
            make_client(recorder)
        assert "PLANTED-unsupported-value" not in str(caught.value)
        assert_safe(caught.value)
        assert recorder.requests == []

    def test_no_key_and_no_profile_is_a_configuration_error(self) -> None:
        recorder = Recorder()
        with pytest.raises(LLMConfigurationError, match="No credentials"):
            make_client(recorder, api_key=None)
        assert recorder.requests == []

    def test_construction_makes_no_request(self) -> None:
        recorder = Recorder()
        make_client(recorder)
        assert recorder.requests == []

    def test_the_settings_key_is_used_rather_than_an_environment_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", ENVIRONMENT_KEY)
        recorder = Recorder(ok())
        make_client(recorder).complete(ask())
        assert recorder.requests[0].headers["authorization"] == f"Bearer {PLANTED_KEY}"
        assert ENVIRONMENT_KEY not in str(recorder.requests[0].headers)

    def test_an_environment_key_is_not_used_when_settings_have_no_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Regression: the SDK reads ANTHROPIC_API_KEY itself when it is given no credential.
        monkeypatch.setenv("ANTHROPIC_API_KEY", ENVIRONMENT_KEY)
        recorder = Recorder(ok())
        with pytest.raises(LLMConfigurationError, match="No credentials") as caught:
            make_client(recorder, api_key=None).complete(ask())
        assert recorder.requests == []
        assert ENVIRONMENT_KEY not in str(caught.value)
        assert ENVIRONMENT_KEY not in repr(caught.value)


class TestConsoleAuthentication:
    """The ``ant auth login`` path: settings have no key and a profile exists on disk."""

    def test_the_profile_token_is_sent(self, tmp_path: Path) -> None:
        write_console_profile(tmp_path)
        recorder = Recorder(ok())
        make_client(recorder, api_key=None).complete(ask())
        headers = recorder.requests[0].headers
        assert headers["authorization"] == f"Bearer {CONSOLE_TOKEN}"
        assert headers["anthropic-workspace-id"] == "wrkspc_acme_test"
        assert "oauth-2025-04-20" in headers["anthropic-beta"]
        assert "x-api-key" not in headers

    def test_an_environment_key_is_ignored_in_favour_of_the_profile(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        write_console_profile(tmp_path)
        monkeypatch.setenv("ANTHROPIC_API_KEY", ENVIRONMENT_KEY)
        recorder = Recorder(ok())
        make_client(recorder, api_key=None).complete(ask())
        headers = recorder.requests[0].headers
        assert headers["authorization"] == f"Bearer {CONSOLE_TOKEN}"
        assert ENVIRONMENT_KEY not in str(headers)

    def test_the_configured_base_url_wins_over_the_profile_base_url(self, tmp_path: Path) -> None:
        config = json.dumps(
            {"authentication": {"type": "user_oauth"}, "base_url": "https://profile.example.test"}
        )
        write_console_profile(tmp_path, config=config)
        recorder = Recorder(ok())
        make_client(recorder, api_key=None).complete(ask())
        assert recorder.requests[0].url.host == "api.anthropic.com"

    def test_anthropic_profile_selects_a_named_profile(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config_dir = write_console_profile(tmp_path, token="PLANTED-default-token")
        write_console_profile(tmp_path, name="work", token="PLANTED-work-token")
        write_console_profile(tmp_path, name="team", token="PLANTED-team-token")
        # The variable wins over the active_config pointer file.
        (config_dir / "active_config").write_text("team\n", encoding="utf-8")
        monkeypatch.setenv("ANTHROPIC_PROFILE", "work")
        recorder = Recorder(ok())
        make_client(recorder, api_key=None).complete(ask())
        assert recorder.requests[0].headers["authorization"] == "Bearer PLANTED-work-token"

    def test_the_active_config_pointer_selects_a_profile(self, tmp_path: Path) -> None:
        config_dir = write_console_profile(tmp_path, token="PLANTED-default-token")
        write_console_profile(tmp_path, name="team", token="PLANTED-team-token")
        (config_dir / "active_config").write_text("team\n", encoding="utf-8")
        recorder = Recorder(ok())
        make_client(recorder, api_key=None).complete(ask())
        assert recorder.requests[0].headers["authorization"] == "Bearer PLANTED-team-token"

    def test_anthropic_config_dir_selects_a_non_default_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        write_console_profile(tmp_path, token="PLANTED-home-token")
        custom_dir = write_console_profile(
            tmp_path, token="PLANTED-custom-dir-token", config_dir=tmp_path / "custom-config"
        )
        monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(custom_dir))
        recorder = Recorder(ok())
        make_client(recorder, api_key=None).complete(ask())
        assert recorder.requests[0].headers["authorization"] == "Bearer PLANTED-custom-dir-token"

    def test_a_broken_profile_is_a_configuration_error(self, tmp_path: Path) -> None:
        write_console_profile(tmp_path, config="not json")
        recorder = Recorder()
        with pytest.raises(LLMConfigurationError, match="Could not load") as caught:
            make_client(recorder, api_key=None)
        assert recorder.requests == []
        assert str(tmp_path) not in str(caught.value)


class TestResponse:
    def test_maps_text_model_stop_reason_and_request_id(self) -> None:
        response = make_client(Recorder(ok())).complete(ask())
        assert response.text == "Stories."
        assert response.model == "claude-haiku-5-5"
        assert response.stop_reason is StopReason.END_TURN
        assert response.request_id == "req_ok_1"

    def test_stop_sequence_is_usable(self) -> None:
        response = make_client(Recorder(ok(stop_reason="stop_sequence"))).complete(ask())
        assert response.stop_reason is StopReason.STOP_SEQUENCE

    def test_joins_text_blocks_and_skips_thinking_blocks(self) -> None:
        content = [
            {"type": "thinking", "thinking": "", "signature": "sig_1"},
            {"type": "text", "text": "As a reader, "},
            {"type": "text", "text": "I want a wishlist."},
        ]
        response = make_client(Recorder(ok(content=content))).complete(ask())
        assert response.text == "As a reader, I want a wishlist."

    def test_maps_all_four_usage_counts(self) -> None:
        usage = {
            "input_tokens": 100,
            "output_tokens": 40,
            "cache_read_input_tokens": 300,
            "cache_creation_input_tokens": 50,
        }
        response = make_client(Recorder(ok(usage=usage))).complete(ask())
        assert response.usage == TokenUsage(**usage)
        assert response.usage.total_tokens == 490

    def test_missing_cache_counts_become_zero(self) -> None:
        usage = {"input_tokens": 5, "output_tokens": 3, "cache_read_input_tokens": None}
        response = make_client(Recorder(ok(usage=usage))).complete(ask())
        assert response.usage == TokenUsage(input_tokens=5, output_tokens=3)

    def test_satisfies_the_llm_client_protocol(self) -> None:
        client: LLMClient = make_client(Recorder(ok()))
        assert client.complete(ask()).text == "Stories."


class TestStopReasons:
    USAGE = {"input_tokens": 20, "output_tokens": 500}

    @pytest.mark.parametrize("reason", ["max_tokens", "model_context_window_exceeded"])
    def test_truncation_is_an_error_that_keeps_usage_and_request_id(self, reason: str) -> None:
        recorder = Recorder(ok(stop_reason=reason, usage=self.USAGE))
        with pytest.raises(LLMOutputTruncatedError) as caught:
            make_client(recorder).complete(ask())
        assert caught.value.usage == TokenUsage(**self.USAGE)
        assert caught.value.request_id == "req_ok_1"

    def test_refusal_is_an_error_that_keeps_usage_and_request_id(self) -> None:
        content = [{"type": "text", "text": "PLANTED-refusal-text"}]
        recorder = Recorder(ok(stop_reason="refusal", content=content, usage=self.USAGE))
        with pytest.raises(LLMRefusalError) as caught:
            make_client(recorder).complete(ask())
        assert caught.value.usage == TokenUsage(**self.USAGE)
        assert caught.value.request_id == "req_ok_1"
        assert "PLANTED-refusal-text" not in str(caught.value)

    @pytest.mark.parametrize("reason", ["tool_use", "pause_turn", None, "brand_new_reason"])
    def test_other_stop_reasons_are_response_errors(self, reason: str | None) -> None:
        with pytest.raises(LLMResponseError, match="unexpected reason") as caught:
            make_client(Recorder(ok(stop_reason=reason))).complete(ask())
        assert not isinstance(caught.value, LLMRefusalError | LLMOutputTruncatedError)

    @pytest.mark.parametrize(
        "content",
        [
            [],
            [{"type": "text", "text": "  \n"}],
            [{"type": "thinking", "thinking": "", "signature": "s"}],
        ],
    )
    def test_no_usable_text_is_a_response_error(self, content: list[dict[str, Any]]) -> None:
        with pytest.raises(LLMResponseError, match="no text"):
            make_client(Recorder(ok(content=content))).complete(ask())

    def test_an_invalid_model_id_in_the_response_is_not_echoed(self) -> None:
        recorder = Recorder(ok(model="model with spaces PLANTED"))
        with pytest.raises(LLMResponseError) as caught:
            make_client(recorder).complete(ask())
        assert "PLANTED" not in str(caught.value)
        assert caught.value.__cause__ is None


class TestErrors:
    @pytest.mark.parametrize(
        ("status", "expected"),
        [
            (400, LLMRequestError),
            (401, LLMAuthenticationError),
            (402, LLMRequestError),
            (403, LLMAuthenticationError),
            (404, LLMModelNotFoundError),
            (408, LLMTimeoutError),
            (409, LLMRequestError),
            (413, LLMRequestError),
            (418, LLMRequestError),
            (422, LLMRequestError),
            (429, LLMRateLimitError),
            (500, LLMServiceError),
            (503, LLMServiceError),
            (529, LLMServiceError),
        ],
    )
    def test_status_codes_map_to_typed_errors(self, status: int, expected: type[LLMError]) -> None:
        with pytest.raises(LLMError) as caught:
            make_client(Recorder(failure(status))).complete(ask())
        error = caught.value
        assert type(error) is expected
        assert error.status_code == status
        assert error.request_id == f"req_err_{status}"
        assert isinstance(error.__cause__, anthropic.APIStatusError)
        assert_safe(error)

    def test_payment_required_has_a_billing_message(self) -> None:
        with pytest.raises(LLMRequestError, match="billing"):
            make_client(Recorder(failure(402))).complete(ask())

    def test_a_timeout_maps_to_a_timeout_error(self) -> None:
        def handler(request: httpx2.Request) -> httpx2.Response:
            raise httpx2.ReadTimeout(f"timed out {SECRET_DETAIL}", request=request)

        with pytest.raises(LLMTimeoutError) as caught:
            make_client(handler).complete(ask())
        assert isinstance(caught.value.__cause__, anthropic.APITimeoutError)
        assert_safe(caught.value)

    def test_a_connection_failure_maps_to_a_connection_error(self) -> None:
        def handler(request: httpx2.Request) -> httpx2.Response:
            raise httpx2.ConnectError(f"refused {SECRET_DETAIL}", request=request)

        with pytest.raises(LLMConnectionError) as caught:
            make_client(handler).complete(ask())
        assert not isinstance(caught.value, LLMTimeoutError)
        assert isinstance(caught.value.__cause__, anthropic.APIConnectionError)
        assert_safe(caught.value)

    def test_an_unreadable_body_is_never_returned_as_a_response(self) -> None:
        bad = httpx2.Response(200, content=b"not json", headers={"content-type": "text/plain"})
        with pytest.raises(LLMError) as caught:
            make_client(Recorder(bad)).complete(ask())
        assert_safe(caught.value)

    @pytest.mark.parametrize(
        "body",
        [
            b'{"text": "PLANTED-model-output',
            b'"PLANTED-model-output \xff"',
            b"9" * 5_000,
            b"[" * 200_000,
            b"[]",
            b"null",
        ],
        ids=["cut_off", "bad_utf8", "huge_number", "too_deep", "list", "null"],
    )
    def test_malformed_json_is_a_safe_response_error(self, body: bytes) -> None:
        # The SDK lets the decoding errors behind the first four escape as they are.
        bad = httpx2.Response(200, content=body, headers={"content-type": "application/json"})
        client = make_client(Recorder(bad, bad))
        for send in (client.complete, client.count_input_tokens):
            with pytest.raises(LLMResponseError) as caught:
                send(ask())
            assert caught.value.__cause__ is None
            assert "PLANTED" not in "".join(traceback.format_exception(caught.value))

    def test_a_response_without_usage_is_a_response_error(self) -> None:
        body = message_json()
        del body["usage"]
        with pytest.raises(LLMResponseError, match="invalid token usage"):
            make_client(Recorder(httpx2.Response(200, json=body))).complete(ask())

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("input_tokens", "5"),
            ("input_tokens", ""),
            ("input_tokens", True),
            ("input_tokens", 5.5),
            ("input_tokens", -1),
            ("input_tokens", []),
            ("input_tokens", None),
            # The SDK itself turns "5" and True into numbers here, because this field is optional.
            ("cache_read_input_tokens", ""),
            ("cache_read_input_tokens", 5.5),
            ("cache_read_input_tokens", -1),
            ("cache_read_input_tokens", []),
        ],
        ids=repr,
    )
    def test_malformed_usage_is_never_read_as_a_number(self, field: str, value: Any) -> None:
        usage = {"input_tokens": 5, "output_tokens": 3, field: value}
        with pytest.raises(LLMResponseError, match="invalid token usage") as caught:
            make_client(Recorder(ok(usage=usage))).complete(ask())
        assert caught.value.usage is None  # unknown, so the caller keeps its reservation

    def test_an_unknown_block_does_not_break_a_plain_text_answer(self) -> None:
        content = [{"type": "future_block", "text": "hidden"}, {"type": "text", "text": "Hi."}]
        assert make_client(Recorder(ok(content=content))).complete(ask()).text == "Hi."

    def test_no_sdk_exception_escapes(self) -> None:
        for status in (400, 401, 429, 500):
            with pytest.raises(LLMError):
                make_client(Recorder(failure(status))).complete(ask())


class TestRetries:
    def test_sdk_retries_up_to_the_configured_count_then_succeeds(self) -> None:
        recorder = Recorder(failure(529, retry=True), failure(529, retry=True), ok())
        response = make_client(recorder, max_retries=2).complete(ask())
        assert response.text == "Stories."
        assert len(recorder.requests) == 3

    def test_gives_up_after_the_configured_count(self) -> None:
        recorder = Recorder(*(failure(429, retry=True) for _ in range(3)))
        with pytest.raises(LLMRateLimitError):
            make_client(recorder, max_retries=2).complete(ask())
        assert len(recorder.requests) == 3

    @pytest.mark.parametrize("operation", ["complete", "count_input_tokens"])
    def test_a_request_can_forbid_retries_whatever_the_client_is_configured_to_do(
        self, operation: str
    ) -> None:
        recorder = Recorder(failure(529, retry=True), failure(529, retry=True), ok(), ok())
        client = make_client(recorder, max_retries=2)
        with pytest.raises(LLMServiceError):
            getattr(client, operation)(ask(allow_retries=False))
        assert len(recorder.requests) == 1
        # The client itself is unchanged: an ordinary request is still retried.
        client.complete(ask())
        assert len(recorder.requests) == 3

    def test_forbidding_retries_changes_nothing_else_in_the_request(self) -> None:
        recorder = Recorder(ok(), ok())
        client = make_client(recorder, max_retries=2)
        client.complete(ask())
        client.complete(ask(allow_retries=False))
        first, second = recorder.requests
        assert (first.url, first.content) == (second.url, second.content)
        assert dict(first.headers) == dict(second.headers)
        assert first.extensions["timeout"] == second.extensions["timeout"]

    def test_zero_retries_sends_one_request(self) -> None:
        recorder = Recorder(failure(503, retry=True))
        with pytest.raises(LLMServiceError):
            make_client(recorder, max_retries=0).complete(ask())
        assert len(recorder.requests) == 1

    def test_client_errors_are_not_retried(self) -> None:
        recorder = Recorder(failure(400, retry=True), ok())
        with pytest.raises(LLMRequestError):
            make_client(recorder, max_retries=2).complete(ask())
        assert len(recorder.requests) == 1


class TestLifecycle:
    def test_closing_releases_the_http_client(self) -> None:
        http_client = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(Recorder(ok())))
        settings = AnthropicSettings(api_key=SecretStr(PLANTED_KEY))
        with AnthropicClient(settings, http_client=http_client) as client:
            client.complete(ask())
        assert http_client.is_closed


class TestSafetyFixtures:
    def test_anthropic_variables_are_removed(self) -> None:
        assert not [name for name in os.environ if name.startswith("ANTHROPIC_")]

    def test_non_local_connections_are_blocked(self, network_guard: list[str]) -> None:
        with socket.socket() as sock, pytest.raises(NetworkAccessBlockedError):
            sock.connect(("192.0.2.1", 443))  # a documentation-only address
        assert network_guard
        network_guard.clear()  # the block was expected; don't fail this test at teardown

    def test_non_local_name_lookups_are_blocked(self, network_guard: list[str]) -> None:
        with pytest.raises(NetworkAccessBlockedError):
            socket.getaddrinfo("api.anthropic.com", 443)
        network_guard.clear()
