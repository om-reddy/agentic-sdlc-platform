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
    LLMMessage,
    LLMRequest,
    MessageRole,
    OutputSchema,
    ReasoningEffort,
    StopReason,
    TokenUsage,
)
from agentic_sdlc.llm.settings import UNSUPPORTED_CREDENTIAL_VARIABLES, AnthropicSettings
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
    messages: tuple[LLMMessage, ...] | None = None,
    output_schema: OutputSchema | None = None,
) -> LLMRequest:
    return LLMRequest(
        model=model,
        system="You write user stories.",
        messages=messages or (LLMMessage(role=MessageRole.USER, content=PROMPT_TEXT),),
        max_tokens=500,
        effort=effort,
        output_schema=output_schema,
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
