"""Tests for the provider-neutral LLM request and response models."""

import json
from typing import Any

import pytest
from pydantic import BaseModel, RootModel, ValidationError

from agentic_sdlc.llm.models import (
    MAX_MESSAGE_CHARS,
    MAX_MESSAGES,
    MAX_OUTPUT_SCHEMA_CHARS,
    MAX_OUTPUT_TOKENS,
    MAX_PROVIDER_CONTENT_CHARS,
    MAX_SYSTEM_CHARS,
    MAX_TOOL_ARGUMENTS_CHARS,
    MAX_TOOL_CALL_ID_CHARS,
    MAX_TOOL_DESCRIPTION_CHARS,
    MAX_TOOL_NAME_CHARS,
    MAX_TOOL_RESULT_BYTES,
    MAX_TOOLS,
    AssistantTurn,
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

USER = MessageRole.USER
ASSISTANT = MessageRole.ASSISTANT


def message(role: MessageRole, content: str = "Acme Bookstore needs a wishlist") -> LLMMessage:
    return LLMMessage(role=role, content=content)


def request(**overrides: Any) -> LLMRequest:
    values: dict[str, Any] = {
        "model": "claude-haiku-5-5",
        "system": "You write user stories.",
        "messages": (message(USER),),
        "max_tokens": 8_000,
    }
    values.update(overrides)
    return LLMRequest(**values)


def usage(**overrides: Any) -> TokenUsage:
    values: dict[str, Any] = {"input_tokens": 12, "output_tokens": 30}
    values.update(overrides)
    return TokenUsage(**values)


def response(**overrides: Any) -> LLMResponse:
    values: dict[str, Any] = {
        "text": "As a reader, I want a wishlist...",
        "model": "claude-haiku-5-5",
        "stop_reason": StopReason.END_TURN,
        "usage": usage(),
    }
    values.update(overrides)
    return LLMResponse(**values)


class TestLLMRequest:
    def test_minimal_request_is_valid_and_has_no_effort_by_default(self) -> None:
        req = request()
        assert req.max_tokens == 8_000
        assert req.effort is None
        assert req.messages == (message(USER),)

    def test_is_immutable(self) -> None:
        with pytest.raises(ValidationError, match="frozen"):
            request().max_tokens = 1  # type: ignore[misc]

    def test_rejects_unknown_fields(self) -> None:
        with pytest.raises(ValidationError, match="Extra inputs"):
            request(temperature=0.5)

    @pytest.mark.parametrize("max_tokens", [1, MAX_OUTPUT_TOKENS])
    def test_accepts_max_tokens_at_the_limits(self, max_tokens: int) -> None:
        assert request(max_tokens=max_tokens).max_tokens == max_tokens

    @pytest.mark.parametrize("max_tokens", [0, -1, MAX_OUTPUT_TOKENS + 1])
    def test_rejects_max_tokens_outside_the_limits(self, max_tokens: int) -> None:
        with pytest.raises(ValidationError, match="max_tokens"):
            request(max_tokens=max_tokens)

    @pytest.mark.parametrize("model", ["", "claude haiku", " claude-haiku-5-5", "x" * 101])
    def test_rejects_invalid_model_ids(self, model: str) -> None:
        with pytest.raises(ValidationError, match="model"):
            request(model=model)

    @pytest.mark.parametrize("system", ["", "   ", "\n\t"])
    def test_rejects_blank_system_prompts(self, system: str) -> None:
        with pytest.raises(ValidationError, match="system"):
            request(system=system)

    def test_rejects_a_system_prompt_over_the_limit(self) -> None:
        request(system="s" * MAX_SYSTEM_CHARS)
        with pytest.raises(ValidationError, match="system"):
            request(system="s" * (MAX_SYSTEM_CHARS + 1))

    def test_keeps_message_whitespace_as_written(self) -> None:
        assert message(USER, "  idea  ").content == "  idea  "

    @pytest.mark.parametrize("content", ["", "  ", "\n"])
    def test_rejects_blank_messages(self, content: str) -> None:
        with pytest.raises(ValidationError, match="content"):
            message(USER, content)

    def test_rejects_a_message_over_the_limit(self) -> None:
        message(USER, "m" * MAX_MESSAGE_CHARS)
        with pytest.raises(ValidationError, match="content"):
            message(USER, "m" * (MAX_MESSAGE_CHARS + 1))

    def test_rejects_an_empty_conversation(self) -> None:
        with pytest.raises(ValidationError, match="messages"):
            request(messages=())

    def test_accepts_an_alternating_conversation_ending_with_the_user(self) -> None:
        turns = (message(USER), message(ASSISTANT), message(USER))
        assert len(request(messages=turns).messages) == 3

    def test_rejects_too_many_messages(self) -> None:
        roles = [USER if i % 2 == 0 else ASSISTANT for i in range(MAX_MESSAGES + 1)]
        with pytest.raises(ValidationError, match="messages"):
            request(messages=tuple(message(role) for role in roles))

    @pytest.mark.parametrize(
        ("roles", "error"),
        [
            ((ASSISTANT,), "first message must come from the user"),
            ((USER, USER), "must alternate"),
            ((USER, ASSISTANT), "last message must come from the user"),
        ],
    )
    def test_enforces_role_order(self, roles: tuple[MessageRole, ...], error: str) -> None:
        with pytest.raises(ValidationError, match=error):
            request(messages=tuple(message(role) for role in roles))

    def test_accepts_roles_and_effort_as_plain_strings(self) -> None:
        req = LLMRequest.model_validate(
            {
                "model": "claude-haiku-5-5",
                "system": "s",
                "messages": [{"role": "user", "content": "idea"}],
                "max_tokens": 100,
                "effort": "medium",
            }
        )
        assert req.messages == (message(USER, "idea"),)
        assert req.effort is ReasoningEffort.MEDIUM

    def test_rejects_unknown_effort_levels(self) -> None:
        with pytest.raises(ValidationError, match="effort"):
            request(effort="extreme")


class Book(BaseModel):
    title: str
    pages: int


BOOK_SCHEMA = OutputSchema.from_model(Book)
MARKER = "SECRET-MARKER"


class TestOutputSchema:
    def test_is_generated_from_a_pydantic_model(self) -> None:
        assert BOOK_SCHEMA.to_dict() == Book.model_json_schema()
        assert OutputSchema.from_model(Book) == BOOK_SCHEMA

    def test_text_is_normalized_and_keeps_key_order(self) -> None:
        schema = OutputSchema(json_schema=' { "type" : "object",\n "b": 1, "a": "\\u00e9" } ')
        assert schema.json_schema == '{"type":"object","b":1,"a":"é"}'
        assert OutputSchema(json_schema=schema.json_schema) == schema

    def test_equality_compares_the_text_not_the_meaning(self) -> None:
        first = OutputSchema(json_schema='{"type": "object", "title": "Book"}')
        assert first == OutputSchema(json_schema='{"type":"object","title":"Book"}')
        assert first != OutputSchema(json_schema='{"title": "Book", "type": "object"}')

    def test_cannot_be_changed(self) -> None:
        with pytest.raises(ValidationError, match="frozen"):
            BOOK_SCHEMA.json_schema = "{}"  # type: ignore[misc]

    def test_changing_a_returned_dictionary_does_not_change_the_schema(self) -> None:
        before = BOOK_SCHEMA.json_schema
        BOOK_SCHEMA.to_dict()["properties"]["title"]["type"] = "integer"
        assert BOOK_SCHEMA.json_schema == before
        assert BOOK_SCHEMA.to_dict() == Book.model_json_schema()

    @pytest.mark.parametrize(
        "text",
        [
            "",
            "not json",
            '{"type": "object"',
            '{"type": "object", "type": "object"}',
            '{"type": "object", "properties": {"a": {"type": "string", "type": "null"}}}',
            '{"type": "object", "default": NaN}',
            '{"type": "object", "default": -Infinity}',
            '{"type": "object", "default": 1e999}',
            '{"type": "object", "title": "\\ud800"}',
            '{"type": "object", "default": ' + "[" * 20_000 + "]" * 20_000 + "}",
        ],
        ids=[
            "empty",
            "prose",
            "cut_off",
            "duplicate_key",
            "nested_duplicate_key",
            "nan",
            "infinity",
            "overflow",
            "lone_surrogate",
            "too_deep",
        ],
    )
    def test_rejects_text_that_is_not_usable_json(self, text: str) -> None:
        with pytest.raises(ValidationError, match="must be valid JSON"):
            OutputSchema(json_schema=text)

    @pytest.mark.parametrize(
        "text",
        ["null", "[]", '"object"', "{}", '{"type": "array"}', '{"type": ["object", "null"]}'],
    )
    def test_rejects_a_root_that_is_not_declared_as_an_object(self, text: str) -> None:
        with pytest.raises(ValidationError, match="must declare an object"):
            OutputSchema(json_schema=text)

    def test_rejects_a_pydantic_model_whose_root_is_not_an_object(self) -> None:
        class Books(RootModel[list[Book]]):
            pass

        with pytest.raises(ValidationError, match="must declare an object"):
            OutputSchema.from_model(Books)

    def test_accepts_text_at_the_size_limit(self) -> None:
        empty = '{"type":"object","title":""}'
        text = empty.replace('""', '"' + "x" * (MAX_OUTPUT_SCHEMA_CHARS - len(empty)) + '"')
        assert len(OutputSchema(json_schema=text).json_schema) == MAX_OUTPUT_SCHEMA_CHARS

    def test_rejects_oversized_text_before_parsing_it(self) -> None:
        # Not JSON either, so the length error shows that parsing never started.
        with pytest.raises(ValidationError) as caught:
            OutputSchema(json_schema="x" * (MAX_OUTPUT_SCHEMA_CHARS + 1))
        assert [error["type"] for error in caught.value.errors()] == ["string_too_long"]

    def test_rejects_text_that_grows_past_the_limit_when_normalized(self) -> None:
        text = '{"type":"object","enum":[' + ",".join(["1e15"] * 5_000) + "]}"
        assert len(text) < MAX_OUTPUT_SCHEMA_CHARS
        with pytest.raises(ValidationError, match="after normalization"):
            OutputSchema(json_schema=text)

    @pytest.mark.parametrize("text", [MARKER, f'{{"type": "array", "title": "{MARKER}"}}'])
    def test_schema_text_is_hidden_from_error_text(self, text: str) -> None:
        with pytest.raises(ValidationError) as direct:
            OutputSchema(json_schema=text)
        with pytest.raises(ValidationError) as nested:
            request(output_schema={"json_schema": text})
        for error in (direct.value, nested.value):
            assert MARKER not in str(error)
            assert MARKER not in repr(error)

    def test_schema_text_is_hidden_from_repr(self) -> None:
        schema = OutputSchema(json_schema=f'{{"type": "object", "title": "{MARKER}"}}')
        assert MARKER not in repr(schema)
        assert MARKER not in repr(request(output_schema=schema))


class TestRequestOutputSchema:
    def test_is_none_by_default(self) -> None:
        assert request().output_schema is None

    def test_plain_text_requests_gain_only_default_fields_when_serialized(self) -> None:
        data = request().model_dump(mode="json")
        stage_3: dict[str, Any] = {"output_schema": None, "tools": [], "tool_choice": "auto"}
        for name, default in {**stage_3, "timeout_seconds": None, "allow_retries": True}.items():
            assert data.pop(name) == default
        assert set(data) == {"model", "system", "messages", "max_tokens", "effort"}
        # A request serialized before the fields existed is still valid and equal.
        assert LLMRequest.model_validate_json(json.dumps(data)) == request()

    def test_a_request_with_a_schema_survives_a_json_round_trip(self) -> None:
        original = request(output_schema=BOOK_SCHEMA)
        restored = LLMRequest.model_validate_json(original.model_dump_json())
        assert restored == original
        assert hash(restored) == hash(original)
        assert original != request()

    def test_a_plain_dictionary_schema_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            request(output_schema=Book.model_json_schema())


class TestReasoningEffort:
    def test_levels_are_ordered_from_least_to_most(self) -> None:
        assert [level.value for level in ReasoningEffort] == [
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        ]


class TestTokenUsage:
    def test_total_counts_input_output_and_cache_tokens(self) -> None:
        counted = usage(cache_read_input_tokens=5, cache_creation_input_tokens=3)
        assert counted.total_tokens == 12 + 30 + 5 + 3

    def test_cache_counts_default_to_zero(self) -> None:
        assert usage().total_tokens == 42

    @pytest.mark.parametrize(
        "field",
        ["input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"],
    )
    def test_rejects_negative_counts(self, field: str) -> None:
        with pytest.raises(ValidationError, match=field):
            usage(**{field: -1})

    @pytest.mark.parametrize("value", ["5", 5.0, True, None])
    def test_only_a_real_integer_is_a_count(self, value: object) -> None:
        with pytest.raises(ValidationError, match="input_tokens"):
            usage(input_tokens=value)


class TestLLMResponse:
    @pytest.mark.parametrize("stop_reason", [StopReason.END_TURN, StopReason.STOP_SEQUENCE])
    def test_accepts_usable_stop_reasons(self, stop_reason: StopReason) -> None:
        assert response(stop_reason=stop_reason).stop_reason is stop_reason

    @pytest.mark.parametrize("stop_reason", [StopReason.MAX_TOKENS, StopReason.REFUSAL])
    def test_rejects_stop_reasons_that_must_be_errors(self, stop_reason: StopReason) -> None:
        with pytest.raises(ValidationError, match="must be raised as an error"):
            response(stop_reason=stop_reason)

    @pytest.mark.parametrize("text", ["", " ", "   ", "\n", "\t\n  "])
    def test_rejects_empty_or_whitespace_only_text(self, text: str) -> None:
        with pytest.raises(ValidationError, match="text"):
            response(text=text)

    @pytest.mark.parametrize("text", ["  As a reader...", "As a reader...\n", "\n  Story 1\n\n"])
    def test_keeps_valid_text_exactly_as_written(self, text: str) -> None:
        assert response(text=text).text == text

    def test_request_id_is_optional(self) -> None:
        assert response().request_id is None
        assert response(request_id="req_test_1").request_id == "req_test_1"

    def test_is_immutable(self) -> None:
        with pytest.raises(ValidationError, match="frozen"):
            response().text = "changed"  # type: ignore[misc]


# --- Tool use (ADR-0009) ------------------------------------------------------------------

LONE_SURROGATE = "\ud800"


def tool(**overrides: Any) -> ToolDefinition:
    values: dict[str, Any] = {
        "name": "read_file",
        "description": "Read one file of the project.",
        "input_schema": '{"type": "object", "properties": {"path": {"type": "string"}}}',
    }
    return ToolDefinition(**{**values, **overrides})


def call(call_id: str = "call_1", **overrides: Any) -> ToolCall:
    values: dict[str, Any] = {"name": "read_file", "arguments": '{"path": "README.md"}'}
    return ToolCall(call_id=call_id, **{**values, **overrides})


def provider_content(payload: str = "[]") -> OpaqueProviderContent:
    return OpaqueProviderContent(provider="fake", payload=payload)


def turn(*calls: ToolCall, text: str = "") -> AssistantTurn:
    return AssistantTurn(text=text, tool_calls=calls, provider_content=provider_content())


def results(*call_ids: str) -> ToolResults:
    return ToolResults(results=tuple(ToolResult(call_id=i, content="ok") for i in call_ids))


class TestToolDefinition:
    def test_the_schema_is_normalized_like_an_output_schema(self) -> None:
        assert tool(input_schema='{ "type" : "object" }').input_schema == '{"type":"object"}'

    @pytest.mark.parametrize("name", ["a", "list_files", "list-files-2", "x" * 128])
    def test_accepts_documented_names(self, name: str) -> None:
        assert tool(name=name).name == name

    @pytest.mark.parametrize("name", ["", "read file", "read.file", "lésen", "a\n", "x" * 129])
    def test_rejects_other_names(self, name: str) -> None:
        with pytest.raises(ValidationError, match="name"):
            tool(name=name)

    @pytest.mark.parametrize("description", ["", " \n", "d" * (MAX_TOOL_DESCRIPTION_CHARS + 1)])
    def test_rejects_blank_or_oversized_descriptions(self, description: str) -> None:
        with pytest.raises(ValidationError, match="description"):
            tool(description=description)

    @pytest.mark.parametrize("schema", ["not json", "[]", '{"type": "string"}'])
    def test_rejects_schemas_that_do_not_describe_an_object(self, schema: str) -> None:
        with pytest.raises(ValidationError, match="input_schema"):
            tool(input_schema=schema)


class TestToolCall:
    def test_arguments_are_normalized_json_text(self) -> None:
        assert call(arguments='{ "b": 1.0, "a": "é" }').arguments == '{"b":1.0,"a":"é"}'

    @pytest.mark.parametrize(
        "arguments",
        [
            "",
            "{",
            '{"path": "a"} extra',
            "[]",
            "null",
            '"text"',
            '{"path": "a", "path": "b"}',
            '{"outer": {"path": "a", "path": "b"}}',
            '{"n": NaN}',
            '{"n": -Infinity}',
            '{"n": 1e400}',
            '{"path": "\\ud800"}',
            '{"n": ' + "9" * 5_000 + "}",
            '{"n": ' + "[" * 100_000 + "]" * 100_000 + "}",
        ],
    )
    def test_rejects_arguments_that_are_not_a_strict_json_object(self, arguments: str) -> None:
        with pytest.raises(ValidationError) as caught:
            call(arguments=arguments)
        assert [error["loc"] for error in caught.value.errors()] == [("arguments",)]

    def test_sizes_are_limited(self) -> None:
        empty = len('{"p":""}')
        call(arguments='{"p":"' + "x" * (MAX_TOOL_ARGUMENTS_CHARS - empty) + '"}')
        with pytest.raises(ValidationError, match="arguments"):
            call(arguments='{"p":"' + "x" * (MAX_TOOL_ARGUMENTS_CHARS - empty + 1) + '"}')
        call("i" * MAX_TOOL_CALL_ID_CHARS, name="n" * MAX_TOOL_NAME_CHARS)
        with pytest.raises(ValidationError, match="call_id"):
            call("i" * (MAX_TOOL_CALL_ID_CHARS + 1))
        with pytest.raises(ValidationError, match="name"):
            call(name="n" * (MAX_TOOL_NAME_CHARS + 1))

    @pytest.mark.parametrize("call_id", ["toolu_01Ab", "call-1", "a.b:c/d", "функция", "a b"])
    def test_any_reasonable_call_id_format_is_accepted(self, call_id: str) -> None:
        # Providers choose the format. A stricter rule could reject a valid response.
        assert call(call_id).call_id == call_id

    @pytest.mark.parametrize("value", ["", LONE_SURROGATE])
    def test_rejects_empty_or_unsendable_ids_and_names(self, value: str) -> None:
        with pytest.raises(ValidationError, match="call_id"):
            call(value)
        with pytest.raises(ValidationError, match="name"):
            call(name=value)

    def test_a_name_that_matches_no_tool_is_kept_for_the_caller_to_reject(self) -> None:
        assert call(name="delete everything!").name == "delete everything!"


class TestToolResult:
    def test_content_may_be_empty(self) -> None:
        assert ToolResult(call_id="call_1", content="").is_error is False

    def test_size_is_limited_in_bytes_not_characters(self) -> None:
        ToolResult(call_id="call_1", content="é" * (MAX_TOOL_RESULT_BYTES // 2))
        with pytest.raises(ValidationError, match="content"):
            ToolResult(call_id="call_1", content="é" * (MAX_TOOL_RESULT_BYTES // 2) + "x")

    def test_rejects_invalid_unicode(self) -> None:
        with pytest.raises(ValidationError, match="unicode"):
            ToolResult(call_id="call_1", content=LONE_SURROGATE)

    def test_a_group_needs_results_with_unique_call_ids(self) -> None:
        with pytest.raises(ValidationError, match="results"):
            results()
        with pytest.raises(ValidationError, match="more than one result"):
            results("call_1", "call_1")


class TestProviderContent:
    @pytest.mark.parametrize(
        "payload", ["", "{", '[{"a": 1, "a": 2}]', "[NaN]", "[1e400]", '["\\udfff"]']
    )
    def test_rejects_text_that_is_not_strict_json(self, payload: str) -> None:
        with pytest.raises(ValidationError, match="payload"):
            provider_content(payload)

    def test_size_is_limited(self) -> None:
        provider_content('"' + "x" * (MAX_PROVIDER_CONTENT_CHARS - 2) + '"')
        with pytest.raises(ValidationError, match="payload"):
            provider_content('"' + "x" * (MAX_PROVIDER_CONTENT_CHARS - 1) + '"')


class TestAssistantTurn:
    def test_text_may_be_blank_only_with_tool_calls(self) -> None:
        assert turn(call()).text == ""
        assert turn(text="Done.").tool_calls == ()
        with pytest.raises(ValidationError, match="must have text"):
            turn(text=" \n")

    def test_call_ids_must_be_unique(self) -> None:
        assert len(turn(call("a"), call("b")).tool_calls) == 2
        with pytest.raises(ValidationError, match="unique"):
            turn(call("a"), call("a"))

    def test_provider_content_is_required(self) -> None:
        with pytest.raises(ValidationError, match="provider_content"):
            AssistantTurn(text="Done.")  # type: ignore[call-arg]

    def test_is_immutable_at_every_level(self) -> None:
        reply = turn(call())
        with pytest.raises(ValidationError, match="frozen"):
            reply.tool_calls[0].arguments = "{}"  # type: ignore[misc]
        with pytest.raises(ValidationError, match="frozen"):
            reply.provider_content.payload = "[]"  # type: ignore[misc]
        assert hash(reply) == hash(turn(call()))


class TestToolConversation:
    def test_accepts_calls_followed_by_their_results(self) -> None:
        items = (message(USER), turn(call("a"), call("b")), results("a", "b"))
        assert request(messages=items, tools=(tool(),)).messages == items

    def test_results_may_be_in_any_order(self) -> None:
        items = (message(USER), turn(call("a"), call("b")), results("b", "a"))
        assert request(messages=items, tools=(tool(),)).messages == items

    def test_accepts_a_correction_after_an_answer(self) -> None:
        items = (message(USER), turn(call()), results("call_1"), turn(text="{}"), message(USER))
        assert len(request(messages=items, tools=(tool(),), tool_choice="none").messages) == 5

    @pytest.mark.parametrize(
        "items",
        [
            (message(USER), turn(call("a"), call("b")), results("a")),
            (message(USER), turn(call("a")), results("a", "b")),
            (message(USER), turn(call("a")), results("b")),
            (message(USER), turn(call("a")), message(USER)),
            (message(USER), turn(text="Done."), results("a")),
            (message(USER), message(ASSISTANT), results("a")),
            (results("a"),),
            # The results answer an earlier turn, not the one just before them.
            (message(USER), turn(call("a")), results("a"), turn(call("b")), results("a")),
        ],
        ids=[
            "missing",
            "extra",
            "wrong_id",
            "text_instead",
            "no_calls",
            "after_plain_message",
            "first",
            "earlier_turn",
        ],
    )
    def test_results_must_match_the_calls_just_before_them(self, items: tuple[Any, ...]) -> None:
        with pytest.raises(ValidationError, match="must directly follow the calls"):
            request(messages=items, tools=(tool(),))

    @pytest.mark.parametrize(
        ("items", "error"),
        [
            ((turn(text="Hi."),), "first message"),
            ((message(USER), turn(call())), "last message"),
            ((message(USER), turn(call()), results("call_1"), message(USER)), "alternate"),
            ((message(USER), turn(call()), message(ASSISTANT), results("call_1")), "alternate"),
        ],
        ids=["starts_with_turn", "ends_with_calls", "text_after_results", "between"],
    )
    def test_role_order_covers_turns_and_results(self, items: tuple[Any, ...], error: str) -> None:
        with pytest.raises(ValidationError, match=error):
            request(messages=items, tools=(tool(),))

    def test_tools_must_be_declared_when_they_are_used_or_disabled(self) -> None:
        items = (message(USER), turn(call()), results("call_1"))
        with pytest.raises(ValidationError, match="declare its tools"):
            request(messages=items)
        with pytest.raises(ValidationError, match="needs tools"):
            request(tool_choice=ToolChoice.NONE)

    def test_tool_names_are_unique_and_their_number_is_limited(self) -> None:
        with pytest.raises(ValidationError, match="tool names must be unique"):
            request(tools=(tool(), tool()))
        many = tuple(tool(name=f"tool_{i}") for i in range(MAX_TOOLS + 1))
        assert len(request(tools=many[:-1]).tools) == MAX_TOOLS
        with pytest.raises(ValidationError, match="tools"):
            request(tools=many)

    @pytest.mark.parametrize("seconds", [0, -1, float("inf"), float("nan")])
    def test_rejects_unusable_timeouts(self, seconds: float) -> None:
        assert request(timeout_seconds=0.5).timeout_seconds == 0.5
        with pytest.raises(ValidationError, match="timeout_seconds"):
            request(timeout_seconds=seconds)

    def test_survives_a_json_round_trip(self) -> None:
        items = (message(USER), turn(call()), results("call_1"))
        original = request(messages=items, tools=(tool(),))
        assert LLMRequest.model_validate_json(original.model_dump_json()) == original


class TestToolResponse:
    def test_a_tool_request_may_have_blank_text(self) -> None:
        reply = response(text="", stop_reason=StopReason.TOOL_USE, turn=turn(call()))
        assert reply.text == ""

    def test_an_answer_may_carry_its_turn(self) -> None:
        assert response(text="Done.", turn=turn(text="Done.")).turn == turn(text="Done.")

    @pytest.mark.parametrize("stop_reason", [StopReason.END_TURN, StopReason.STOP_SEQUENCE])
    def test_calls_and_the_stop_reason_must_agree(self, stop_reason: StopReason) -> None:
        for values in (
            {"text": "Hi.", "stop_reason": StopReason.TOOL_USE},
            {"text": "Hi.", "stop_reason": StopReason.TOOL_USE, "turn": turn(text="Hi.")},
            {"text": "Hi.", "stop_reason": stop_reason, "turn": turn(call(), text="Hi.")},
        ):
            with pytest.raises(ValidationError, match="exactly when"):
                response(**values)

    def test_text_must_be_the_text_of_the_turn(self) -> None:
        with pytest.raises(ValidationError, match="same as the turn"):
            response(text="One.", turn=turn(text="Two."))
        with pytest.raises(ValidationError, match="same as the turn"):
            response(text="One.", stop_reason=StopReason.TOOL_USE, turn=turn(call()))


class TestToolDataIsNotShown:
    SECRET = "PLANTED-tool-data"

    def conversation(self) -> LLMRequest:
        secret = json.dumps({"x": self.SECRET})
        reply = AssistantTurn(
            text=self.SECRET,
            tool_calls=(call(self.SECRET, arguments=secret),),
            provider_content=provider_content(secret),
        )
        result = ToolResult(call_id=self.SECRET, content=self.SECRET)
        return request(
            messages=(message(USER), reply, ToolResults(results=(result,))), tools=(tool(),)
        )

    def test_repr_hides_tool_data_and_provider_content(self) -> None:
        conversation = self.conversation()
        assert self.SECRET not in repr(conversation)
        assert self.SECRET not in str(conversation)

    def test_error_text_hides_rejected_input(self) -> None:
        bad = {"call_id": 5, "name": self.SECRET, "arguments": self.SECRET}
        for build in (
            lambda: ToolCall.model_validate(bad),
            lambda: request(messages=(message(USER), {"text": self.SECRET, "tool_calls": [bad]})),
            lambda: provider_content(self.SECRET),
            lambda: ToolResult(call_id="a", content=self.SECRET, is_error="?"),
        ):
            with pytest.raises(ValidationError) as caught:
                build()
            assert self.SECRET not in str(caught.value)
            assert self.SECRET not in repr(caught.value)

    def test_serialization_is_not_hidden(self) -> None:
        # Documents the limit: hiding input in error text doesn't make these safe to log.
        assert self.SECRET in self.conversation().model_dump_json()
        with pytest.raises(ValidationError) as caught:
            provider_content(self.SECRET)
        assert self.SECRET in str(caught.value.errors())
