"""Tests for ``AgentInputError``: a fixed message that can never contain the input."""

import pytest

from agentic_sdlc.agents import AgentInputError
from agentic_sdlc.llm.errors import LLMError


def test_has_a_fixed_generic_message() -> None:
    error = AgentInputError()
    assert str(error) == error.message == "The input for this agent is not valid."


def test_cannot_be_given_a_message() -> None:
    # No argument means the user's input can never be put into the message.
    with pytest.raises(TypeError):
        AgentInputError("idea")  # type: ignore[call-arg]


def test_a_subclass_can_set_its_own_fixed_message() -> None:
    class IdeaTooLongError(AgentInputError):
        default_message = "The idea must be at most 500 characters."

    error = IdeaTooLongError()
    assert str(error) == error.message == "The idea must be at most 500 characters."


def test_is_neither_an_llm_error_nor_a_value_error() -> None:
    assert not issubclass(AgentInputError, LLMError | ValueError)
