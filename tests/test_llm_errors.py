"""Tests for the provider-neutral LLM error hierarchy."""

import pytest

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
    LLMTransientError,
)
from agentic_sdlc.llm.models import TokenUsage

PARENTS: dict[type[LLMError], type[Exception]] = {
    LLMError: Exception,
    LLMConfigurationError: LLMError,
    LLMAuthenticationError: LLMError,
    LLMRequestError: LLMError,
    LLMModelNotFoundError: LLMRequestError,
    LLMTransientError: LLMError,
    LLMRateLimitError: LLMTransientError,
    LLMTimeoutError: LLMTransientError,
    LLMConnectionError: LLMTransientError,
    LLMServiceError: LLMTransientError,
    LLMResponseError: LLMError,
    LLMRefusalError: LLMResponseError,
    LLMOutputTruncatedError: LLMResponseError,
}


class TestHierarchy:
    @pytest.mark.parametrize(("error", "parent"), PARENTS.items())
    def test_each_error_has_its_documented_parent(
        self, error: type[LLMError], parent: type[Exception]
    ) -> None:
        assert error.__bases__ == (parent,)

    @pytest.mark.parametrize("error", PARENTS)
    def test_every_error_is_caught_by_the_base_class(self, error: type[LLMError]) -> None:
        with pytest.raises(LLMError):
            raise error("failed")

    def test_transient_errors_share_one_parent(self) -> None:
        transient = [LLMRateLimitError, LLMTimeoutError, LLMConnectionError, LLMServiceError]
        assert all(issubclass(error, LLMTransientError) for error in transient)
        assert not issubclass(LLMAuthenticationError, LLMTransientError)


class TestErrorDetails:
    def test_details_default_to_none(self) -> None:
        error = LLMServiceError("The model service is unavailable.")
        assert str(error) == "The model service is unavailable."
        assert error.message == "The model service is unavailable."
        assert (error.request_id, error.status_code, error.usage) == (None, None, None)

    def test_keeps_status_code_and_request_id(self) -> None:
        error = LLMRateLimitError("Rate limited.", request_id="req_1", status_code=429)
        assert (error.request_id, error.status_code) == ("req_1", 429)

    @pytest.mark.parametrize("error_type", [LLMRefusalError, LLMOutputTruncatedError])
    def test_response_errors_keep_billed_usage_and_request_id(
        self, error_type: type[LLMResponseError]
    ) -> None:
        billed = TokenUsage(input_tokens=40, output_tokens=8_000)
        error = error_type("Unusable answer.", request_id="req_2", usage=billed)
        assert error.usage == billed
        assert error.request_id == "req_2"

    def test_details_are_keyword_only(self) -> None:
        with pytest.raises(TypeError):
            LLMError("failed", "req_3")  # type: ignore[call-arg]

    def test_original_exception_is_kept_as_the_cause(self) -> None:
        original = ConnectionResetError("socket closed")
        with pytest.raises(LLMConnectionError) as caught:
            try:
                raise original
            except ConnectionResetError as exc:
                raise LLMConnectionError("Could not reach the model service.") from exc
        assert caught.value.__cause__ is original
