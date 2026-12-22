"""The live integration test: one real, billed LLM completion request (ADR-0008).

Skipped unless ``AGENTIC_SDLC_RUN_INTEGRATION`` is exactly ``1`` (see ``conftest.py``). It uses
the application's own settings and credentials: ``ANTHROPIC_API_KEY`` if set, otherwise the
``ant auth login`` profile.

The test makes at most one completion request, with SDK retries disabled. That isn't a limit
on all network traffic: with a Console sign-in, the SDK may also refresh its access token.

The test must not reveal the prompt, the model's answer or a credential, even when it fails.
On a failure pytest can print function arguments, local variables, exception chains and
captured log messages, any of which could contain them. So everything sensitive stays inside
``run_live_check``, which returns only fixed sentences, and the test fails with those alone.
"""

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager

import pytest

from agentic_sdlc.agents import AgentResult, ModelOptions, RequirementsAgent
from agentic_sdlc.cli import CONTENT_EXPOSING_VARIABLES
from agentic_sdlc.domain.models import AgentRole
from agentic_sdlc.llm.errors import LLMError
from agentic_sdlc.llm.settings import AnthropicSettings

IDEA = "Acme Bookstore needs a wishlist feature"
SECTIONS = ("Summary", "User stories", "Assumptions", "Open questions")
MAX_LIVE_TOKENS = 4_000  # a lower limit than the application's default, to bound the cost


@contextmanager
def logging_disabled() -> Iterator[None]:
    """Turn off all logging: at debug level the SDK would log the prompt, and pytest show it."""
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        yield
    finally:
        logging.disable(previous)


def find_problems(result: object, model: str, max_tokens: int) -> list[str]:
    """Check the result's structure, never its wording, which differs on every run."""
    if not isinstance(result, AgentResult):
        return ["the result is not an AgentResult"]
    headings = {
        line.lstrip("#").strip().rstrip(":").casefold()
        for line in result.text.splitlines()
        if line.startswith("#")
    }
    checks = {
        "the role is not REQUIREMENTS": result.role is AgentRole.REQUIREMENTS,
        "the prompt version is not requirements-v1": result.prompt_version == "requirements-v1",
        "the answering model is not the configured model": result.model == model,
        "the text is empty": bool(result.text.strip()),
        "the input token count is not positive": result.usage.input_tokens > 0,
        "the output token count is not between 1 and the limit": (
            0 < result.usage.output_tokens <= max_tokens
        ),
    }
    checks |= {f"the section '{name}' is missing": name.casefold() in headings for name in SECTIONS}
    return [problem for problem, passed in checks.items() if not passed]


def run_live_check() -> list[str]:
    """Run the agent once against the real API and return the problems found, safe to print."""
    exposing = [name for name in CONTENT_EXPOSING_VARIABLES if os.environ.get(name)]
    if exposing:
        return [f"{', '.join(exposing)} is set, so the SDK could record prompts; unset it"]
    # Imported here because the SDK reads ANTHROPIC_LOG when it is imported.
    from agentic_sdlc.llm.anthropic_client import AnthropicClient

    try:
        configured = AnthropicSettings.from_env()
        # No SDK retries: a failed completion is reported, not sent (and billed) again.
        settings = configured.model_copy(
            update={"max_retries": 0, "max_tokens": min(configured.max_tokens, MAX_LIVE_TOKENS)}
        )
        options = ModelOptions(
            model=settings.model, max_tokens=settings.max_tokens, effort=settings.effort
        )
        with logging_disabled(), AnthropicClient(settings) as client:
            result = RequirementsAgent(client, options).run(IDEA)
        return find_problems(result, settings.model, settings.max_tokens)
    except LLMError as error:
        # LLMError messages are fixed sentences; the SDK's own exception is not reported.
        return [
            f"{type(error).__name__}: {error.message} "
            f"(status {error.status_code}, request ID {error.request_id})"
        ]
    except Exception as error:
        return [f"unexpected {type(error).__name__} (details withheld)"]


@pytest.mark.integration
def test_requirements_agent_against_the_real_api() -> None:
    problems = run_live_check()
    if problems:
        # pytrace=False prints only this message, without a traceback or variables.
        pytest.fail("Live check failed: " + "; ".join(problems), pytrace=False)
