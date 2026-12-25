"""The live integration test: one real, billed run of ``ask`` (ADR-0008, ADR-0009).

Skipped unless ``AGENTIC_SDLC_RUN_INTEGRATION`` is exactly ``1`` (see ``conftest.py``). It uses
the application's own model and credentials: ``ANTHROPIC_API_KEY`` if set, otherwise the
``ant auth login`` profile.

Limits: 4 completion requests, 6 tool calls, 4,000 output tokens per request and 30,000 estimated
tokens, with no automatic retries. Token-count requests and a refresh of the Console sign-in can add
other network traffic. The estimate is enforced by the application; it is not a billing limit.

The test must not reveal the prompt, the model's answer or a credential, even when it fails.
On a failure pytest can print function arguments, local variables, exception chains and
captured output, any of which could contain them. So everything sensitive stays inside
``run_live_check``, which returns only fixed sentences, and the test fails with those alone.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from live_checks import run_live_check


@contextmanager
def other_logging_disabled() -> Iterator[None]:
    """Turn off debug logging: at that level the SDK would log the prompt, and pytest show it."""
    previous = logging.root.manager.disable
    logging.disable(logging.DEBUG)
    try:
        yield
    finally:
        logging.disable(previous)


@pytest.mark.integration
def test_ask_against_the_real_api(tmp_path: Path) -> None:
    with other_logging_disabled():
        problems = run_live_check(tmp_path)
    if problems:
        # pytrace=False prints only this message, without a traceback or variables.
        pytest.fail("Live check failed: " + "; ".join(problems), pytrace=False)
