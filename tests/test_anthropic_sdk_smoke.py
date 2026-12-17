"""Offline smoke test for the Anthropic SDK dependency (Stage 2, step 1; ADR-0008).

Proves that the locked SDK imports, is a supported version and can complete one Messages API
request through a mock HTTP transport. No network, API key or cost is involved: the
transport is a local function, so no request leaves the process.
"""

import json
import os

import anthropic
import httpx2
import pytest
from anthropic.types import TextBlock

FAKE_API_KEY = "test-key-not-real"
BASE_URL = "https://api.anthropic.com"

# A minimal Messages API response, shaped like the real one.
CANNED_MESSAGE = {
    "id": "msg_test_0001",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-5-5",
    "content": [{"type": "text", "text": "Acme Bookstore wishlist stories."}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 12, "output_tokens": 7},
}


@pytest.fixture(autouse=True)
def no_anthropic_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove ANTHROPIC_* variables so the developer's shell cannot change the test."""
    for name in list(os.environ):
        if name.startswith("ANTHROPIC_"):
            monkeypatch.delenv(name)


def test_sdk_is_a_supported_2x_version() -> None:
    major, minor = (int(part) for part in anthropic.__version__.split(".")[:2])
    assert major == 2
    assert minor >= 22


def test_one_messages_request_through_a_mock_transport() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=CANNED_MESSAGE)

    client = anthropic.Anthropic(
        api_key=FAKE_API_KEY,
        base_url=BASE_URL,
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )

    message = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=64,
        messages=[{"role": "user", "content": "Acme Bookstore needs a wishlist feature"}],
    )

    # Exactly one request, to the configured URL, with the fake key and our parameters.
    assert len(requests) == 1
    sent = requests[0]
    assert sent.method == "POST"
    assert str(sent.url) == f"{BASE_URL}/v1/messages"
    # SDK 2.x sends the API key as a bearer token, not in an x-api-key header.
    assert sent.headers["authorization"] == f"Bearer {FAKE_API_KEY}"
    assert "x-api-key" not in sent.headers
    body = json.loads(sent.content)
    assert body["model"] == "claude-haiku-5-5"
    assert body["max_tokens"] == 64

    # The canned response is parsed into the SDK's typed models.
    texts = [block.text for block in message.content if isinstance(block, TextBlock)]
    assert texts == ["Acme Bookstore wishlist stories."]
    assert message.stop_reason == "end_turn"
    assert message.usage.input_tokens == 12
    assert message.usage.output_tokens == 7
