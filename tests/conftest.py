"""Shared pytest fixtures. Each test gets a fresh in-memory database: no files, no network."""

import ipaddress
import os
import socket
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agentic_sdlc.storage.database import IN_MEMORY, connect
from agentic_sdlc.storage.repository import WorkflowRepository
from agentic_sdlc.storage.schema import DatabaseKind, initialize_schema
from agentic_sdlc.web.app import create_app
from agentic_sdlc.web.settings import WebSettings
from factories import FIXED_DATE


@pytest.fixture
def conn() -> Iterator[sqlite3.Connection]:
    """An initialized, empty in-memory demo database, closed after the test."""
    connection = connect(IN_MEMORY)
    initialize_schema(connection, DatabaseKind.DEMO)
    yield connection
    connection.close()


@pytest.fixture
def live_conn() -> Iterator[sqlite3.Connection]:
    """An initialized, empty in-memory live database, closed after the test."""
    connection = connect(IN_MEMORY)
    initialize_schema(connection, DatabaseKind.LIVE)
    yield connection
    connection.close()


@pytest.fixture
def repo(conn: sqlite3.Connection) -> WorkflowRepository:
    """A repository bound to the test database."""
    return WorkflowRepository(conn)


@pytest.fixture
def settings(tmp_path: Path) -> WebSettings:
    """Web settings using a temporary database file and a fixed demo date."""
    return WebSettings(database_path=tmp_path / "web.sqlite3", demo_reference_date=FIXED_DATE)


@pytest.fixture
def client(settings: WebSettings) -> Iterator[TestClient]:
    """A test client; entering it runs the app's startup (schema and demo seeding)."""
    with TestClient(create_app(settings)) as test_client:
        yield test_client


# --- ADR-0008 opt-in switch: integration tests are skipped unless explicitly enabled ---------

RUN_INTEGRATION_VARIABLE = "AGENTIC_SDLC_RUN_INTEGRATION"


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip every test marked ``integration`` unless the opt-in variable is exactly ``1``.

    pytest calls this hook once, after collecting the tests and before running any. Skipped
    tests run neither their body nor their fixtures. The comparison is deliberately exact:
    these tests use real credentials and billed requests, so an unclear value means "no".
    """
    if os.environ.get(RUN_INTEGRATION_VARIABLE) == "1":
        return
    skip = pytest.mark.skip(reason=f"integration test: set {RUN_INTEGRATION_VARIABLE}=1 to run it")
    for item in items:
        if item.get_closest_marker("integration"):
            item.add_marker(skip)


# --- ADR-0008 safety fixtures: normal test runs cannot use real credentials or the network ---

_LOCAL_HOSTS = {"localhost", "localhost.localdomain"}


class NetworkAccessBlockedError(RuntimeError):
    """A test tried to open a connection to a non-local address."""


def _is_local_address(address: Any) -> bool:
    # Unix socket paths (str or bytes) and loopback addresses never leave the machine.
    if isinstance(address, str | bytes):
        return True
    host = str(address[0]) if isinstance(address, tuple) and address else ""
    if host in _LOCAL_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def isolate_anthropic_environment(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Remove every ANTHROPIC_* variable, so a developer's shell cannot supply credentials.

    Tests marked ``integration`` keep the real environment; they are opt-in (ADR-0008).
    """
    if request.node.get_closest_marker("integration"):
        return
    for name in list(os.environ):
        if name.startswith("ANTHROPIC_"):
            monkeypatch.delenv(name)


@pytest.fixture(autouse=True)
def network_guard(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[list[str]]:
    """Block, and fail the test for, any connection to a non-local address.

    Blocked attempts are recorded and the test fails at teardown even if the code under test
    caught the error (an HTTP client may wrap it in its own connection error). Yields the
    record, so a test that checks the guard itself can clear it.
    """
    blocked: list[str] = []
    if request.node.get_closest_marker("integration"):
        yield blocked
        return

    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_getaddrinfo = socket.getaddrinfo

    def refuse(target: str) -> NetworkAccessBlockedError:
        blocked.append(target)
        return NetworkAccessBlockedError(f"Test tried to reach a non-local address: {target}")

    def guarded_connect(sock: socket.socket, address: Any) -> None:
        if not _is_local_address(address):
            raise refuse(repr(address))
        real_connect(sock, address)

    def guarded_connect_ex(sock: socket.socket, address: Any) -> int:
        if not _is_local_address(address):
            raise refuse(repr(address))
        return real_connect_ex(sock, address)

    def guarded_getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        # Name lookups would reach a DNS server, so only local names may be resolved.
        if host is not None and not _is_local_address((host,)):
            raise refuse(f"DNS lookup for {host!r}")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    yield blocked
    if blocked:
        pytest.fail(f"Blocked network access: {', '.join(blocked)}", pytrace=False)
