"""Shared pytest fixtures. Each test gets a fresh in-memory database: no files, no network."""

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agentic_sdlc.storage.database import IN_MEMORY, connect
from agentic_sdlc.storage.repository import WorkflowRepository
from agentic_sdlc.storage.schema import initialize_schema
from agentic_sdlc.web.app import create_app
from agentic_sdlc.web.settings import WebSettings
from factories import FIXED_DATE


@pytest.fixture
def conn() -> Iterator[sqlite3.Connection]:
    """An initialized, empty in-memory database, closed after the test."""
    connection = connect(IN_MEMORY)
    initialize_schema(connection)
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
