"""Tests for production deployment behaviour: server settings, HTTPS headers, fresh starts.

These cover what the Render deployment (render.yaml) relies on. They run offline.
"""

import re
import sqlite3
import tomllib
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agentic_sdlc.demo.seed import DEFAULT_RUN_COUNT
from agentic_sdlc.web import server
from agentic_sdlc.web.app import create_app
from agentic_sdlc.web.security import SECURITY_HEADERS, STRICT_TRANSPORT_SECURITY
from agentic_sdlc.web.settings import WebSettings
from factories import FIXED_DATE

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _run_server(monkeypatch: pytest.MonkeyPatch, env: dict[str, str]) -> dict[str, Any]:
    """Call server.main() with the given environment and return what it passed to uvicorn."""
    for name in ("HOST", "PORT", "WEB_CONCURRENCY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    captured: dict[str, Any] = {}

    def fake_run(app: str, **kwargs: Any) -> None:
        captured.update(app=app, **kwargs)

    monkeypatch.setattr(server.uvicorn, "run", fake_run)
    server.main()
    return captured


class TestServerEntryPoint:
    def test_local_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        config = _run_server(monkeypatch, {})
        assert config["host"] == "127.0.0.1"
        assert config["port"] == 8000

    def test_hosted_settings_come_from_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config = _run_server(monkeypatch, {"HOST": "0.0.0.0", "PORT": "10000"})
        assert config["host"] == "0.0.0.0"
        assert config["port"] == 10000

    def test_always_one_worker_and_no_server_header(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Render sets WEB_CONCURRENCY; several workers would each re-seed the same database.
        config = _run_server(monkeypatch, {"WEB_CONCURRENCY": "4"})
        assert config["workers"] == 1
        assert config["server_header"] is False
        assert config["factory"] is True
        assert config["app"] == "agentic_sdlc.web.app:create_app"


class TestHttpsHeaders:
    def test_hsts_is_sent_over_https(self, settings: WebSettings) -> None:
        with TestClient(create_app(settings), base_url="https://testserver") as client:
            response = client.get("/healthz")
        assert response.headers["Strict-Transport-Security"] == STRICT_TRANSPORT_SECURITY
        for name, value in SECURITY_HEADERS.items():
            assert response.headers[name] == value

    def test_hsts_is_not_sent_over_plain_http(self, client: TestClient) -> None:
        response = client.get("/healthz")
        assert "Strict-Transport-Security" not in response.headers
        for name, value in SECURITY_HEADERS.items():
            assert response.headers[name] == value


def _runs_table(path: Path) -> list[tuple[object, ...]]:
    """Every column of every run, in a fixed order, so two databases can be compared exactly."""
    conn = sqlite3.connect(path)
    try:
        return list(conn.execute("SELECT * FROM workflow_runs ORDER BY id"))
    finally:
        conn.close()


class TestEphemeralFilesystem:
    def test_fresh_start_creates_the_data_directory_and_seeds(self, tmp_path: Path) -> None:
        database = tmp_path / "fresh" / "data" / "demo.sqlite3"  # folders do not exist yet
        settings = WebSettings(database_path=database, demo_reference_date=FIXED_DATE)
        with TestClient(create_app(settings)) as client:
            assert client.get("/healthz").status_code == 200
            assert client.get("/").status_code == 200
        assert len(_runs_table(database)) == DEFAULT_RUN_COUNT

    def test_a_new_instance_regenerates_identical_data(self, tmp_path: Path) -> None:
        # Each deploy or restart on Render starts with an empty filesystem.
        first = WebSettings(
            database_path=tmp_path / "a" / "demo.sqlite3", demo_reference_date=FIXED_DATE
        )
        second = WebSettings(
            database_path=tmp_path / "b" / "demo.sqlite3", demo_reference_date=FIXED_DATE
        )
        for settings in (first, second):
            with TestClient(create_app(settings)):
                pass
        original = _runs_table(first.database_path)
        regenerated = _runs_table(second.database_path)
        assert len(original) == DEFAULT_RUN_COUNT
        # All columns: IDs, statuses, timestamps, token counts and estimated costs.
        assert regenerated == original


class TestRenderBlueprint:
    """Keeps render.yaml consistent with the code it refers to."""

    blueprint = (PROJECT_ROOT / "render.yaml").read_text()

    def _value(self, key: str) -> str:
        match = re.search(rf"^\s+{key}: (.+?)\s*(?:#.*)?$", self.blueprint, re.MULTILINE)
        assert match, f"{key} missing from render.yaml"
        return match.group(1).strip("\"'")

    def test_start_command_runs_the_project_entry_point(self) -> None:
        scripts = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())["project"]["scripts"]
        command = self._value("startCommand")
        assert command == ".venv/bin/agentic-sdlc-web"
        assert scripts["agentic-sdlc-web"] == "agentic_sdlc.web.server:main"

    def test_health_check_path_is_served(self, client: TestClient) -> None:
        path = self._value("healthCheckPath")
        response = client.get(path)
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    def test_uv_uses_render_system_python_without_conflicting_settings(self) -> None:
        # Render's build sets UV_NO_MANAGED_PYTHON; uv rejects it combined with
        # UV_PYTHON_PREFERENCE, which made the first Render build fail.
        assert re.search(r'- key: UV_NO_MANAGED_PYTHON\n\s+value: "1"', self.blueprint), (
            "render.yaml must set UV_NO_MANAGED_PYTHON to 1"
        )
        assert not re.search(r"^\s*- key: UV_PYTHON_PREFERENCE", self.blueprint, re.MULTILINE)

    def test_paid_plan_and_custom_domain_are_declared(self) -> None:
        # Render applies this file over its dashboard settings, so `free` would undo the upgrade.
        assert self._value("plan") == "0.5c-512mb"
        domains = re.search(r"^    domains:\n((?:      - .+\n)+)", self.blueprint, re.MULTILINE)
        assert domains and domains.group(1).split() == ["-", "agentic-sdlc.arekuti.com"]

    def test_no_disk_or_secrets(self) -> None:
        assert not re.search(r"^\s*disk:", self.blueprint, re.MULTILINE)  # no persistent disk
        assert "sync: false" not in self.blueprint  # Render's marker for secret values
        assert "generateValue" not in self.blueprint
