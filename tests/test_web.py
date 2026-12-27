"""Tests for the FastAPI web application: pages, security, read-only routing, demo data."""

import re
import sqlite3
from datetime import date
from pathlib import Path

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from agentic_sdlc.demo.seed import DEFAULT_RUN_COUNT, reference_end
from agentic_sdlc.domain.models import ExecutionMode, RunStatus, StageStatus
from agentic_sdlc.storage.database import connect
from agentic_sdlc.storage.repository import WorkflowRepository
from agentic_sdlc.storage.schema import DatabaseKind, UnsupportedDatabaseError, open_database
from agentic_sdlc.web.app import create_app
from agentic_sdlc.web.security import SECURITY_HEADERS
from agentic_sdlc.web.settings import WebSettings
from agentic_sdlc.web.templating import environment
from factories import FIXED_DATE

BANNER = "Demo data: synthetic runs for a fictional company."
WRITE_METHODS = ("POST", "PUT", "PATCH", "DELETE")


def count_runs(path: Path, mode: ExecutionMode | None = None) -> int:
    conn = connect(path)
    try:
        return WorkflowRepository(conn).count_runs(execution_mode=mode)
    finally:
        conn.close()


class TestHealthAndPages:
    def test_healthz(self, client: TestClient) -> None:
        response = client.get("/healthz")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    def test_overview_page_renders(self, client: TestClient) -> None:
        response = client.get("/")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/html")
        assert "Engineering Command Center" in response.text
        assert f">{DEFAULT_RUN_COUNT}<" in response.text  # simulated run count from the DB

    def test_global_banner_and_simulated_label(self, client: TestClient) -> None:
        for path in ("/", "/does-not-exist"):
            html = client.get(path).text
            assert BANNER in html
            assert "Simulated" in html

    def test_navigation_lists_all_sections(self, client: TestClient) -> None:
        html = client.get("/").text
        for label in ("Overview", "Runs", "Agents", "Workflow", "Artifacts", "About"):
            assert label in html
        assert 'aria-current="page"' in html

    def test_static_assets_are_served_locally(self, client: TestClient) -> None:
        css = client.get("/static/css/app.css")
        assert css.status_code == 200
        assert css.headers["content-type"].startswith("text/css")
        assert client.get("/static/vendor/htmx/htmx.min.js").status_code == 200
        assert client.get("/static/vendor/htmx/LICENSE").status_code == 200

    def test_unknown_page_returns_friendly_404(self, client: TestClient) -> None:
        response = client.get("/no-such-page")
        assert response.status_code == 404
        assert "does not exist" in response.text


class TestSecurity:
    @pytest.mark.parametrize("path", ["/", "/healthz", "/static/css/app.css", "/missing"])
    def test_security_headers_on_every_response(self, client: TestClient, path: str) -> None:
        response = client.get(path)
        for name, value in SECURITY_HEADERS.items():
            assert response.headers[name] == value

    def test_csp_allows_only_local_scripts_and_styles(self) -> None:
        csp = SECURITY_HEADERS["Content-Security-Policy"]
        assert "default-src 'none'" in csp
        assert "script-src 'self'" in csp
        assert "style-src 'self'" in csp
        assert "frame-ancestors 'none'" in csp
        assert "unsafe-inline" not in csp
        assert "unsafe-eval" not in csp
        assert SECURITY_HEADERS["X-Frame-Options"] == "DENY"

    def test_pages_have_no_inline_scripts_styles_or_external_resources(
        self, client: TestClient
    ) -> None:
        html = client.get("/").text
        scripts = re.findall(r"<script\b[^>]*>", html)
        assert scripts and all("src=" in tag for tag in scripts)
        assert "style=" not in html
        assert not re.search(r'(?:src|href)="(?:https?:)?//', html)

    def test_templates_escape_dynamic_values(self) -> None:
        rendered = environment.from_string("{{ value }}").render(value="<script>alert(1)</script>")
        assert rendered == "&lt;script&gt;alert(1)&lt;/script&gt;"

    def test_api_documentation_pages_are_disabled(self, client: TestClient) -> None:
        for path in ("/docs", "/redoc", "/openapi.json"):
            assert client.get(path).status_code == 404

    def test_errors_do_not_reveal_internal_details(self, settings: WebSettings) -> None:
        app = create_app(settings)

        @app.get("/boom")
        def boom() -> None:
            raise RuntimeError("secret internal detail")

        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.get("/boom")
        assert response.status_code == 500
        assert "secret internal detail" not in response.text
        assert "RuntimeError" not in response.text
        assert str(settings.database_path) not in response.text

    def test_server_does_not_expose_database_path_or_environment(
        self, client: TestClient, settings: WebSettings
    ) -> None:
        for path in ("/", "/healthz", "/missing"):
            body = client.get(path).text
            assert str(settings.database_path) not in body
            assert "AGENTIC_SDLC" not in body


class TestReadOnly:
    def test_every_route_accepts_only_get(self, settings: WebSettings) -> None:
        app = create_app(settings)
        for route in app.routes:
            if isinstance(route, APIRoute):
                assert route.methods is not None
                assert route.methods <= {"GET", "HEAD"}, route.path

    @pytest.mark.parametrize("method", WRITE_METHODS)
    @pytest.mark.parametrize("path", ["/", "/healthz", "/static/css/app.css"])
    def test_write_methods_are_rejected(self, client: TestClient, method: str, path: str) -> None:
        response = client.request(method, path)
        assert response.status_code == 405

    def test_request_connections_cannot_write(
        self, client: TestClient, settings: WebSettings
    ) -> None:
        conn = connect(settings.database_path, read_only=True)
        try:
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                conn.execute("DELETE FROM workflow_runs")
        finally:
            conn.close()


class TestDemoDatabase:
    def test_startup_creates_and_seeds_the_database(
        self, client: TestClient, settings: WebSettings
    ) -> None:
        assert settings.database_path.exists()
        assert count_runs(settings.database_path, ExecutionMode.SIMULATED) == DEFAULT_RUN_COUNT

    def test_seeded_data_ends_at_the_reference_date(
        self, client: TestClient, settings: WebSettings
    ) -> None:
        conn = connect(settings.database_path)
        try:
            newest = WorkflowRepository(conn).list_runs(limit=1)[0]
        finally:
            conn.close()
        assert newest.started_at < reference_end(FIXED_DATE)

    def test_restarting_does_not_duplicate_demo_data(self, settings: WebSettings) -> None:
        for _ in range(2):
            with TestClient(create_app(settings)):
                pass
        assert count_runs(settings.database_path) == DEFAULT_RUN_COUNT

    @pytest.mark.parametrize("seed_demo_data", [True, False])
    def test_startup_refuses_a_live_database(
        self, settings: WebSettings, seed_demo_data: bool
    ) -> None:
        open_database(settings.database_path, DatabaseKind.LIVE).close()
        before = settings.database_path.read_bytes()
        app = create_app(settings.model_copy(update={"seed_demo_data": seed_demo_data}))
        with pytest.raises(UnsupportedDatabaseError, match="not a demo database"), TestClient(app):
            pass
        assert settings.database_path.read_bytes() == before

    def test_new_states_have_labels_but_no_public_filter(self, client: TestClient) -> None:
        macros = environment.get_template("_macros.html").module
        assert "Paused" in macros.run_status_badge(RunStatus.PAUSED)  # type: ignore[attr-defined]
        badge = macros.stage_status_badge(StageStatus.INTERRUPTED)  # type: ignore[attr-defined]
        assert "Interrupted" in badge
        assert "bg-amber" in macros.stage_dot_class(StageStatus.INTERRUPTED)  # type: ignore[attr-defined]
        assert 'value="paused"' not in client.get("/runs").text

    def test_seeding_can_be_disabled(self, tmp_path: Path) -> None:
        settings = WebSettings(
            database_path=tmp_path / "empty.sqlite3",
            seed_demo_data=False,
            demo_reference_date=FIXED_DATE,
        )
        with TestClient(create_app(settings)) as client:
            assert client.get("/").status_code == 200
        assert count_runs(settings.database_path) == 0


class TestSettings:
    def test_defaults(self) -> None:
        settings = WebSettings.from_env({})
        assert settings.database_path == Path("data/demo.sqlite3")
        assert settings.seed_demo_data is True
        assert settings.demo_reference_date is None

    def test_reads_environment_variables(self) -> None:
        settings = WebSettings.from_env(
            {
                "AGENTIC_SDLC_DB_PATH": "/tmp/x.sqlite3",
                "AGENTIC_SDLC_SEED_DEMO": "false",
                "AGENTIC_SDLC_DEMO_DATE": "2026-12-01",
            }
        )
        assert settings.database_path == Path("/tmp/x.sqlite3")
        assert settings.seed_demo_data is False
        assert settings.demo_reference_date == date(2026, 12, 1)

    def test_invalid_values_are_rejected(self) -> None:
        with pytest.raises(ValueError):
            WebSettings.from_env({"AGENTIC_SDLC_DEMO_DATE": "not-a-date"})
