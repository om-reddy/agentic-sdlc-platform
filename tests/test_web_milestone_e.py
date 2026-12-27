"""Tests for the Agent Activity, Workflow and Artifact Viewer pages."""

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agentic_sdlc.demo.seed import generate_demo_data, reference_end
from agentic_sdlc.domain.models import ArtifactType, Stage
from agentic_sdlc.storage.database import connect
from agentic_sdlc.storage.repository import WorkflowRepository
from agentic_sdlc.storage.schema import DatabaseKind, initialize_schema
from agentic_sdlc.web.app import create_app
from agentic_sdlc.web.security import SECURITY_HEADERS
from agentic_sdlc.web.settings import WebSettings
from factories import FIXED_DATE, make_run_detail

DEMO = generate_demo_data(end=reference_end(FIXED_DATE))  # identical to what the app seeds
NEW_PAGES = ["/agents", "/workflow", "/workflow?stage=coding", "/artifacts"]


def rows(html: str, marker: str) -> int:
    return len(re.findall(rf"{marker}=", html))


def htmx(target: str) -> dict[str, str]:
    return {"HX-Request": "true", "HX-Target": target}


def empty_client(tmp_path: Path) -> TestClient:
    settings = WebSettings(
        database_path=tmp_path / "empty.sqlite3",
        seed_demo_data=False,
        demo_reference_date=FIXED_DATE,
    )
    return TestClient(create_app(settings))


class TestAgentActivity:
    def test_shows_every_agent_with_calculated_metrics(self, client: TestClient) -> None:
        html = client.get("/agents").text
        assert rows(html, "data-agent") == 6
        review = html[html.index('data-agent="review_agent"') :]
        review = review[: review.index("</li>")]
        assert "Review Agent" in review and "code changes for correctness" in review
        assert re.search(r"data-executions>33<", review)
        assert re.search(r"data-failed>6<", review)
        assert re.search(r"data-success-rate>82%<", review)
        assert "Simulated" in html

    def test_lists_recent_executions_with_run_links(self, client: TestClient) -> None:
        html = client.get("/agents").text
        assert rows(html, "data-execution-row") == 15
        assert "Showing" in html and ">213<" in html
        newest_run = DEMO.runs[-1].run.id
        assert f'href="/runs/{newest_run}"' in html

    def test_filter_by_agent_and_status(self, client: TestClient) -> None:
        html = client.get("/agents?agent=review_agent&status=failed").text
        assert rows(html, "data-execution-row") == 6
        assert 'value="review_agent" selected' in html and 'value="failed" selected' in html
        assert "Review Agent: recent activity" in html

    def test_rework_attempts_are_marked(self, client: TestClient) -> None:
        html = client.get("/agents?agent=coding_agent&page=1").text
        all_pages = html + client.get("/agents?agent=coding_agent&page=2").text
        all_pages += client.get("/agents?agent=coding_agent&page=3").text
        assert all_pages.count("Attempt 2 · rework") == 6

    def test_htmx_returns_only_the_executions_section(self, client: TestClient) -> None:
        response = client.get("/agents?agent=test_agent", headers=htmx("agent-executions"))
        assert "<html" not in response.text and "data-agent=" not in response.text
        assert rows(response.text, "data-execution-row") == 15
        assert response.headers["Vary"] == "HX-Request"

    def test_pagination_keeps_filters(self, client: TestClient) -> None:
        html = client.get("/agents?agent=coding_agent").text
        assert "/agents?agent=coding_agent&amp;page=2" in html
        assert "Page 1 of 3" in html

    def test_no_matches(self, client: TestClient) -> None:
        html = client.get("/agents?agent=requirements_agent&status=failed").text
        assert "No executions match these filters." in html

    @pytest.mark.parametrize("query", ["agent=intern", "status=pending", "page=0"])
    def test_invalid_filters_return_400(self, client: TestClient, query: str) -> None:
        response = client.get(f"/agents?{query}")
        assert response.status_code == 400
        assert "intern" not in response.text


class TestWorkflow:
    def test_shows_the_seven_stages_in_order(self, client: TestClient) -> None:
        html = client.get("/workflow").text
        stages = re.findall(r'data-pipeline-stage="([a-z]+)"', html)
        assert stages == [s.value for s in Stage]
        for label in ("Intake", "Requirements", "Design", "Code", "Review", "Test", "Release"):
            assert f"· {label}<" in html

    def test_stage_counts_rates_and_rework(self, client: TestClient) -> None:
        html = client.get("/workflow").text
        executions = re.findall(r"data-stage-executions>(\d+)<", html)
        assert [int(n) for n in executions] == [32, 32, 32, 34, 33, 27, 23]
        assert "6 of 32 runs needed rework" in html
        assert "82%" in html  # review success rate
        funnel = re.findall(r'data-funnel-stage="[a-z]+".*?font-semibold">(\d+)<', html, re.S)
        assert [int(n) for n in funnel] == [32, 32, 32, 28, 27, 27, 23]

    def test_recent_activity_links_to_runs(self, client: TestClient) -> None:
        html = client.get("/workflow").text
        assert 'data-stage-panel="all"' in html
        assert rows(html, "data-execution-row") == 10
        assert re.search(r'href="/runs/run_sim_\d{4}"', html)

    def test_selecting_a_stage_shows_its_breakdown(self, client: TestClient) -> None:
        html = client.get("/workflow?stage=review").text
        assert 'data-stage-panel="review"' in html
        counts = dict(
            re.findall(r'data-status="([a-z]+)".*?tabular-nums text-slate-900">(\d+)<', html, re.S)
        )
        assert counts == {
            "succeeded": "27",
            "failed": "6",
            "running": "0",
            "pending": "2",
            "skipped": "3",
        }
        assert 'aria-current="true"' in html
        assert rows(html, "data-execution-row") == 10
        assert html.count('data-execution-stage="review"') == 10

    def test_htmx_swaps_pipeline_and_panel_only(self, client: TestClient) -> None:
        response = client.get("/workflow?stage=testing", headers=htmx("workflow-explorer"))
        assert "<html" not in response.text
        assert 'data-stage-panel="testing"' in response.text
        assert "data-funnel" not in response.text
        assert response.headers["Vary"] == "HX-Request"

    def test_invalid_stage_returns_400(self, client: TestClient) -> None:
        assert client.get("/workflow?stage=deploy").status_code == 400


class TestArtifacts:
    def test_list_with_links_to_viewer_and_runs(self, client: TestClient) -> None:
        html = client.get("/artifacts").text
        assert rows(html, "data-artifact-row") == 15
        assert ">180<" in html and "Page 1 of 12" in html
        first = re.search(r'data-artifact-row="([^"]+)"', html)
        assert first and f'href="/artifacts/{first.group(1)}"' in html
        assert re.search(r'href="/runs/run_sim_\d{4}"', html)

    @pytest.mark.parametrize("artifact_type", list(ArtifactType))
    def test_filter_by_each_type(self, client: TestClient, artifact_type: ArtifactType) -> None:
        expected = sum(a.artifact_type is artifact_type for d in DEMO.runs for a in d.artifacts)
        html = client.get(f"/artifacts?type={artifact_type.value}").text
        summary = re.search(r"data-results-summary>.*?</p>", html, re.S)
        assert summary and f">{expected}</span> artifacts" in summary.group(0)
        assert rows(html, "data-artifact-row") == min(expected, 15)

    def test_filter_by_run_from_run_details(self, client: TestClient) -> None:
        detail = DEMO.runs[2]
        run_page = client.get(f"/runs/{detail.run.id}").text
        assert f'href="/artifacts?run={detail.run.id}"' in run_page
        assert all(f'href="/artifacts/{a.id}"' in run_page for a in detail.artifacts)

        html = client.get(f"/artifacts?run={detail.run.id}").text
        assert rows(html, "data-artifact-row") == len(detail.artifacts)
        assert "data-run-filter" in html

    def test_htmx_returns_only_results(self, client: TestClient) -> None:
        response = client.get("/artifacts?type=design", headers=htmx("artifacts-results"))
        assert "<html" not in response.text and rows(response.text, "data-artifact-row") == 15

    @pytest.mark.parametrize("query", ["type=spreadsheet", "run=bad%20id", "page=-1"])
    def test_invalid_filters_return_400(self, client: TestClient, query: str) -> None:
        assert client.get(f"/artifacts?{query}").status_code == 400

    def test_empty_filter_result(self, client: TestClient) -> None:
        html = client.get("/artifacts?run=run_does_not_exist").text
        assert "No artifacts match these filters." in html


class TestArtifactViewer:
    def test_shows_metadata_content_and_origin(self, client: TestClient) -> None:
        detail = DEMO.runs[0]
        artifact = next(a for a in detail.artifacts if a.artifact_type is ArtifactType.DESIGN)
        html = client.get(f"/artifacts/{artifact.id}").text
        assert artifact.title in html
        assert "Design" in html and "Architecture Agent" in html
        assert detail.feature_request.title in html
        assert f'href="/runs/{detail.run.id}"' in html
        assert "Back to run" in html
        assert "data-siblings" in html
        assert "Simulated" in html
        # Markdown is shown as text, not rendered.
        assert "## Approach" in html and "<h2>Approach" not in html

    def test_code_diff_lines_are_coloured_but_plain_text(self, client: TestClient) -> None:
        detail = DEMO.runs[0]
        diff = next(a for a in detail.artifacts if a.artifact_type is ArtifactType.CODE_DIFF)
        html = client.get(f"/artifacts/{diff.id}").text
        assert "data-diff" in html
        assert html.count("diff-line diff-added") == sum(
            line.startswith("+") and not line.startswith("+++")
            for line in diff.content.splitlines()
        )
        assert "diff-line diff-hunk" in html
        assert "Coding Agent" in html

    def test_unknown_artifact_returns_404(self, client: TestClient) -> None:
        response = client.get("/artifacts/run_sim_0001_art_99")
        assert response.status_code == 404
        assert "does not exist" in response.text

    @pytest.mark.parametrize("artifact_id", ["bad%20id", "art%3Cscript%3E", "x" * 65])
    def test_malformed_ids_return_400(self, client: TestClient, artifact_id: str) -> None:
        assert client.get(f"/artifacts/{artifact_id}").status_code == 400


class TestUntrustedContentIsEscaped:
    """Artifact content may come from an LLM: it must never become live HTML."""

    PAYLOAD = (
        '<script>alert("x")</script><img src=x onerror=alert(1)> **bold** [link](javascript:x)'
    )

    @pytest.fixture
    def hostile_client(self, settings: WebSettings) -> TestClient:
        conn = connect(settings.database_path)
        initialize_schema(conn, DatabaseKind.DEMO)
        repo = WorkflowRepository(conn)
        detail = make_run_detail("run_hostile")
        hostile = (
            detail.artifacts[0].model_copy(update={"id": "art_hostile", "content": self.PAYLOAD}),
            detail.artifacts[0].model_copy(
                update={
                    "id": "art_hostile_diff",
                    "artifact_type": ArtifactType.CODE_DIFF,
                    "content": "+" + self.PAYLOAD + "\n-</pre><script>bad()</script>",
                    "title": '<b onmouseover="x">Diff</b>',
                }
            ),
        )
        repo.add_feature_request(detail.feature_request)
        repo.save_run(detail.model_copy(update={"artifacts": hostile}))
        conn.close()
        # Seeding would replace these simulated records at startup.
        return TestClient(create_app(settings.model_copy(update={"seed_demo_data": False})))

    @pytest.mark.parametrize("artifact_id", ["art_hostile", "art_hostile_diff"])
    def test_content_and_title_are_escaped(
        self, hostile_client: TestClient, artifact_id: str
    ) -> None:
        with hostile_client as client:
            html = client.get(f"/artifacts/{artifact_id}").text
        assert "<script>alert" not in html and "<script>bad" not in html
        assert "<img src=x" not in html and 'onmouseover="x"' not in html
        assert "&lt;script&gt;" in html
        assert "<strong>" not in html and 'href="javascript' not in html

    def test_list_and_run_pages_escape_titles_too(self, hostile_client: TestClient) -> None:
        with hostile_client as client:
            for path in ("/artifacts?run=run_hostile", "/runs/run_hostile"):
                html = client.get(path).text
                assert '<b onmouseover="x">' not in html, path
                assert "&lt;b onmouseover=" in html, path


class TestEmptyStates:
    def test_new_pages_without_any_runs(self, tmp_path: Path) -> None:
        with empty_client(tmp_path) as client:
            agents = client.get("/agents").text
            assert "No agent activity yet." in agents and rows(agents, "data-agent") == 6
            assert "No workflow runs yet" in client.get("/workflow").text
            assert "No artifacts yet." in client.get("/artifacts").text


class TestSecurityAndNavigation:
    @pytest.mark.parametrize("path", [*NEW_PAGES, "/artifacts/run_sim_0001_art_01"])
    def test_security_headers_and_no_inline_code(self, client: TestClient, path: str) -> None:
        response = client.get(path)
        assert response.status_code == 200
        for name, value in SECURITY_HEADERS.items():
            assert response.headers[name] == value
        assert "style=" not in response.text
        assert all("src=" in tag for tag in re.findall(r"<script\b[^>]*>", response.text))

    @pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
    @pytest.mark.parametrize("path", ["/agents", "/workflow", "/artifacts", "/artifacts/x"])
    def test_pages_are_read_only(self, client: TestClient, method: str, path: str) -> None:
        assert client.request(method, path).status_code == 405

    @pytest.mark.parametrize(
        ("path", "key"),
        [("/agents", "agents"), ("/workflow", "workflow"), ("/artifacts", "artifacts")],
    )
    def test_navigation_enabled_and_active(self, client: TestClient, path: str, key: str) -> None:
        html = client.get(path).text
        assert re.search(rf'href="{path}"\s+class="nav-link nav-link-active"', html)
        assert ">Soon<" not in html  # every section is available


class TestMilestoneERefinements:
    def test_run_filter_chip_removes_only_the_run_filter(self, client: TestClient) -> None:
        run_id = DEMO.runs[2].run.id
        html = client.get(f"/artifacts?type=code_diff&run={run_id}").text
        chip = re.search(r"data-run-filter>.*?</div>", html, re.S)
        assert chip
        assert f'href="/runs/{run_id}"' in chip.group(0)
        assert 'href="/artifacts?type=code_diff" data-remove-run-filter' in chip.group(0)
        assert f'aria-label="Remove run filter {run_id}"' in chip.group(0)

        only_run = client.get(f"/artifacts?run={run_id}").text
        assert 'href="/artifacts" data-remove-run-filter' in only_run

    def test_no_chip_without_a_run_filter(self, client: TestClient) -> None:
        assert "data-run-filter" not in client.get("/artifacts?type=design").text

    def test_run_details_use_short_stage_labels(self, client: TestClient) -> None:
        detail = next(d for d in DEMO.runs if any(s.attempt == 2 for s in d.stages))
        html = client.get(f"/runs/{detail.run.id}").text
        assert re.search(r"\d\. Code<", html) and re.search(r"\d\. Test<", html)
        assert re.search(r'font-medium text-slate-900">Code<', html)  # timeline
        assert not re.search(r">\s*\d?\.?\s*(Coding|Testing)\s*<", html)
