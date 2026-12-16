"""Tests for the Executive Overview, Workflow Runs and Run Details pages."""

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agentic_sdlc.demo.seed import generate_demo_data, reference_end
from agentic_sdlc.domain.models import RunStatus
from agentic_sdlc.web.app import create_app
from agentic_sdlc.web.security import SECURITY_HEADERS
from agentic_sdlc.web.settings import WebSettings
from factories import FIXED_DATE

HTMX_RESULTS = {"HX-Request": "true", "HX-Target": "runs-results"}
DEMO = generate_demo_data(end=reference_end(FIXED_DATE))  # identical to what the app seeds


def kpi_value(html: str, key: str) -> str:
    match = re.search(rf'data-kpi="{key}".*?tabular-nums text-slate-900">([^<]*)<', html, re.S)
    assert match, key
    return match.group(1)


def row_count(html: str) -> int:
    return html.count("data-run-row")


def find_run(status: RunStatus) -> str:
    return next(d.run.id for d in DEMO.runs if d.run.status is status)


class TestOverview:
    def test_kpis_are_calculated_from_the_database(self, client: TestClient) -> None:
        html = client.get("/").text
        assert kpi_value(html, "total-runs") == "32"
        assert kpi_value(html, "success-rate") == "77%"  # 23 of 30 finished runs
        assert kpi_value(html, "rework-rate") == "22%"  # 6 of 27 reviewed runs
        assert kpi_value(html, "approvals") == "51 / 3"
        assert kpi_value(html, "cost-per-run").startswith("$")
        assert re.match(r"\d+[dhm]", kpi_value(html, "cycle-time"))

    def test_status_breakdown(self, client: TestClient) -> None:
        html = client.get("/").text
        expected = {
            "succeeded": 23,
            "failed": 4,
            "rejected": 3,
            "running": 1,
            "awaiting_approval": 1,
        }
        for status, count in expected.items():
            match = re.search(rf'data-status="{status}".*?font-semibold">(\d+)<', html, re.S)
            assert match and int(match.group(1)) == count, status

    def test_trend_chart_has_14_days(self, client: TestClient) -> None:
        html = client.get("/").text
        assert "Run activity, last 14 days" in html
        assert html.count("<title>") - 1 == 14  # one tooltip per day, plus the page <title>

    def test_labels_simulated_metrics_and_illustrative_costs(self, client: TestClient) -> None:
        html = client.get("/").text
        assert "Simulated" in html
        assert "illustrative token pricing" in html
        assert "not real billing data" in html

    def test_recent_runs_link_to_details(self, client: TestClient) -> None:
        html = client.get("/").text
        assert row_count(html) == 5
        newest = DEMO.runs[-1].run.id
        assert f'href="/runs/{newest}"' in html

    def test_empty_state_without_runs(self, tmp_path: Path) -> None:
        settings = WebSettings(
            database_path=tmp_path / "empty.sqlite3",
            seed_demo_data=False,
            demo_reference_date=FIXED_DATE,
        )
        with TestClient(create_app(settings)) as client:
            response = client.get("/")
        assert response.status_code == 200
        assert "No workflow runs yet" in response.text
        assert "data-kpi" not in response.text


class TestRunsList:
    def test_first_page(self, client: TestClient) -> None:
        response = client.get("/runs")
        assert response.status_code == 200
        assert row_count(response.text) == 15
        assert "Showing" in response.text and ">1–15<" in response.text and ">32<" in response.text
        assert "Page 1 of 3" in response.text
        assert 'rel="next"' in response.text and 'rel="prev"' not in response.text

    def test_shows_required_columns(self, client: TestClient) -> None:
        html = client.get("/runs").text
        for heading in ("Feature", "Status", "Mode", "Started", "Duration", "Est. cost"):
            assert heading in html
        assert "Simulated" in html

    def test_pagination(self, client: TestClient) -> None:
        html = client.get("/runs?page=3").text
        assert row_count(html) == 2
        assert "Page 3 of 3" in html
        assert 'rel="prev"' in html and 'rel="next"' not in html

    def test_page_beyond_the_end_shows_last_page(self, client: TestClient) -> None:
        assert "Page 3 of 3" in client.get("/runs?page=50").text

    def test_status_filter(self, client: TestClient) -> None:
        html = client.get("/runs?status=failed").text
        assert row_count(html) == 4
        assert "Pagination" not in html  # a single page needs no pagination
        assert 'value="failed" selected' in html

    def test_date_range_filter(self, client: TestClient) -> None:
        days = sorted({d.run.started_at.date() for d in DEMO.runs})
        start, end = days[0], days[2]
        expected = sum(start <= d.run.started_at.date() <= end for d in DEMO.runs)
        html = client.get(f"/runs?date_from={start}&date_to={end}").text
        assert row_count(html) == expected

    def test_filters_are_kept_in_pagination_links(self, client: TestClient) -> None:
        html = client.get("/runs?status=succeeded").text
        assert "/runs?status=succeeded&amp;page=2" in html

    def test_empty_filter_result(self, client: TestClient) -> None:
        html = client.get("/runs?date_from=2020-01-01&date_to=2020-01-31").text
        assert "No runs match these filters." in html
        assert row_count(html) == 0

    def test_blank_filter_fields_mean_all_runs(self, client: TestClient) -> None:
        assert row_count(client.get("/runs?status=&date_from=&date_to=").text) == 15

    @pytest.mark.parametrize(
        "query",
        [
            "status=pretend",
            "date_from=yesterday",
            "page=0",
            "date_from=2026-12-10&date_to=2026-12-01",
        ],
    )
    def test_invalid_filters_show_a_friendly_400(self, client: TestClient, query: str) -> None:
        response = client.get(f"/runs?{query}")
        assert response.status_code == 400
        assert "not valid" in response.text
        assert "pretend" not in response.text and "yesterday" not in response.text

    def test_htmx_request_returns_only_the_results_section(self, client: TestClient) -> None:
        response = client.get("/runs?status=rejected", headers=HTMX_RESULTS)
        assert response.status_code == 200
        assert "<html" not in response.text
        assert row_count(response.text) == 3
        assert response.headers["Vary"] == "HX-Request"
        for name, value in SECURITY_HEADERS.items():
            assert response.headers[name] == value

    def test_htmx_history_restore_gets_the_full_page(self, client: TestClient) -> None:
        headers = {**HTMX_RESULTS, "HX-History-Restore-Request": "true"}
        assert "<html" in client.get("/runs", headers=headers).text

    def test_rows_link_to_run_details(self, client: TestClient) -> None:
        html = client.get("/runs").text
        links = re.findall(r'href="/runs/(run_sim_\d{4})"', html)
        assert len(links) == 15


class TestRunDetails:
    def test_summary_and_feature_request(self, client: TestClient) -> None:
        detail = next(d for d in DEMO.runs if d.run.status is RunStatus.SUCCEEDED)
        html = client.get(f"/runs/{detail.run.id}").text
        assert detail.feature_request.title in html
        assert detail.feature_request.summary in html
        assert detail.run.id in html
        assert f"{detail.run.input_tokens:,} / {detail.run.output_tokens:,}" in html
        assert "illustrative" in html
        assert "Simulated" in html

    def test_stage_timeline_progress_and_rework(self, client: TestClient) -> None:
        detail = next(d for d in DEMO.runs if any(s.attempt == 2 for s in d.stages))
        html = client.get(f"/runs/{detail.run.id}").text
        assert html.count("data-timeline-stage=") == len(detail.stages)
        assert html.count('data-stage="') == 7
        assert "Attempt 2 · rework" in html
        assert "2 attempts" in html

    def test_events_are_listed_in_chronological_order(self, client: TestClient) -> None:
        detail = DEMO.runs[0]
        html = client.get(f"/runs/{detail.run.id}").text
        assert row_count(html) == 0
        assert html.count("data-event-row") == len(detail.events)
        times = re.findall(r'data-event-row>\s*<td[^>]*title="([^"]+)"', html)
        assert times == [
            f"{e.occurred_at.day} {e.occurred_at:%b %Y, %H:%M} UTC" for e in detail.events
        ]

    def test_approval_decisions(self, client: TestClient) -> None:
        detail = next(d for d in DEMO.runs if d.run.status is RunStatus.REJECTED)
        html = client.get(f"/runs/{detail.run.id}").text
        assert "Rejected" in html
        rejection = next(a for a in detail.approvals if a.outcome == "rejected")
        assert rejection.comment in html

    def test_artifacts_are_listed_and_escaped(self, client: TestClient) -> None:
        detail = next(d for d in DEMO.runs if d.run.status is RunStatus.SUCCEEDED)
        html = client.get(f"/runs/{detail.run.id}").text
        for artifact in detail.artifacts:
            assert artifact.title in html
        assert "frozenset({&#34;" in html or "frozenset({&quot;" in html  # code shown, escaped

    def test_in_progress_run(self, client: TestClient) -> None:
        html = client.get(f"/runs/{find_run(RunStatus.RUNNING)}").text
        assert "In progress" in html
        assert "No approval decisions yet." not in html  # design was approved

    def test_awaiting_run_has_no_decisions_yet(self, client: TestClient) -> None:
        html = client.get(f"/runs/{find_run(RunStatus.AWAITING_APPROVAL)}").text
        assert "No approval decisions yet." in html
        assert "Approval requested" in html

    def test_unknown_run_returns_friendly_404(self, client: TestClient) -> None:
        response = client.get("/runs/run_sim_9999")
        assert response.status_code == 404
        assert "does not exist" in response.text

    @pytest.mark.parametrize("run_id", ["bad%20id", "run;drop", "x" * 65])
    def test_malformed_run_ids_are_rejected(self, client: TestClient, run_id: str) -> None:
        assert client.get(f"/runs/{run_id}").status_code == 400


class TestPageSafety:
    @pytest.mark.parametrize("path", ["/", "/runs", "/runs?status=failed"])
    def test_no_inline_styles_or_scripts(self, client: TestClient, path: str) -> None:
        html = client.get(path).text
        assert "style=" not in html
        assert all("src=" in tag for tag in re.findall(r"<script\b[^>]*>", html))

    def test_run_detail_page_has_no_inline_styles(self, client: TestClient) -> None:
        html = client.get(f"/runs/{DEMO.runs[0].run.id}").text
        assert "style=" not in html

    def test_navigation_marks_runs_active_and_links_it(self, client: TestClient) -> None:
        html = client.get("/runs").text
        assert re.search(r'href="/runs"\s+class="nav-link nav-link-active"', html)
        assert html.count(">Soon<") == 4  # Agents, Workflow, Artifacts, About
