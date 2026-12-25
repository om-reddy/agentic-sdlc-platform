"""Tests for the About page."""

import re

from fastapi.testclient import TestClient

from agentic_sdlc.domain.models import Stage
from agentic_sdlc.services.agents import AGENT_PROFILES
from agentic_sdlc.web.security import SECURITY_HEADERS


class TestAboutPage:
    def test_renders_with_navigation_active(self, client: TestClient) -> None:
        response = client.get("/about")
        assert response.status_code == 200
        assert re.search(r'href="/about"\s+class="nav-link nav-link-active"', response.text)

    def test_lists_the_seven_stages_in_order(self, client: TestClient) -> None:
        html = client.get("/about").text
        assert re.findall(r'data-about-stage="([a-z]+)"', html) == [s.value for s in Stage]
        for label in ("Intake", "Requirements", "Design", "Code", "Review", "Test", "Release"):
            assert f"· {label}<" in html

    def test_describes_every_agent(self, client: TestClient) -> None:
        html = client.get("/about").text
        for profile in AGENT_PROFILES.values():
            assert profile.name in html
            assert profile.responsibility in html

    def test_discloses_synthetic_data_and_planned_live_agents(self, client: TestClient) -> None:
        html = " ".join(client.get("/about").text.split())  # template text wraps lines
        assert "All data shown is synthetic." in html
        assert "No AI agents are running behind this dashboard yet." in html
        assert "illustrative token prices" in html
        assert "Simulated" in html
        planned = re.search(r"data-planned>.*?</ul>", html, re.S)
        assert planned and "Live agents" in planned.group(0)
        implemented = re.search(r"data-implemented>.*?</ul>", html, re.S)
        assert implemented and "Live agents" not in implemented.group(0)

    def test_lists_deployment_as_implemented_and_live_agents_as_planned(
        self, client: TestClient
    ) -> None:
        """The deployed demo is done; live agents are not. The page must not mix them up."""
        html = " ".join(client.get("/about").text.split())
        implemented = re.search(r"data-implemented>.*?</ul>", html, re.S)
        planned = re.search(r"data-planned>.*?</ul>", html, re.S)
        assert implemented and planned
        assert "Public read-only demo deployed on Render" in implemented.group(0)
        assert "deployment" not in planned.group(0).lower()
        assert "Live agents" in planned.group(0)
        assert "No AI agents are running behind this dashboard yet." in html

    def test_lists_the_command_line_agent_and_its_tools_as_implemented(
        self, client: TestClient
    ) -> None:
        html = " ".join(client.get("/about").text.split())
        implemented = re.search(r"data-implemented>.*?</ul>", html, re.S)
        planned = re.search(r"data-planned>.*?</ul>", html, re.S)
        assert implemented and planned
        assert "A requirements agent, run from the command line" in implemented.group(0)
        assert "Read-only agent tools" in implemented.group(0)
        assert "agent tools" not in planned.group(0)

    def test_says_that_the_workflow_is_a_target_design(self, client: TestClient) -> None:
        html = " ".join(client.get("/about").text.split())
        assert "This is the target design. Today only the requirements agent exists" in html

    def test_links_to_the_source_code(self, client: TestClient) -> None:
        html = client.get("/about").text
        assert 'href="https://github.com/om-reddy/agentic-sdlc-platform" rel="noopener"' in html

    def test_security_headers_no_inline_code_and_read_only(self, client: TestClient) -> None:
        response = client.get("/about")
        for name, value in SECURITY_HEADERS.items():
            assert response.headers[name] == value
        assert "style=" not in response.text
        assert all("src=" in tag for tag in re.findall(r"<script\b[^>]*>", response.text))
        assert client.post("/about").status_code == 405
