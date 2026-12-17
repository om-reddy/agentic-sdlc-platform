"""Tests for the Artifact Viewer service: listing, filtering, authorship and diff lines."""

import sqlite3

import pytest
from pydantic import ValidationError

from agentic_sdlc.demo.seed import DemoData, generate_demo_data, seed_database
from agentic_sdlc.domain.models import AgentRole, ArtifactType
from agentic_sdlc.services.artifacts import (
    ArtifactFilters,
    artifact_author,
    classify_diff_line,
    diff_lines,
    load_artifact_view,
    load_artifacts_page,
)
from agentic_sdlc.storage.repository import WorkflowRepository
from factories import make_run_detail


@pytest.fixture
def demo() -> DemoData:
    return generate_demo_data()


@pytest.fixture
def seeded(conn: sqlite3.Connection, repo: WorkflowRepository) -> WorkflowRepository:
    seed_database(conn)
    return repo


class TestDiffLines:
    @pytest.mark.parametrize(
        ("line", "kind"),
        [
            ("diff --git a/x.py b/x.py", "file"),
            ("--- /dev/null", "file"),
            ("+++ b/x.py", "file"),
            ("new file mode 100644", "file"),
            ("@@ -0,0 +1,13 @@", "hunk"),
            ("+REQUIRED = 1", "added"),
            ("-OLD = 1", "removed"),
            ("    unchanged()", "context"),
            ("", "context"),
        ],
    )
    def test_classify(self, line: str, kind: str) -> None:
        assert classify_diff_line(line) == kind

    def test_text_is_kept_exactly(self) -> None:
        content = '+print("<b>hi</b>")\n-x = 1\n context'
        assert [line.text for line in diff_lines(content)] == content.splitlines()


class TestArtifactFilters:
    def test_parses_type_and_run(self) -> None:
        filters = ArtifactFilters.model_validate({"type": "code_diff", "run": "run_sim_0003"})
        assert filters.type is ArtifactType.CODE_DIFF and filters.run == "run_sim_0003"
        assert filters.query_string() == "type=code_diff&run=run_sim_0003"

    @pytest.mark.parametrize(
        "values", [{"type": "spreadsheet"}, {"run": "run;drop"}, {"run": "x" * 65}]
    )
    def test_rejects_invalid_values(self, values: dict[str, str]) -> None:
        with pytest.raises(ValidationError):
            ArtifactFilters.model_validate(values)


class TestArtifactsPage:
    def test_lists_all_artifacts_newest_first(self, seeded: WorkflowRepository) -> None:
        page = load_artifacts_page(seeded, ArtifactFilters())
        assert (page.total, page.pages, len(page.items)) == (180, 12, 15)
        created = [i.artifact.created_at for i in page.items]
        assert created == sorted(created, reverse=True)

    def test_filter_by_type(self, seeded: WorkflowRepository, demo: DemoData) -> None:
        expected = sum(
            a.artifact_type is ArtifactType.CODE_DIFF for d in demo.runs for a in d.artifacts
        )
        page = load_artifacts_page(seeded, ArtifactFilters(type=ArtifactType.CODE_DIFF))
        assert page.total == expected
        assert all(i.artifact.artifact_type is ArtifactType.CODE_DIFF for i in page.items)

    def test_filter_by_run_shows_that_runs_artifacts_with_its_feature(
        self, seeded: WorkflowRepository, demo: DemoData
    ) -> None:
        detail = demo.runs[4]
        page = load_artifacts_page(seeded, ArtifactFilters(run=detail.run.id), page_size=50)
        assert {i.artifact.id for i in page.items} == {a.id for a in detail.artifacts}
        assert {i.feature_title for i in page.items} == {detail.feature_request.title}

    def test_unknown_run(self, seeded: WorkflowRepository) -> None:
        assert load_artifacts_page(seeded, ArtifactFilters(run="run_missing")).total == 0

    def test_empty_database(self, repo: WorkflowRepository) -> None:
        page = load_artifacts_page(repo, ArtifactFilters())
        assert page.total == 0 and page.items == ()


class TestArtifactView:
    def test_missing_artifact_returns_none(self, seeded: WorkflowRepository) -> None:
        assert load_artifact_view(seeded, "art_missing") is None

    def test_view_links_to_run_feature_author_and_siblings(
        self, seeded: WorkflowRepository, demo: DemoData
    ) -> None:
        detail = next(d for d in demo.runs if any(s.attempt == 2 for s in d.stages))
        revision = next(a for a in detail.artifacts if "revision 2" in a.title)
        view = load_artifact_view(seeded, revision.id)
        assert view is not None
        assert view.detail.run.id == detail.run.id
        assert view.detail.feature_request.title == detail.feature_request.title
        assert view.author is AgentRole.CODING
        assert view.is_diff and view.diff_stats[0] > 0
        assert revision not in view.siblings and len(view.siblings) == len(detail.artifacts) - 1

    def test_author_is_the_agent_of_the_artifacts_stage(self, demo: DemoData) -> None:
        detail = demo.runs[0]
        authors = {a.artifact_type: artifact_author(a, detail.stages) for a in detail.artifacts}
        assert authors[ArtifactType.REQUIREMENTS] is AgentRole.REQUIREMENTS
        assert authors[ArtifactType.DESIGN] is AgentRole.ARCHITECTURE

    def test_author_unknown_without_a_matching_stage(self) -> None:
        detail = make_run_detail()
        artifact = detail.artifacts[0].model_copy(update={"stage": "release"})
        assert artifact_author(artifact, detail.stages) is None
