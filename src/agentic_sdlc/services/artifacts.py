"""Artifact Viewer: the documents and code changes agents produce during a run.

Security: artifact content is untrusted text (in live mode it comes from an LLM). It is never
rendered as Markdown or HTML. Templates show it as plain, auto-escaped text; for code diffs
this module only splits the text into lines and labels each line's kind (added, removed,
...) so the template can colour it. The text itself is never changed or interpreted.
"""

from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field

from agentic_sdlc.domain.models import (
    AgentRole,
    Artifact,
    ArtifactType,
    RunDetail,
    StageExecution,
)
from agentic_sdlc.services.listing import (
    ID_MAX_LENGTH,
    ID_PATTERN,
    ListFilters,
    Page,
    clamp_page,
)
from agentic_sdlc.storage.repository import WorkflowRepository

PAGE_SIZE = 15

RunId = Annotated[str, Field(max_length=ID_MAX_LENGTH, pattern=ID_PATTERN)]


class ArtifactFilters(ListFilters):
    """Filters for the artifacts list, read from the query string."""

    type: ArtifactType | None = None
    run: RunId | None = None


@dataclass(frozen=True)
class ArtifactListItem:
    """One row of the artifacts table."""

    artifact: Artifact
    feature_title: str


ArtifactsPage = Page[ArtifactListItem, ArtifactFilters]

DiffLineKind = Literal["file", "hunk", "added", "removed", "context"]


@dataclass(frozen=True)
class DiffLine:
    """One line of a code diff and its kind, used only to choose a display colour."""

    kind: DiffLineKind
    text: str


def classify_diff_line(line: str) -> DiffLineKind:
    """Kind of a unified-diff line, judged only by its first characters."""
    if line.startswith(("diff --git", "+++", "---", "new file mode", "index ", "deleted file")):
        return "file"
    if line.startswith("@@"):
        return "hunk"
    if line.startswith("+"):
        return "added"
    if line.startswith("-"):
        return "removed"
    return "context"


def diff_lines(content: str) -> tuple[DiffLine, ...]:
    """Split a unified diff into labelled lines. The text of each line is kept as is."""
    return tuple(DiffLine(classify_diff_line(line), line) for line in content.splitlines())


def artifact_author(artifact: Artifact, stages: tuple[StageExecution, ...]) -> AgentRole | None:
    """The agent that produced an artifact: the one running its stage when it was created.

    Prefers the execution of the same stage that finished when the artifact was created
    (the exact attempt); otherwise any execution of that stage. None if nothing matches.
    """
    same_stage = [s for s in stages if s.stage is artifact.stage and s.started_at is not None]
    exact = [s for s in same_stage if s.finished_at == artifact.created_at]
    candidates = exact or same_stage
    return candidates[0].agent_role if candidates else None


@dataclass(frozen=True)
class ArtifactView:
    """Everything the artifact detail page displays."""

    artifact: Artifact
    detail: RunDetail
    author: AgentRole | None

    @property
    def is_diff(self) -> bool:
        return self.artifact.artifact_type is ArtifactType.CODE_DIFF

    @property
    def lines(self) -> tuple[DiffLine, ...]:
        return diff_lines(self.artifact.content)

    @property
    def line_count(self) -> int:
        return len(self.artifact.content.splitlines())

    @property
    def diff_stats(self) -> tuple[int, int]:
        """Number of added and removed lines (diffs only)."""
        kinds = [line.kind for line in self.lines]
        return kinds.count("added"), kinds.count("removed")

    @property
    def siblings(self) -> tuple[Artifact, ...]:
        """The run's other artifacts, in the order they were created."""
        return tuple(a for a in self.detail.artifacts if a.id != self.artifact.id)


def load_artifacts_page(
    repo: WorkflowRepository, filters: ArtifactFilters, *, page_size: int = PAGE_SIZE
) -> ArtifactsPage:
    """One page of artifacts, newest first, with their features' titles."""
    total = repo.count_artifacts(artifact_type=filters.type, run_id=filters.run)
    page = clamp_page(filters.page, total, page_size)
    artifacts = repo.list_artifacts(
        artifact_type=filters.type,
        run_id=filters.run,
        limit=page_size,
        offset=(page - 1) * page_size,
    )
    titles = repo.run_feature_titles(sorted({a.run_id for a in artifacts}))
    items = tuple(ArtifactListItem(a, titles.get(a.run_id, a.run_id)) for a in artifacts)
    return ArtifactsPage(items, total, page, page_size, filters)


def load_artifact_view(repo: WorkflowRepository, artifact_id: str) -> ArtifactView | None:
    """One artifact with its run and feature, or None if the artifact does not exist."""
    artifact = repo.get_artifact(artifact_id)
    if artifact is None:
        return None
    detail = repo.get_run_detail(artifact.run_id)
    if detail is None:  # cannot happen while foreign keys are enforced
        raise RuntimeError(f"artifact {artifact_id} refers to a missing run")
    return ArtifactView(artifact, detail, artifact_author(artifact, detail.stages))
