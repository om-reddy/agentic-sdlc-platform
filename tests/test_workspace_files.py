"""Security and limit tests for ``ProjectFiles``, the read-only view that tools will receive."""

import os
import stat
import traceback
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from agentic_sdlc.workspace import (
    FileErrorReason,
    ProjectFileError,
    ProjectFiles,
    RunWorkspace,
    WorkspaceClosedError,
    WorkspaceManager,
    WorkspaceSettings,
)
from workspace_helpers import FILES, make_project, open_descriptors

MARKER = "SECRET-MARKER-7f3a"


@pytest.fixture
def outside(tmp_path: Path) -> Path:
    """A private file and folder outside the workspace that must never be reached."""
    folder = tmp_path / "outside"
    folder.mkdir()
    (folder / "secret.txt").write_text(MARKER)
    return folder


@pytest.fixture
def run(tmp_path: Path) -> Iterator[RunWorkspace]:
    make_project(tmp_path)
    settings = WorkspaceSettings(max_read_bytes=100, max_listed_files=5)
    with WorkspaceManager(tmp_path, settings).create_run() as run:
        yield run


@pytest.fixture
def copy(run: RunWorkspace, tmp_path: Path) -> Path:
    """The project copy on disk, to plant files in. Tools never see this path."""
    return tmp_path / ".workspaces" / run.run_id / "project"


def reason_for(action: Callable[[], Any]) -> FileErrorReason:
    with pytest.raises(ProjectFileError) as caught:
        action()
    return caught.value.reason


class TestReading:
    @pytest.mark.parametrize("name", FILES)
    def test_every_copied_file_reads_back_exactly(self, run: RunWorkspace, name: str) -> None:
        assert run.files.read_text(name) == FILES[name]

    @pytest.mark.parametrize("path", ["./README.md", "docs/../README.md", "docs//product.md"])
    def test_dots_and_empty_parts_are_harmless_but_parent_parts_are_refused(
        self, run: RunWorkspace, path: str
    ) -> None:
        if ".." in path:
            reason = reason_for(lambda: run.files.read_text(path))
            assert reason is FileErrorReason.PATH_OUTSIDE_PROJECT
        else:
            assert run.files.read_text(path)

    def test_line_endings_are_not_changed(self, run: RunWorkspace, copy: Path) -> None:
        (copy / "crlf.txt").write_bytes(b"a\r\nb\n")
        assert run.files.read_text("crlf.txt") == "a\r\nb\n"

    def test_the_size_limit_is_exact(self, run: RunWorkspace, copy: Path) -> None:
        (copy / "at.txt").write_text("x" * 100)
        (copy / "over.txt").write_text("x" * 101)
        assert len(run.files.read_text("at.txt")) == 100
        reason = reason_for(lambda: run.files.read_text("over.txt"))
        assert reason is FileErrorReason.FILE_TOO_LARGE

    @pytest.mark.parametrize("content", [b"\xff\xfe", b"caf\xe9", b"text\x00more"])
    def test_binary_content_is_refused(self, run: RunWorkspace, copy: Path, content: bytes) -> None:
        (copy / "data.bin").write_bytes(content)
        assert reason_for(lambda: run.files.read_text("data.bin")) is FileErrorReason.NOT_TEXT

    @pytest.mark.parametrize(
        ("path", "reason"),
        [
            ("missing.md", FileErrorReason.NOT_FOUND),
            ("missing/README.md", FileErrorReason.NOT_FOUND),
            ("README.md/inside", FileErrorReason.NOT_FOUND),
            ("docs", FileErrorReason.NOT_REGULAR_FILE),
            (".", FileErrorReason.NOT_REGULAR_FILE),
        ],
    )
    def test_things_that_are_not_readable_files(
        self, run: RunWorkspace, path: str, reason: FileErrorReason
    ) -> None:
        with pytest.raises(ProjectFileError) as caught:
            run.files.read_text(path)
        assert caught.value.reason is reason
        assert not caught.value.is_blocked


class TestBlockedPaths:
    @pytest.mark.parametrize("method", ["read_text", "list_files"])
    @pytest.mark.parametrize(
        ("path", "reason"),
        [
            ("../../.env", FileErrorReason.PATH_OUTSIDE_PROJECT),
            ("..", FileErrorReason.PATH_OUTSIDE_PROJECT),
            ("docs/../../output/requirements.json", FileErrorReason.PATH_OUTSIDE_PROJECT),
            ("/etc/hosts", FileErrorReason.PATH_OUTSIDE_PROJECT),
            ("//etc/hosts", FileErrorReason.PATH_OUTSIDE_PROJECT),
            (".env", FileErrorReason.PATH_HIDDEN),
            ("docs/.git/config", FileErrorReason.PATH_HIDDEN),
            ("...", FileErrorReason.PATH_HIDDEN),
            ("", FileErrorReason.PATH_INVALID),
            ("x" * 501, FileErrorReason.PATH_INVALID),
            ("..\\..\\.env", FileErrorReason.PATH_INVALID),
            ("C:\\Windows", FileErrorReason.PATH_INVALID),
            ("README.md\0.txt", FileErrorReason.PATH_INVALID),
            ("docs/\nproduct.md", FileErrorReason.PATH_INVALID),
            ("docs/\u202egpj.md", FileErrorReason.PATH_INVALID),
            ("docs/\u200bproduct.md", FileErrorReason.PATH_INVALID),
            ("docs/\ud800.md", FileErrorReason.PATH_INVALID),
        ],
    )
    def test_the_path_text_is_refused_before_any_file_is_opened(
        self,
        run: RunWorkspace,
        monkeypatch: pytest.MonkeyPatch,
        method: str,
        path: str,
        reason: FileErrorReason,
    ) -> None:
        def unexpected(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("the disk was touched")

        with monkeypatch.context() as patch:
            patch.setattr(os, "open", unexpected)
            patch.setattr(os, "stat", unexpected)
            patch.setattr(os, "dup", unexpected)
            with pytest.raises(ProjectFileError) as caught:
                getattr(run.files, method)(path)
        assert caught.value.reason is reason
        assert caught.value.is_blocked

    def test_a_path_at_the_length_limit_is_looked_up(self, run: RunWorkspace) -> None:
        path = "a/" * 249 + "bc"
        assert len(path) == 500
        assert reason_for(lambda: run.files.read_text(path)) is FileErrorReason.NOT_FOUND

    def test_symlinks_are_refused_wherever_they_appear(
        self, run: RunWorkspace, copy: Path, outside: Path
    ) -> None:
        (copy / "file-link").symlink_to(outside / "secret.txt")
        (copy / "folder-link").symlink_to(outside)
        (copy / "docs" / "nested-link").symlink_to(outside)
        (copy / "inside-link").symlink_to(copy / "README.md")
        (copy / "broken-link").symlink_to(copy / "nothing")
        for path in (
            "file-link",
            "folder-link/secret.txt",
            "docs/nested-link/secret.txt",
            "inside-link",
            "broken-link",
        ):
            reason = reason_for(lambda path=path: run.files.read_text(path))  # type: ignore[misc]
            assert reason is FileErrorReason.PATH_SYMLINK
        reason = reason_for(lambda: run.files.list_files("folder-link"))
        assert reason is FileErrorReason.PATH_SYMLINK

    def test_a_hard_link_to_an_outside_file_is_refused(
        self, run: RunWorkspace, copy: Path, outside: Path
    ) -> None:
        os.link(outside / "secret.txt", copy / "innocent.txt")
        reason = reason_for(lambda: run.files.read_text("innocent.txt"))
        assert reason is FileErrorReason.NOT_REGULAR_FILE

    def test_a_pipe_is_refused_without_waiting(self, run: RunWorkspace, copy: Path) -> None:
        os.mkfifo(copy / "pipe")
        reason = reason_for(lambda: run.files.read_text("pipe"))
        assert reason is FileErrorReason.NOT_REGULAR_FILE


class TestSwapsBetweenCheckAndOpen:
    """The race that a separate "check, then open by path" would lose (TOCTOU)."""

    @staticmethod
    def swap_after_check(
        monkeypatch: pytest.MonkeyPatch, name: str, swap: Callable[[], None]
    ) -> None:
        """Run ``swap`` right after the given name was checked and before it is opened."""
        real_stat = os.stat

        def stat_then_swap(path: Any, **options: Any) -> os.stat_result:
            result = real_stat(path, **options)
            if path == name and "dir_fd" in options:
                monkeypatch.setattr(os, "stat", real_stat)
                swap()
            return result

        monkeypatch.setattr(os, "stat", stat_then_swap)

    def test_a_folder_swapped_for_a_symlink(
        self, run: RunWorkspace, copy: Path, outside: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def swap() -> None:
            (copy / "docs").rename(copy / "moved")
            (copy / "docs").symlink_to(outside)

        self.swap_after_check(monkeypatch, "docs", swap)
        reason = reason_for(lambda: run.files.read_text("docs/secret.txt"))
        assert reason is FileErrorReason.PATH_SYMLINK

    def test_a_file_swapped_for_a_symlink(
        self, run: RunWorkspace, copy: Path, outside: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def swap() -> None:
            (copy / "README.md").unlink()
            (copy / "README.md").symlink_to(outside / "secret.txt")

        self.swap_after_check(monkeypatch, "README.md", swap)
        reason = reason_for(lambda: run.files.read_text("README.md"))
        assert reason is FileErrorReason.PATH_SYMLINK

    def test_a_file_swapped_for_a_hard_link(
        self, run: RunWorkspace, copy: Path, outside: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def swap() -> None:
            (copy / "README.md").unlink()
            os.link(outside / "secret.txt", copy / "README.md")

        self.swap_after_check(monkeypatch, "README.md", swap)
        reason = reason_for(lambda: run.files.read_text("README.md"))
        assert reason is FileErrorReason.NOT_REGULAR_FILE


class TestListing:
    def test_files_are_listed_recursively_sorted_and_with_sizes(self, run: RunWorkspace) -> None:
        listing = run.files.list_files()
        assert [(file.path, file.size_bytes) for file in listing.files] == [
            (name, len(FILES[name].encode())) for name in sorted(FILES)
        ]
        assert not listing.truncated

    def test_a_subfolder_lists_paths_from_the_project_root(self, run: RunWorkspace) -> None:
        for path in ("src", "./src/", "src/shop"):
            assert [f.path for f in run.files.list_files(path).files] == ["src/shop/cart.py"]

    def test_the_limit_is_exact_and_reported(self, run: RunWorkspace, copy: Path) -> None:
        for name in ("a.txt", "b.txt"):
            (copy / name).touch()
        assert len(run.files.list_files().files) == 5
        assert not run.files.list_files().truncated
        (copy / "z.txt").touch()
        listing = run.files.list_files()
        assert len(listing.files) == 5
        assert listing.truncated
        assert "z.txt" not in [file.path for file in listing.files]

    def test_the_search_stops_at_the_entry_limit(self, tmp_path: Path) -> None:
        make_project(tmp_path)
        settings = WorkspaceSettings(max_project_entries=7)
        with WorkspaceManager(tmp_path, settings).create_run() as run:
            copy = tmp_path / ".workspaces" / run.run_id / "project"
            for number in range(20):
                (copy / f"late-{number}").mkdir()
            assert run.files.list_files().truncated

    def test_links_hidden_and_special_entries_are_left_out(
        self, run: RunWorkspace, copy: Path, outside: Path
    ) -> None:
        (copy / ".env").write_text(MARKER)
        (copy / "link").symlink_to(outside)
        os.link(outside / "secret.txt", copy / "hard.txt")
        os.mkfifo(copy / "pipe")
        assert [file.path for file in run.files.list_files().files] == sorted(FILES)

    def test_a_file_or_missing_folder_cannot_be_listed(self, run: RunWorkspace) -> None:
        for path in ("README.md", "missing"):
            with pytest.raises(ProjectFileError) as caught:
                run.files.list_files(path)
            assert caught.value.reason is FileErrorReason.NOT_FOUND

    def test_an_empty_subfolder_is_an_empty_listing(self, run: RunWorkspace, copy: Path) -> None:
        (copy / "empty").mkdir()
        assert run.files.list_files("empty").files == ()


class TestInterface:
    def test_the_view_offers_only_reading_and_listing(self) -> None:
        public = [name for name in vars(ProjectFiles) if not name.startswith("_")]
        assert sorted(public) == ["list_files", "read_text"]

    def test_it_stops_working_when_the_run_ends(self, tmp_path: Path) -> None:
        make_project(tmp_path)
        with WorkspaceManager(tmp_path).create_run() as run:
            files = run.files
        for action in (files.list_files, lambda: files.read_text("README.md")):
            with pytest.raises(WorkspaceClosedError):
                action()

    def test_no_descriptor_is_left_open_after_errors(
        self, run: RunWorkspace, copy: Path, outside: Path
    ) -> None:
        (copy / "docs" / "link").symlink_to(outside)
        os.mkfifo(copy / "docs" / "pipe")
        before = open_descriptors()
        for path in ("docs/link/x", "docs/link", "docs/pipe", "docs/missing", "missing/x", "../x"):
            with pytest.raises(ProjectFileError):
                run.files.read_text(path)
        run.files.list_files()
        assert open_descriptors() == before


class TestSafeErrors:
    def test_errors_never_repeat_paths_contents_or_system_text(
        self, run: RunWorkspace, copy: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (copy / MARKER).write_bytes(MARKER.encode() + b"\xff")
        (copy / f"{MARKER}-link").symlink_to(copy / MARKER)
        errors = []
        for path in (MARKER, f"{MARKER}-link", f"../{MARKER}", f".{MARKER}", f"{MARKER}/x"):
            with pytest.raises(ProjectFileError) as caught:
                run.files.read_text(path)
            errors.append(caught.value)

        def broken(*args: Any, **kwargs: Any) -> Any:
            raise PermissionError(13, MARKER, MARKER)

        monkeypatch.setattr(os, "stat", broken)
        with pytest.raises(ProjectFileError) as caught:
            run.files.read_text("README.md")
        assert caught.value.reason is FileErrorReason.IO_ERROR
        errors.append(caught.value)
        for error in errors:
            assert MARKER not in str(error) + repr(error)
            # Without source lines, because this test's own code contains the marker's name.
            text = "".join(traceback.format_exception_only(error))
            assert MARKER not in text
            assert error.__cause__ is None
            assert error.__suppress_context__ or error.__context__ is None

    def test_every_reason_has_a_message(self) -> None:
        assert all(str(ProjectFileError(reason)) for reason in FileErrorReason)

    def test_unreadable_files_are_reported_safely(self, run: RunWorkspace, copy: Path) -> None:
        if os.geteuid() == 0:
            pytest.skip("the administrator can read every file")
        (copy / "README.md").chmod(stat.S_IWUSR)
        reason = reason_for(lambda: run.files.read_text("README.md"))
        assert reason is FileErrorReason.IO_ERROR
