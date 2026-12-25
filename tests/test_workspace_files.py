"""Security and limit tests for ``ProjectFiles``, the read-only view, and ``ProjectWriter``."""

import os
import stat
import traceback
from collections.abc import Callable, Iterator
from contextlib import ExitStack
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
from agentic_sdlc.workspace.files import ProjectWriter
from workspace_helpers import FILES, make_project, open_descriptors, permissions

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


def raising(error: BaseException) -> Callable[..., Any]:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise error

    return broken


def temporary_files(folder: Path) -> list[Path]:
    return list(folder.rglob(".*"))


class TestWriting:
    @pytest.fixture
    def writer(self, run: RunWorkspace) -> ProjectWriter:
        return ProjectWriter(run.files)

    def test_creates_and_replaces_private_files(
        self, writer: ProjectWriter, run: RunWorkspace, copy: Path
    ) -> None:
        for path, text in (("docs/new.md", "Café\r\n"), ("README.md", "")):
            assert writer.write_text(path, text) == len(text.encode())
            assert run.files.read_text(path) == text
            assert permissions(copy / path) == 0o600
        assert temporary_files(copy) == []

    def test_the_source_project_is_never_changed(
        self, writer: ProjectWriter, tmp_path: Path
    ) -> None:
        writer.write_text("README.md", "changed")
        source = tmp_path / "examples" / "acme-bookstore" / "README.md"
        assert source.read_text() == FILES["README.md"]

    def test_the_size_limit_counts_bytes_and_is_the_reading_limit(
        self, writer: ProjectWriter, run: RunWorkspace
    ) -> None:
        writer.write_text("a.md", "é" * 50)
        assert run.files.read_text("a.md") == "é" * 50
        reason = reason_for(lambda: writer.write_text("a.md", "é" * 50 + "x"))
        assert reason is FileErrorReason.FILE_TOO_LARGE
        assert run.files.read_text("a.md") == "é" * 50

    @pytest.mark.parametrize("text", ["a\0b", "\ud800"])
    def test_content_that_could_not_be_read_back_is_refused(
        self, writer: ProjectWriter, run: RunWorkspace, text: str
    ) -> None:
        reason = reason_for(lambda: writer.write_text("README.md", text))
        assert reason is FileErrorReason.NOT_TEXT
        assert run.files.read_text("README.md") == FILES["README.md"]

    @pytest.mark.parametrize(
        ("path", "reason"),
        [
            (".", FileErrorReason.NOT_REGULAR_FILE),
            ("docs", FileErrorReason.NOT_REGULAR_FILE),
            ("pipe", FileErrorReason.NOT_REGULAR_FILE),
            ("hard.txt", FileErrorReason.NOT_REGULAR_FILE),
            ("missing/a.md", FileErrorReason.NOT_FOUND),
            ("README.md/a.md", FileErrorReason.NOT_FOUND),
            ("link.txt", FileErrorReason.PATH_SYMLINK),
            ("broken-link", FileErrorReason.PATH_SYMLINK),
            ("linked/secret.txt", FileErrorReason.PATH_SYMLINK),
            ("../x.md", FileErrorReason.PATH_OUTSIDE_PROJECT),
            (".env", FileErrorReason.PATH_HIDDEN),
        ],
    )
    def test_targets_that_must_not_be_replaced(
        self, writer: ProjectWriter, copy: Path, outside: Path, path: str, reason: FileErrorReason
    ) -> None:
        os.mkfifo(copy / "pipe")
        os.link(outside / "secret.txt", copy / "hard.txt")
        (copy / "link.txt").symlink_to(outside / "secret.txt")
        (copy / "broken-link").symlink_to(outside / "missing.txt")
        (copy / "linked").symlink_to(outside)
        before = sorted(copy.rglob("*"))
        assert reason_for(lambda: writer.write_text(path, "changed")) is reason
        assert sorted(copy.rglob("*")) == before
        assert (outside / "secret.txt").read_text() == MARKER
        assert not (outside / "missing.txt").exists()

    def test_a_link_swapped_in_after_the_check_is_replaced_not_followed(
        self,
        writer: ProjectWriter,
        copy: Path,
        outside: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        real_rename = os.rename

        def swap_then_rename(*args: Any, **kwargs: Any) -> None:
            (copy / "README.md").unlink()
            (copy / "README.md").symlink_to(outside / "secret.txt")
            real_rename(*args, **kwargs)

        monkeypatch.setattr(os, "rename", swap_then_rename)
        writer.write_text("README.md", "changed")
        assert not (copy / "README.md").is_symlink()
        assert (copy / "README.md").read_text() == "changed"
        assert (outside / "secret.txt").read_text() == MARKER

    @pytest.mark.parametrize("operation", ["fdopen", "rename"])
    def test_a_failure_before_the_rename_keeps_the_original(
        self,
        writer: ProjectWriter,
        run: RunWorkspace,
        copy: Path,
        monkeypatch: pytest.MonkeyPatch,
        operation: str,
    ) -> None:
        with monkeypatch.context() as patch:
            patch.setattr(os, operation, raising(OSError(28, MARKER, MARKER)))
            reason = reason_for(lambda: writer.write_text("README.md", "changed"))
        assert reason is FileErrorReason.IO_ERROR
        assert run.files.read_text("README.md") == FILES["README.md"]
        assert temporary_files(copy) == []

    def test_an_interruption_keeps_the_original_and_leaves_no_temporary_file(
        self, writer: ProjectWriter, copy: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(os, "rename", raising(KeyboardInterrupt()))
        with pytest.raises(KeyboardInterrupt):
            writer.write_text("README.md", "changed")
        assert (copy / "README.md").read_text() == FILES["README.md"]
        assert temporary_files(copy) == []

    def test_a_failed_cleanup_does_not_hide_the_first_error(
        self,
        writer: ProjectWriter,
        run: RunWorkspace,
        copy: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        with monkeypatch.context() as patch:
            patch.setattr(os, "rename", raising(RuntimeError("first")))
            patch.setattr(os, "unlink", raising(OSError("second")))
            with pytest.raises(RuntimeError, match="first"):
                writer.write_text("README.md", "changed")
        # The leftover stays invisible to the tools, and is deleted with the project copy.
        (leftover,) = temporary_files(copy)
        assert leftover.name not in str(run.files.list_files())
        assert run.files.read_text("README.md") == FILES["README.md"]

    def test_a_failed_cleanup_does_not_turn_a_success_into_an_error(
        self, writer: ProjectWriter, run: RunWorkspace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with monkeypatch.context() as patch:
            patch.setattr(os, "unlink", raising(PermissionError()))
            writer.write_text("README.md", "changed")
        assert run.files.read_text("README.md") == "changed"

    def test_stops_when_the_run_ends_and_leaves_no_descriptor_open(self, tmp_path: Path) -> None:
        make_project(tmp_path)
        before = open_descriptors()
        with WorkspaceManager(tmp_path).create_run() as run:
            writer = ProjectWriter(run.files)
            during = open_descriptors()
            writer.write_text("a.md", "text")
            reason_for(lambda: writer.write_text("missing/a.md", "text"))
            assert open_descriptors() == during
        with pytest.raises(WorkspaceClosedError):
            writer.write_text("a.md", "text")
        assert open_descriptors() == before


class TestWriteQuotas:
    """A write is checked against the whole project, with the limits that applied to its copy."""

    ENTRIES = 7  # the helper's three files and their three folders, plus one free place
    BYTES = sum(len(text.encode()) for text in FILES.values())

    @pytest.fixture
    def make_writer(self, tmp_path: Path) -> Iterator[Callable[..., ProjectWriter]]:
        make_project(tmp_path)
        with ExitStack() as runs:  # ends every run that a test starts

            def make(**limits: int) -> ProjectWriter:
                manager = WorkspaceManager(tmp_path, WorkspaceSettings(**limits))
                return ProjectWriter(runs.enter_context(manager.create_run()).files)

            yield make

    def test_the_entry_limit_is_exact_and_replacing_adds_no_entry(
        self, make_writer: Callable[..., ProjectWriter]
    ) -> None:
        writer = make_writer(max_project_entries=self.ENTRIES)
        writer.write_text("one.md", "1")
        for _ in range(5):
            writer.write_text("one.md", "again")
        reason = reason_for(lambda: writer.write_text("two.md", "2"))
        assert reason is FileErrorReason.PROJECT_LIMIT

    def test_the_byte_limit_is_exact_and_counts_the_difference(
        self, make_writer: Callable[..., ProjectWriter]
    ) -> None:
        writer = make_writer(max_project_bytes=self.BYTES + 10)
        writer.write_text("a.md", "x" * 10)
        for _ in range(5):
            writer.write_text("a.md", "y" * 10)
        reason = reason_for(lambda: writer.write_text("a.md", "z" * 11))
        assert reason is FileErrorReason.PROJECT_LIMIT
        assert writer._files.read_text("a.md") == "y" * 10
        writer.write_text("a.md", "")  # shrinking a file frees its bytes
        writer.write_text("docs/b.md", "x" * 10)

    def test_a_folder_that_cannot_be_measured_refuses_the_write(
        self, make_writer: Callable[..., ProjectWriter], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def unreadable(top: str, *, onerror: Callable[[OSError], None], dir_fd: int) -> Any:
            onerror(PermissionError(13, MARKER, MARKER))
            return iter(())

        writer = make_writer()
        monkeypatch.setattr(os, "fwalk", unreadable)
        reason = reason_for(lambda: writer.write_text("a.md", "text"))
        assert reason is FileErrorReason.IO_ERROR
