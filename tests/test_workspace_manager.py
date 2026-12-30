"""Lifecycle, copying, saving and retention tests for workspaces (ADR-0009, sections 6 and 9)."""

import os
import shutil
import sys
import traceback
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from agentic_sdlc.domain.requirements import Requirements
from agentic_sdlc.workspace import (
    CleanupReport,
    FileErrorReason,
    OutputSaveError,
    ProjectFileError,
    WorkspaceClosedError,
    WorkspaceExistsError,
    WorkspaceManager,
    WorkspaceRemovalError,
    WorkspaceSettings,
    WorkspaceSetupError,
    locate_project_root,
)
from workspace_helpers import FILES, make_project, open_descriptors, permissions, run_folders

MARKER = "SECRET-MARKER-7f3a"
DAY = 24 * 60 * 60
NOW = 2_000_000_000.0
OLD_RUN = "a" * 32
NEW_RUN = "b" * 32

needs_file_permissions = pytest.mark.skipif(
    os.geteuid() == 0, reason="the administrator ignores file permissions"
)


class Note(BaseModel):
    text: str


@pytest.fixture
def sample(tmp_path: Path) -> Path:
    return make_project(tmp_path)


@pytest.fixture
def manager(tmp_path: Path, sample: Path) -> WorkspaceManager:
    return WorkspaceManager(tmp_path, clock=lambda: NOW)


def fail_with(error: BaseException) -> Callable[..., Any]:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise error

    return fail


class TestLifecycle:
    def test_a_run_is_a_private_copy_and_the_source_is_unchanged(
        self, tmp_path: Path, sample: Path, manager: WorkspaceManager
    ) -> None:
        before = {p: (p.lstat().st_mtime_ns, p.lstat().st_ino) for p in sample.rglob("*")}
        with manager.create_run() as run:
            folder = tmp_path / ".workspaces" / run.run_id
            assert {p.name for p in folder.iterdir()} == {"project", "output"}
            for path in (folder.parent, folder, *folder.rglob("*")):
                assert permissions(path) == (0o700 if path.is_dir() else 0o600)
            for name in FILES:
                assert (folder / "project" / name).read_bytes() == (sample / name).read_bytes()
                assert not (folder / "project" / name).samefile(sample / name)
        assert {p: (p.lstat().st_mtime_ns, p.lstat().st_ino) for p in sample.rglob("*")} == before

    def test_two_runs_have_different_ids_and_do_not_share_files(
        self, tmp_path: Path, manager: WorkspaceManager
    ) -> None:
        with manager.create_run() as first, manager.create_run() as second:
            assert first.run_id != second.run_id
            assert len(first.run_id) == 32
            (tmp_path / ".workspaces" / first.run_id / "project" / "README.md").write_text("new")
            assert first.files.read_text("README.md") == "new"
            assert second.files.read_text("README.md") == FILES["README.md"]

    def test_nothing_is_kept_when_nothing_was_saved(
        self, tmp_path: Path, manager: WorkspaceManager
    ) -> None:
        with manager.create_run() as run:
            pass
        assert run_folders(tmp_path) == []
        assert not run.cleanup_failed

    def test_only_the_result_is_kept_after_saving(
        self, tmp_path: Path, manager: WorkspaceManager
    ) -> None:
        with manager.create_run() as run:
            saved = run.save_requirements(Note(text="done"))
        (folder,) = run_folders(tmp_path)
        assert [p.relative_to(folder).as_posix() for p in sorted(folder.rglob("*"))] == [
            "output",
            "output/requirements.json",
        ]
        assert saved.path.samefile(folder / "output" / "requirements.json")
        assert not run.cleanup_failed

    @pytest.mark.parametrize("error", [ValueError("x"), KeyboardInterrupt(), SystemExit(1)])
    @pytest.mark.parametrize("save_first", [False, True])
    def test_failures_and_interruptions_clean_up_and_keep_only_a_saved_result(
        self,
        tmp_path: Path,
        manager: WorkspaceManager,
        error: BaseException,
        save_first: bool,
    ) -> None:
        with pytest.raises(type(error)) as caught, manager.create_run() as run:
            if save_first:
                run.save_requirements(Note(text="done"))
            raise error
        assert caught.value is error
        assert len(run_folders(tmp_path)) == (1 if save_first else 0)
        assert list(tmp_path.glob(".workspaces/*/project")) == []

    def test_system_errors_from_the_callers_code_are_not_disguised(
        self, manager: WorkspaceManager
    ) -> None:
        error = OSError("from the caller")
        with pytest.raises(OSError) as caught, manager.create_run():
            raise error
        assert caught.value is error

    @pytest.mark.parametrize("save_first", [False, True])
    def test_a_failed_cleanup_never_replaces_the_original_error(
        self, manager: WorkspaceManager, monkeypatch: pytest.MonkeyPatch, save_first: bool
    ) -> None:
        original = ValueError("the real problem")
        with pytest.raises(ValueError) as caught, manager.create_run() as run:
            if save_first:
                run.save_requirements(Note(text="done"))
            with_failure = fail_with(PermissionError(13, "denied"))
            with_failure.avoids_symlink_attacks = True  # type: ignore[attr-defined]
            monkeypatch.setattr(shutil, "rmtree", with_failure)
            raise original
        assert caught.value is original
        assert run.cleanup_failed

    @needs_file_permissions
    def test_a_result_is_kept_if_it_is_unclear_whether_it_was_saved(
        self, tmp_path: Path, manager: WorkspaceManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with manager.create_run() as run:
            run.save_requirements(Note(text="done"))
            (tmp_path / ".workspaces" / run.run_id / "output").chmod(0)
        (folder,) = run_folders(tmp_path)
        (folder / "output").chmod(0o700)
        assert run.cleanup_failed
        assert (folder / "output" / "requirements.json").is_file()

    def test_a_closed_run_refuses_to_save(self, tmp_path: Path, manager: WorkspaceManager) -> None:
        with manager.create_run() as run:
            pass
        with pytest.raises(WorkspaceClosedError):
            run.save_requirements(Note(text="late"))
        assert run_folders(tmp_path) == []

    def test_no_descriptor_is_left_open(self, manager: WorkspaceManager) -> None:
        before = open_descriptors()
        with manager.create_run() as run:
            run.save_requirements(Note(text="done"))
        with pytest.raises(ValueError), manager.create_run():
            raise ValueError
        manager.remove_expired()
        assert open_descriptors() == before


class TestPreparation:
    @pytest.mark.parametrize("error", [OSError(28, MARKER, MARKER), KeyboardInterrupt()])
    @pytest.mark.parametrize("allowed_calls", range(1, 6))
    def test_a_partly_created_run_is_removed(
        self,
        tmp_path: Path,
        manager: WorkspaceManager,
        monkeypatch: pytest.MonkeyPatch,
        error: BaseException,
        allowed_calls: int,
    ) -> None:
        """Fail at each folder in turn: project, output, docs, src and src/shop."""
        real_mkdir = os.mkdir
        calls = 0

        def limited_mkdir(*args: Any, **kwargs: Any) -> None:
            nonlocal calls
            calls += 1
            if calls > allowed_calls + 1:  # .workspaces and the run's own folder come first
                raise error
            real_mkdir(*args, **kwargs)

        monkeypatch.setattr(os, "mkdir", limited_mkdir)
        before = open_descriptors()
        expected = WorkspaceSetupError if isinstance(error, OSError) else KeyboardInterrupt
        with pytest.raises(expected) as caught, manager.create_run():
            pytest.fail("the run must not start")
        assert calls == allowed_calls + 2
        assert run_folders(tmp_path) == []
        assert open_descriptors() == before
        assert MARKER not in "".join(traceback.format_exception_only(caught.value))

    def test_a_full_disk_while_copying_removes_the_run(
        self, tmp_path: Path, manager: WorkspaceManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_fdopen = os.fdopen

        def full_disk(fd: int, mode: str) -> Any:
            file = real_fdopen(fd, mode)
            if mode == "wb":
                file.close()
                raise OSError(28, MARKER)
            return file

        monkeypatch.setattr(os, "fdopen", full_disk)
        with pytest.raises(WorkspaceSetupError), manager.create_run():
            pytest.fail("the run must not start")
        assert run_folders(tmp_path) == []

    def test_an_id_that_is_already_taken_is_not_reused_or_deleted(
        self, tmp_path: Path, manager: WorkspaceManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("secrets.token_hex", lambda size: OLD_RUN)
        existing = tmp_path / ".workspaces" / OLD_RUN / "output"
        existing.mkdir(parents=True)
        (tmp_path / ".workspaces").chmod(0o700)
        with pytest.raises(WorkspaceSetupError), manager.create_run():
            pytest.fail("the run must not start")
        assert existing.is_dir()

    def test_a_missing_sample_project_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(WorkspaceSetupError), WorkspaceManager(tmp_path).create_run():
            pytest.fail("the run must not start")
        assert run_folders(tmp_path) == []

    @pytest.mark.parametrize("mode", [0o755, 0o750, 0o770, 0o701])
    def test_a_shared_workspaces_folder_is_refused(
        self, tmp_path: Path, manager: WorkspaceManager, mode: int
    ) -> None:
        (tmp_path / ".workspaces").mkdir()
        (tmp_path / ".workspaces").chmod(mode)
        with pytest.raises(WorkspaceSetupError, match="permissions 700"), manager.create_run():
            pytest.fail("the run must not start")
        with pytest.raises(WorkspaceSetupError, match="permissions 700"):
            manager.remove_expired()

    def test_a_workspaces_folder_of_another_user_is_refused(
        self, manager: WorkspaceManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(os, "geteuid", lambda: 987_654)
        with pytest.raises(WorkspaceSetupError, match="belong to you"), manager.create_run():
            pytest.fail("the run must not start")

    @pytest.mark.parametrize("link", [".workspaces", "examples", "examples/acme-bookstore"])
    def test_symlinked_locations_are_refused(self, tmp_path: Path, sample: Path, link: str) -> None:
        target = tmp_path / "elsewhere"
        path = tmp_path / link
        if path.exists():
            path.rename(target)
        else:
            target.mkdir(mode=0o700)
        path.symlink_to(target)
        with pytest.raises(WorkspaceSetupError), WorkspaceManager(tmp_path).create_run():
            pytest.fail("the run must not start")
        assert run_folders(tmp_path) == []


INVALID_IDS = [
    "", "a" * 31, "a" * 33, "A" * 32, "g" * 32, "a" * 32 + "\n", "../" + "a" * 29, "/" + "a" * 31,
    ".", "..", "a" * 31 + "\x00", "\u0661" * 32,
]  # fmt: skip


class TestChosenId:
    """A workflow saves the ID first, so that it can remove the folder even after a crash."""

    unfinished: Any = None

    def crash(self, root: Path, manager: WorkspaceManager, run_id: str) -> Path:
        """Leave a folder behind, as a killed process does: closing never happens."""
        run = manager.create_run(run_id)
        run.__enter__()
        self.unfinished = run  # otherwise Python would close it now
        return root / ".workspaces" / run_id

    @pytest.fixture(autouse=True)
    def _close_unfinished(self) -> Iterator[None]:
        self.unfinished = None
        yield
        if self.unfinished is not None:
            self.unfinished.__exit__(None, None, None)

    def test_the_folder_has_the_id_and_nothing_is_left(
        self, tmp_path: Path, manager: WorkspaceManager
    ) -> None:
        with manager.create_run(OLD_RUN) as run:
            (folder,) = run_folders(tmp_path)
            assert (run.run_id, folder.name) == (OLD_RUN, OLD_RUN)
            assert {p.name for p in folder.iterdir()} == {"project", "output", ".owner"}
            assert permissions(folder / ".owner") == 0o600
            assert ".owner" not in str(run.files.list_files())  # it is outside of the project
        assert (run.cleanup_failed, run_folders(tmp_path)) == (False, [])
        manager.remove_run(OLD_RUN)  # missing is fine

    @pytest.mark.parametrize("run_id", INVALID_IDS, ids=repr)
    def test_an_invalid_id_is_refused_before_anything_is_touched(
        self, tmp_path: Path, manager: WorkspaceManager, run_id: str
    ) -> None:
        with pytest.raises(ValueError, match="32 lowercase") as caught, manager.create_run(run_id):
            pytest.fail("the run must not start")
        assert str(caught.value) == "a run ID must have 32 lowercase hexadecimal digits"
        with pytest.raises(ValueError, match="32 lowercase"):
            manager.remove_run(run_id)
        assert not (tmp_path / ".workspaces").exists()

    @pytest.mark.parametrize("kind", ["folder", "own", "file", "link"])
    def test_an_existing_entry_is_refused_and_left_alone(
        self, tmp_path: Path, manager: WorkspaceManager, kind: str
    ) -> None:
        outside = tmp_path / "outside"
        outside.mkdir()
        entry = tmp_path / ".workspaces" / OLD_RUN
        if kind == "own":
            self.crash(tmp_path, manager, OLD_RUN)
        else:
            entry.parent.mkdir(mode=0o700)
        if kind == "folder":
            (entry / "keep").mkdir(parents=True)
        elif kind == "file":
            entry.write_text("keep")
        elif kind == "link":
            entry.symlink_to(outside)
        before = sorted((p, p.lstat().st_ino) for p in entry.parent.rglob("*"))
        with pytest.raises(WorkspaceExistsError), manager.create_run(OLD_RUN):
            pytest.fail("the run must not start")
        assert sorted((p, p.lstat().st_ino) for p in entry.parent.rglob("*")) == before

    def test_another_process_can_remove_what_a_crash_left(
        self, tmp_path: Path, manager: WorkspaceManager
    ) -> None:
        folder = self.crash(tmp_path, manager, OLD_RUN)
        with manager.create_run() as other:
            WorkspaceManager(tmp_path).remove_run(OLD_RUN)
            assert not folder.exists()
            assert [f.name for f in run_folders(tmp_path)] == [other.run_id]

    def test_nothing_to_remove_creates_nothing(
        self, tmp_path: Path, manager: WorkspaceManager
    ) -> None:
        manager.remove_run(OLD_RUN)
        assert run_folders(tmp_path) == []

    @pytest.mark.parametrize(
        "change",
        ["no owner file", "another owner", "longer", "empty", "owner is a link", "hard link"]
        + ["owner is a folder", "pipe"],
    )
    def test_a_folder_without_proof_is_never_removed(
        self, tmp_path: Path, manager: WorkspaceManager, change: str
    ) -> None:
        folder = self.crash(tmp_path, manager, OLD_RUN)
        owner = folder / ".owner"
        real = tmp_path / "real-owner"
        real.write_text(OLD_RUN)
        owner.unlink()
        if change == "another owner":
            owner.write_text(NEW_RUN)
        elif change == "longer":
            owner.write_text(OLD_RUN + "x")
        elif change == "empty":
            owner.write_text("")
        elif change == "owner is a link":
            owner.symlink_to(real)
        elif change == "hard link":
            owner.hardlink_to(real)
        elif change == "owner is a folder":
            owner.mkdir()
        elif change == "pipe":
            os.mkfifo(owner)
        before = open_descriptors()
        with pytest.raises(WorkspaceRemovalError) as caught:
            manager.remove_run(OLD_RUN)
        assert str(tmp_path) not in "".join(traceback.format_exception(caught.value)[-1:])
        assert (folder / "project" / "README.md").is_file()
        assert open_descriptors() == before

    @pytest.mark.parametrize("kind", ["link", "file", "folder of an ask run", "renamed run"])
    def test_a_replaced_folder_is_never_removed(
        self, tmp_path: Path, manager: WorkspaceManager, kind: str
    ) -> None:
        entry = self.crash(tmp_path, manager, OLD_RUN)
        moved = tmp_path / "moved"
        entry.rename(moved)
        if kind == "link":  # to a folder that does have the right owner file
            entry.symlink_to(moved)
        elif kind == "file":
            entry.write_text("keep")
        elif kind == "folder of an ask run":
            shutil.copytree(moved, entry)
            (entry / ".owner").unlink()
        else:
            shutil.copytree(moved, entry)
            (entry / ".owner").write_text(NEW_RUN)
        with pytest.raises(WorkspaceRemovalError):
            manager.remove_run(OLD_RUN)
        assert entry.is_symlink() or entry.exists()
        assert (moved / "project" / "README.md").is_file()

    @pytest.mark.parametrize("chosen", [None, OLD_RUN], ids=["random", "chosen"])
    def test_a_folder_that_took_the_place_of_the_open_run_is_left_alone(
        self, tmp_path: Path, manager: WorkspaceManager, chosen: str | None
    ) -> None:
        with manager.create_run(chosen) as run:
            entry = tmp_path / ".workspaces" / run.run_id
            entry.rename(tmp_path / "moved")
            shutil.copytree(tmp_path / "moved", entry)
        assert run.cleanup_failed
        assert (entry / "project" / "README.md").is_file()

    def test_a_folder_of_another_user_is_never_removed(
        self, tmp_path: Path, manager: WorkspaceManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        folder = self.crash(tmp_path, manager, OLD_RUN)
        real_fstat = os.fstat

        def fstat(fd: int) -> Any:
            status = real_fstat(fd)
            if status.st_ino != folder.stat().st_ino:
                return status
            return os.stat_result([*status[:4], status.st_uid + 1, *status[5:10]])

        monkeypatch.setattr(os, "fstat", fstat)
        with pytest.raises(WorkspaceRemovalError):
            manager.remove_run(OLD_RUN)
        assert folder.is_dir()

    @needs_file_permissions
    def test_an_incomplete_removal_is_an_error(
        self, tmp_path: Path, manager: WorkspaceManager
    ) -> None:
        folder = self.crash(tmp_path, manager, OLD_RUN)
        (folder / "project").chmod(0o500)
        with pytest.raises(WorkspaceRemovalError):
            manager.remove_run(OLD_RUN)
        (folder / "project").chmod(0o700)

    def test_a_saved_result_is_kept(self, tmp_path: Path, manager: WorkspaceManager) -> None:
        with manager.create_run(OLD_RUN) as run:
            saved = run.save_requirements(Note(text="kept"))
        manager.remove_run(OLD_RUN)
        assert saved.path.is_file()

    def test_an_unsafe_workspaces_folder_is_refused(
        self, tmp_path: Path, manager: WorkspaceManager
    ) -> None:
        folder = self.crash(tmp_path, manager, OLD_RUN)
        folder.parent.chmod(0o755)
        with pytest.raises(WorkspaceSetupError):
            manager.remove_run(OLD_RUN)
        assert folder.is_dir()
        folder.parent.chmod(0o700)

    @pytest.mark.parametrize("error", [OSError(28, MARKER), KeyboardInterrupt()], ids=type)
    def test_a_run_whose_owner_cannot_be_recorded_is_removed(
        self,
        tmp_path: Path,
        manager: WorkspaceManager,
        monkeypatch: pytest.MonkeyPatch,
        error: BaseException,
    ) -> None:
        monkeypatch.setattr("agentic_sdlc.workspace.manager._write_owner", fail_with(error))
        expected = WorkspaceSetupError if isinstance(error, OSError) else KeyboardInterrupt
        with pytest.raises(expected), manager.create_run(OLD_RUN):
            pytest.fail("the run must not start")
        assert run_folders(tmp_path) == []


class TestPlatform:
    def test_unsupported_systems_are_refused_before_anything_is_created(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sys, "platform", "win32")
        with pytest.raises(WorkspaceSetupError, match="macOS or Linux"):
            WorkspaceManager(tmp_path)
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize("flag", ["O_NOFOLLOW", "O_DIRECTORY", "O_NONBLOCK"])
    def test_a_missing_flag_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str
    ) -> None:
        monkeypatch.delattr(os, flag)
        with pytest.raises(WorkspaceSetupError, match="macOS or Linux"):
            WorkspaceManager(tmp_path)

    def test_missing_folder_relative_operations_are_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(os, "supports_dir_fd", os.supports_dir_fd - {os.open})
        with pytest.raises(WorkspaceSetupError, match="macOS or Linux"):
            WorkspaceManager(tmp_path)


class TestCopying:
    def test_hidden_names_and_python_caches_are_skipped_without_being_touched(
        self, tmp_path: Path, sample: Path, manager: WorkspaceManager
    ) -> None:
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "secret.txt").write_text(MARKER)
        (sample / ".env").write_text(MARKER)
        (sample / ".link").symlink_to(outside)
        (sample / ".broken").symlink_to(outside / "missing")
        os.mkfifo(sample / ".pipe")
        os.link(outside / "secret.txt", sample / ".hard")
        (sample / ".git").mkdir()
        (sample / ".git" / "link").symlink_to(outside)
        (sample / "src" / "__pycache__").symlink_to(outside)
        with manager.create_run() as run:
            project = tmp_path / ".workspaces" / run.run_id / "project"
            copied = [p.relative_to(project).as_posix() for p in project.rglob("*") if p.is_file()]
        assert sorted(copied) == sorted(FILES)

    def test_links_and_special_files_stop_the_copy(self, tmp_path: Path, sample: Path) -> None:
        outside = tmp_path / "secret.txt"
        outside.write_text(MARKER)
        planted = sample / "docs" / "planted"
        for plant in (
            lambda: planted.symlink_to(outside),
            lambda: planted.symlink_to(sample / "src"),
            lambda: planted.symlink_to("missing"),
            lambda: os.link(outside, planted),
            lambda: os.mkfifo(planted),
        ):
            plant()
            with (
                pytest.raises(WorkspaceSetupError, match="link or another unsupported"),
                WorkspaceManager(tmp_path).create_run(),
            ):
                pytest.fail("the run must not start")
            planted.unlink()
            assert run_folders(tmp_path) == []

    def test_a_file_swapped_for_a_symlink_during_the_copy_is_refused(
        self, tmp_path: Path, sample: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        outside = tmp_path / "secret.txt"
        outside.write_text(MARKER)
        real_stat = os.stat

        def stat_then_swap(path: Any, **options: Any) -> os.stat_result:
            result = real_stat(path, **options)
            if path == "README.md" and not (sample / "README.md").is_symlink():
                (sample / "README.md").unlink()
                (sample / "README.md").symlink_to(outside)
            return result

        monkeypatch.setattr(os, "stat", stat_then_swap)
        with pytest.raises(WorkspaceSetupError), WorkspaceManager(tmp_path).create_run():
            pytest.fail("the run must not start")

    def test_the_entry_limit_counts_files_folders_and_skipped_names(
        self, tmp_path: Path, sample: Path
    ) -> None:
        # README.md, docs, docs/product.md, src, src/shop and src/shop/cart.py
        exact = WorkspaceManager(tmp_path, WorkspaceSettings(max_project_entries=6))
        with exact.create_run():
            pass
        for name in ("empty-folder", ".hidden"):
            (sample / name).mkdir()
            with pytest.raises(WorkspaceSetupError, match="too many files"), exact.create_run():
                pytest.fail("the run must not start")
            (sample / name).rmdir()
        assert run_folders(tmp_path) == []

    def test_the_size_limit_is_exact(self, tmp_path: Path, sample: Path) -> None:
        total = sum(len(text.encode()) for text in FILES.values())
        with WorkspaceManager(
            tmp_path, WorkspaceSettings(max_project_bytes=total)
        ).create_run() as run:
            assert run.files.read_text("README.md")
        smaller = WorkspaceManager(tmp_path, WorkspaceSettings(max_project_bytes=total - 1))
        with pytest.raises(WorkspaceSetupError, match="too large"), smaller.create_run():
            pytest.fail("the run must not start")

    def test_the_size_limit_uses_bytes_read_not_the_reported_size(
        self, tmp_path: Path, sample: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The file grows after it was checked and opened, but before it is read.
        real_fdopen = os.fdopen

        def grow(fd: int, mode: str) -> Any:
            if mode == "rb":
                (sample / "README.md").write_text("x" * 5_000)
            return real_fdopen(fd, mode)

        monkeypatch.setattr(os, "fdopen", grow)
        manager = WorkspaceManager(tmp_path, WorkspaceSettings(max_project_bytes=1_000))
        with pytest.raises(WorkspaceSetupError, match="too large"), manager.create_run():
            pytest.fail("the run must not start")

    def test_the_depth_limit_is_exact(self, tmp_path: Path, sample: Path) -> None:
        deepest = sample.joinpath(*["d"] * 20)
        deepest.mkdir(parents=True)
        with WorkspaceManager(tmp_path).create_run():
            pass
        (deepest / "d").mkdir()
        with (
            pytest.raises(WorkspaceSetupError, match="nested"),
            WorkspaceManager(tmp_path).create_run(),
        ):
            pytest.fail("the run must not start")

    def test_an_empty_project_is_refused(self, tmp_path: Path) -> None:
        (tmp_path / "examples" / "acme-bookstore" / "docs").mkdir(parents=True)
        with (
            pytest.raises(WorkspaceSetupError, match="no files"),
            WorkspaceManager(tmp_path).create_run(),
        ):
            pytest.fail("the run must not start")

    def test_names_that_tools_could_not_use_are_refused(self, tmp_path: Path, sample: Path) -> None:
        (sample / "line\nbreak.md").touch()
        with (
            pytest.raises(WorkspaceSetupError, match="file name"),
            WorkspaceManager(tmp_path).create_run(),
        ):
            pytest.fail("the run must not start")

    def test_the_real_sample_project_fits_the_default_limits(self, tmp_path: Path) -> None:
        source = locate_project_root() / "examples" / "acme-bookstore"
        shutil.copytree(source, tmp_path / "examples" / "acme-bookstore")
        with WorkspaceManager(tmp_path).create_run() as run:
            listing = run.files.list_files()
            assert not listing.truncated
            assert len(listing.files) == 11
            assert all(run.files.read_text(file.path) is not None for file in listing.files)


class TestSaving:
    def test_requirements_survive_a_round_trip(self, manager: WorkspaceManager) -> None:
        requirements = Requirements.model_validate_json(
            """{
              "summary": "Let customers save books \u2014 caf\u00e9 edition.",
              "assumptions": [{"label": "A1", "text": "Only signed-in customers save books."}],
              "user_stories": [],
              "open_questions": ["What happens when a saved book is discontinued?"]
            }"""
        )
        with manager.create_run() as run:
            saved = run.save_requirements(requirements)
        assert saved.flushed
        assert permissions(saved.path) == 0o600
        text = saved.path.read_text(encoding="utf-8")
        assert text.endswith("}\n")
        assert Requirements.model_validate_json(text) == requirements

    def test_only_one_save_can_succeed(self, manager: WorkspaceManager) -> None:
        with manager.create_run() as run:
            saved = run.save_requirements(Note(text="first"))
            with pytest.raises(OutputSaveError, match="already saved"):
                run.save_requirements(Note(text="second"))
        assert "first" in saved.path.read_text()

    @pytest.mark.parametrize("operation", ["open", "write", "flush", "rename"])
    def test_a_failure_before_the_commit_point_leaves_nothing_and_can_be_retried(
        self,
        tmp_path: Path,
        manager: WorkspaceManager,
        monkeypatch: pytest.MonkeyPatch,
        operation: str,
    ) -> None:
        error = OSError(28, MARKER, MARKER)
        with manager.create_run() as run:
            output = tmp_path / ".workspaces" / run.run_id / "output"
            with monkeypatch.context() as patch:
                if operation == "write":
                    real_fdopen = os.fdopen

                    def broken_file(fd: int, mode: str) -> Any:
                        file = real_fdopen(fd, mode, buffering=0)
                        os.write(fd, b'{"partial":')
                        file.close()
                        raise error

                    patch.setattr(os, "fdopen", broken_file)
                else:
                    name = {"open": "open", "flush": "fsync", "rename": "rename"}[operation]
                    patch.setattr(os, name, fail_with(error))
                with pytest.raises(OutputSaveError) as caught:
                    run.save_requirements(Note(text=MARKER))
            assert list(output.iterdir()) == []
            assert MARKER not in "".join(traceback.format_exception_only(caught.value))
            assert caught.value.__suppress_context__
            assert run.save_requirements(Note(text="retry")).flushed

    def test_a_failed_folder_flush_after_the_commit_point_is_still_a_saved_result(
        self, tmp_path: Path, manager: WorkspaceManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_fsync = os.fsync
        flushed: list[int] = []

        def second_fails(fd: int) -> None:
            flushed.append(fd)
            if len(flushed) == 2:
                raise OSError(5, MARKER)
            real_fsync(fd)

        monkeypatch.setattr(os, "fsync", second_fails)
        with manager.create_run() as run:
            saved = run.save_requirements(Note(text="done"))
        assert len(flushed) == 2
        assert not saved.flushed
        assert Note.model_validate_json(saved.path.read_text()) == Note(text="done")

    @pytest.mark.parametrize(("interrupted_flush", "kept"), [(1, 0), (2, 1)])
    def test_an_interruption_keeps_the_result_only_after_the_commit_point(
        self,
        tmp_path: Path,
        manager: WorkspaceManager,
        monkeypatch: pytest.MonkeyPatch,
        interrupted_flush: int,
        kept: int,
    ) -> None:
        calls = 0

        def interrupt(fd: int) -> None:
            nonlocal calls
            calls += 1
            if calls == interrupted_flush:
                raise KeyboardInterrupt

        monkeypatch.setattr(os, "fsync", interrupt)
        with pytest.raises(KeyboardInterrupt), manager.create_run() as run:
            run.save_requirements(Note(text="done"))
        assert len(run_folders(tmp_path)) == kept
        results = list(tmp_path.glob(".workspaces/*/output/*"))
        assert [path.name for path in results] == ["requirements.json"] * kept

    def test_a_model_that_cannot_be_written_is_a_safe_error(
        self, manager: WorkspaceManager
    ) -> None:
        with manager.create_run() as run:
            with pytest.raises(OutputSaveError) as caught:
                run.save_requirements(Note(text=f"{MARKER}\ud800"))
            assert MARKER not in "".join(traceback.format_exception_only(caught.value))

    def test_the_caller_must_enforce_the_right_model(self, manager: WorkspaceManager) -> None:
        # Documents a limit of the boundary: any Pydantic model is accepted, even an invalid one.
        invalid = Requirements.model_construct(
            summary="", assumptions=(), user_stories=(), open_questions=()
        )
        with manager.create_run() as run:
            saved = run.save_requirements(invalid)
        with pytest.raises(ValidationError):
            Requirements.model_validate_json(saved.path.read_text())


class TestRetention:
    @staticmethod
    def add_run(root: Path, name: str, age_seconds: float) -> Path:
        folder = root / ".workspaces" / name
        (folder / "output").mkdir(parents=True)
        (root / ".workspaces").chmod(0o700)
        (folder / "output" / "requirements.json").write_text("{}")
        os.utime(folder, (NOW - age_seconds, NOW - age_seconds))
        return folder

    def test_nothing_to_clean_creates_nothing(
        self, tmp_path: Path, manager: WorkspaceManager
    ) -> None:
        assert manager.remove_expired() == CleanupReport(removed=0, skipped=0, failed=0)
        assert not (tmp_path / ".workspaces").exists()

    def test_the_retention_period_is_exact(self, tmp_path: Path, manager: WorkspaceManager) -> None:
        at_limit = self.add_run(tmp_path, NEW_RUN, 30 * DAY)
        expired = self.add_run(tmp_path, OLD_RUN, 30 * DAY + 1)
        assert manager.remove_expired() == CleanupReport(removed=1, skipped=0, failed=0)
        assert at_limit.exists()
        assert not expired.exists()

    def test_age_counts_from_the_end_of_the_run(
        self, tmp_path: Path, manager: WorkspaceManager
    ) -> None:
        with manager.create_run() as run:
            run.save_requirements(Note(text="done"))
            os.utime(tmp_path / ".workspaces" / run.run_id, (1, 1))
        (folder,) = run_folders(tmp_path)
        assert folder.stat().st_mtime > 1

    def test_only_real_folders_with_a_run_id_are_removed(
        self, tmp_path: Path, manager: WorkspaceManager
    ) -> None:
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "keep.txt").write_text("keep")
        os.utime(outside, (1, 1))
        self.add_run(tmp_path, "notes", 90 * DAY)
        self.add_run(tmp_path, "C" * 32, 90 * DAY)
        self.add_run(tmp_path, "a" * 33, 90 * DAY)
        workspaces = tmp_path / ".workspaces"
        (workspaces / OLD_RUN).symlink_to(outside)
        (workspaces / NEW_RUN).write_text("a file")
        os.utime(workspaces / NEW_RUN, (1, 1))
        before = run_folders(tmp_path)
        assert manager.remove_expired() == CleanupReport(removed=0, skipped=5, failed=0)
        assert run_folders(tmp_path) == before
        assert (outside / "keep.txt").read_text() == "keep"

    def test_links_inside_an_expired_run_are_removed_but_not_followed(
        self, tmp_path: Path, manager: WorkspaceManager
    ) -> None:
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "keep.txt").write_text("keep")
        folder = self.add_run(tmp_path, OLD_RUN, 0)
        (folder / "link").symlink_to(outside)
        os.utime(folder, (1, 1))
        assert manager.remove_expired().removed == 1
        assert (outside / "keep.txt").read_text() == "keep"

    def test_a_run_swapped_for_a_link_before_deletion_is_not_followed(
        self, tmp_path: Path, manager: WorkspaceManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "keep.txt").write_text("keep")
        folder = self.add_run(tmp_path, OLD_RUN, 90 * DAY)
        real_rmtree = shutil.rmtree

        def swap_then_remove(name: str, **options: Any) -> None:
            folder.rename(tmp_path / "moved")
            folder.symlink_to(outside)
            real_rmtree(name, **options)

        monkeypatch.setattr(shutil, "rmtree", swap_then_remove)
        assert manager.remove_expired() == CleanupReport(removed=0, skipped=0, failed=1)
        assert (outside / "keep.txt").read_text() == "keep"

    def test_a_symlinked_workspaces_folder_is_refused(
        self, tmp_path: Path, manager: WorkspaceManager
    ) -> None:
        elsewhere = tmp_path / "elsewhere"
        run = self.add_run(elsewhere, OLD_RUN, 90 * DAY)
        (tmp_path / ".workspaces").symlink_to(elsewhere / ".workspaces")
        with pytest.raises(WorkspaceSetupError):
            manager.remove_expired()
        assert run.exists()

    @needs_file_permissions
    def test_one_failed_deletion_does_not_stop_the_others(
        self, tmp_path: Path, manager: WorkspaceManager
    ) -> None:
        stuck = self.add_run(tmp_path, OLD_RUN, 0)
        (stuck / "output").chmod(0o500)
        os.utime(stuck, (1, 1))
        self.add_run(tmp_path, NEW_RUN, 90 * DAY)
        assert manager.remove_expired() == CleanupReport(removed=1, skipped=0, failed=1)
        (stuck / "output").chmod(0o700)

    def test_a_run_that_outlives_its_retention_period_fails_safely(
        self, tmp_path: Path, manager: WorkspaceManager
    ) -> None:
        # For example, a computer that was suspended for longer than the retention period.
        with manager.create_run() as run:
            os.utime(tmp_path / ".workspaces" / run.run_id, (1, 1))
            assert manager.remove_expired().removed == 1
            with pytest.raises(ProjectFileError) as caught:
                run.files.list_files()
            assert caught.value.reason is FileErrorReason.IO_ERROR
            with pytest.raises(ProjectFileError):
                run.files.read_text("README.md")
            with pytest.raises(OutputSaveError):
                run.save_requirements(Note(text="late"))
        assert run_folders(tmp_path) == []
        assert not run.cleanup_failed

    @pytest.mark.parametrize("flush", [1, 2], ids=["before_the_rename", "after_the_rename"])
    def test_saving_never_reports_success_if_cleanup_removed_the_run_meanwhile(
        self,
        tmp_path: Path,
        manager: WorkspaceManager,
        monkeypatch: pytest.MonkeyPatch,
        flush: int,
    ) -> None:
        """A real cleanup runs in the middle of saving, at the file's or the folder's flush."""
        calls = 0

        def cleanup_during_flush(fd: int) -> None:
            nonlocal calls
            calls += 1
            if calls == flush:
                os.utime(tmp_path / ".workspaces" / run.run_id, (1, 1))
                assert manager.remove_expired().removed == 1

        with manager.create_run() as run:
            monkeypatch.setattr(os, "fsync", cleanup_during_flush)
            with pytest.raises(OutputSaveError):
                run.save_requirements(Note(text="done"))
        assert calls == flush
        assert run_folders(tmp_path) == []
        assert not run.cleanup_failed

    @pytest.mark.parametrize("replacement", [None, "file", "link"])
    def test_saving_checks_that_its_own_file_is_at_the_expected_path(
        self,
        tmp_path: Path,
        manager: WorkspaceManager,
        monkeypatch: pytest.MonkeyPatch,
        replacement: str | None,
    ) -> None:
        output = tmp_path / ".workspaces"
        real_rename = os.rename

        def rename_then_move_away(*args: Any, **options: Any) -> None:
            real_rename(*args, **options)
            result = output / "requirements.json"
            moved = result.replace(tmp_path / "moved.json")
            if replacement == "file":
                result.write_text("{}")
            elif replacement == "link":
                result.symlink_to(moved)

        with manager.create_run() as run:
            output = output / run.run_id / "output"
            monkeypatch.setattr(os, "rename", rename_then_move_away)
            with pytest.raises(OutputSaveError, match="no longer available"):
                run.save_requirements(Note(text="done"))


class TestSettings:
    def test_defaults_match_adr_0009(self) -> None:
        assert WorkspaceSettings().model_dump() == {
            "max_project_entries": 500,
            "max_project_bytes": 5 * 1024 * 1024,
            "max_read_bytes": 24 * 1024,
            "max_listed_files": 200,
            "retention_days": 30,
        }

    @pytest.mark.parametrize("name", list(WorkspaceSettings.model_fields))
    def test_limits_cannot_be_turned_off(self, name: str) -> None:
        with pytest.raises(ValidationError):
            WorkspaceSettings.model_validate({name: 0})

    def test_no_setting_can_choose_a_location(self) -> None:
        with pytest.raises(ValidationError):
            WorkspaceSettings.model_validate({"source": "/etc"})


def test_the_project_root_is_this_checkout() -> None:
    assert locate_project_root() == Path(__file__).resolve().parent.parent


def test_an_installed_package_without_a_checkout_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    installed = tmp_path / "lib" / "site" / "agentic_sdlc" / "workspace" / "manager.py"
    monkeypatch.setattr("agentic_sdlc.workspace.manager.__file__", str(installed))
    with pytest.raises(WorkspaceSetupError, match="repository checkout"):
        locate_project_root()
