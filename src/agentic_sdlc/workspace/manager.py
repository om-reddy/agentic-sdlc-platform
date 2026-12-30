"""Creating, saving and removing the disposable workspace of each run (ADR-0009, section 6).

Layout, below the project root::

    .workspaces/              private to the current user, ignored by git
        <run ID>/
            project/          copy of examples/acme-bookstore, deleted when the run ends
            output/           requirements.json, kept if it was saved
            .owner            the run ID again, only if the caller chose the ID

Trust assumption: the project root and every folder above it are trusted. They hold this program's
own source code, so anyone who can change them already controls the program.
"""

import os
import re
import secrets
import stat
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from agentic_sdlc.workspace.copying import copy_project
from agentic_sdlc.workspace.descriptors import (
    IrregularFileError,
    check_platform,
    create_file,
    create_folder,
    exists,
    open_folder,
    open_regular_file,
    remove_tree,
    status_of,
)
from agentic_sdlc.workspace.errors import (
    OutputSaveError,
    WorkspaceClosedError,
    WorkspaceExistsError,
    WorkspaceRemovalError,
    WorkspaceSetupError,
)
from agentic_sdlc.workspace.files import ProjectFiles
from agentic_sdlc.workspace.settings import WorkspaceSettings

WORKSPACES_FOLDER = ".workspaces"
SAMPLE_PROJECT = ("examples", "acme-bookstore")
PROJECT_FOLDER = "project"
OUTPUT_FOLDER = "output"
OUTPUT_FILE = "requirements.json"
_TEMPORARY_FILE = ".requirements.json.tmp"
_OWNER_FILE = ".owner"

_RUN_ID = re.compile(r"[0-9a-f]{32}")
_SECONDS_PER_DAY = 24 * 60 * 60


class SavedOutput(BaseModel):
    """A saved result. ``flushed`` is False if the system couldn't confirm the last flush.

    The file is complete and visible either way. Without the flush, a power loss soon afterwards
    could undo the save.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: Path
    flushed: bool


class CleanupReport(BaseModel):
    """What a retention cleanup did. Contains only counts, so it is safe to log."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    removed: int
    skipped: int  # not a run folder of the current user; never touched
    failed: int


class RunWorkspace:
    """One run's workspace. Usable only inside ``WorkspaceManager.create_run``."""

    def __init__(self, run_id: str, files: ProjectFiles, output_fd: int, folder: Path) -> None:
        """Take ownership of the open descriptors. Only the workspace manager does this."""
        self.run_id = run_id
        self.files = files
        self.cleanup_failed = False
        """Set when the run ends: whether something that should be deleted is still there."""
        self._output_fd: int | None = output_fd
        self._folder = folder

    def save_requirements(self, requirements: BaseModel) -> SavedOutput:
        """Save the run's result as ``output/requirements.json``, at most once.

        **The caller must pass a validated** ``Requirements`` **object.** This package can't
        import that model, so it accepts any Pydantic model. The type rules out raw text, but it
        proves neither that the model is the right one nor that validation took place.

        The commit point is the rename. Before it, a failure leaves no result, and saving can be
        tried again. After it, the result is complete. Success is reported only if the file is
        then still at its expected path, because another process's cleanup may have removed the
        run. That is true at the moment of the check, and can't be promised for later.

        Raises:
            OutputSaveError: no result of this call can be relied on.
            WorkspaceClosedError: the run has ended.
        """
        fd = self._output_fd
        if fd is None:
            raise WorkspaceClosedError
        path = self._folder / OUTPUT_FOLDER / OUTPUT_FILE
        try:
            if exists(OUTPUT_FILE, fd):
                raise OutputSaveError("The result was already saved.")
            content = (requirements.model_dump_json(indent=2) + "\n").encode("utf-8")
            try:
                with os.fdopen(create_file(_TEMPORARY_FILE, fd), "wb") as file:
                    file.write(content)
                    file.flush()
                    os.fsync(file.fileno())
                    written = os.fstat(file.fileno())
                os.rename(_TEMPORARY_FILE, OUTPUT_FILE, src_dir_fd=fd, dst_dir_fd=fd)  # commit
            finally:
                with suppress(OSError):  # after a successful rename, there is nothing to remove
                    os.unlink(_TEMPORARY_FILE, dir_fd=fd)
        except (OSError, ValueError):  # ValueError: the model couldn't be written as JSON
            raise OutputSaveError("The result could not be saved.") from None
        flushed = _flush(fd)
        if not _is_at(path, written):
            raise OutputSaveError("The saved result is no longer available.")
        return SavedOutput(path=path, flushed=flushed)

    def _close(self) -> None:
        self.files._close()
        fd, self._output_fd = self._output_fd, None  # see ProjectFiles._close
        if fd is not None:
            os.close(fd)


class WorkspaceManager:
    """Creates disposable runs below a project root, and removes expired ones."""

    def __init__(
        self,
        project_root: Path,
        settings: WorkspaceSettings | None = None,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Prepare a manager. Nothing is created until a run starts.

        Raises:
            WorkspaceSetupError: this system lacks the file operations that safety relies on.
        """
        check_platform()
        self._project_root = project_root.resolve()
        self._settings = settings or WorkspaceSettings()
        self._clock = clock

    @contextmanager
    def create_run(self, run_id: str | None = None) -> Iterator[RunWorkspace]:
        """Create a workspace for one run, and clean it up however the run ends.

        The project copy is always deleted. The run's folder is kept only if a result was saved.
        A failed cleanup sets ``cleanup_failed`` and never replaces the run's own error.

        Args:
            run_id: 32 hexadecimal digits that were never used before. ``remove_run`` can then
                delete the folder even after this process has died. By default, a random ID.

        Raises:
            ValueError: the ID isn't valid.
            WorkspaceExistsError: the folder already exists. It is left as it is.
            WorkspaceSetupError: the workspace couldn't be prepared.
        """
        chosen = run_id is not None
        run_id = secrets.token_hex(16) if run_id is None else _valid(run_id)
        with _setup_errors():
            workspaces_fd = self._open_workspaces(create=True)
        try:
            with _setup_errors():
                try:
                    create_folder(run_id, workspaces_fd)
                except FileExistsError:
                    raise WorkspaceExistsError from None
            run: RunWorkspace | None = None
            created: os.stat_result | None = None
            try:
                with _setup_errors():
                    created = status_of(run_id, workspaces_fd)
                    if chosen:
                        _write_owner(run_id, workspaces_fd)
                    run = self._prepare(run_id, workspaces_fd)
                yield run
            finally:
                if run is not None:
                    run.cleanup_failed = True  # until proven otherwise, even if interrupted
                    run._close()
                removed = _remove_leftovers(run_id, workspaces_fd, created)
                if run is not None:
                    run.cleanup_failed = not removed
        finally:
            os.close(workspaces_fd)

    def remove_run(self, run_id: str) -> None:
        """Delete what a run with a chosen ID left behind, for example after a crash.

        The caller must know that nobody works in the folder any more. It is deleted only if it
        proves that ``create_run`` made it for this ID. A missing folder is fine. As always, a
        saved result is kept.

        Raises:
            ValueError: the ID isn't valid.
            WorkspaceRemovalError: the folder isn't this run's, or couldn't be deleted completely.
            WorkspaceSetupError: the workspaces folder isn't safe to use.
        """
        _valid(run_id)
        with _setup_errors():
            try:
                workspaces_fd = self._open_workspaces(create=False)
            except FileNotFoundError:
                return
        try:
            if exists(run_id, workspaces_fd):
                folder = _owned_folder(run_id, workspaces_fd)
                if not _remove_leftovers(run_id, workspaces_fd, folder):
                    raise WorkspaceRemovalError
        except (OSError, IrregularFileError):
            raise WorkspaceRemovalError from None
        finally:
            os.close(workspaces_fd)

    def remove_expired(self) -> CleanupReport:
        """Delete run folders that are older than the retention period.

        A folder's age counts from its last change, which is normally the end of its run. This
        does not check whether a run is still active. A run that outlives the retention period,
        for example on a suspended computer, can lose its folder. It then fails safely: reading
        and saving raise errors.

        Raises:
            WorkspaceSetupError: the workspaces folder isn't safe to use.
        """
        removed = skipped = failed = 0
        oldest_allowed = self._clock() - self._settings.retention_days * _SECONDS_PER_DAY
        with _setup_errors():
            try:
                workspaces_fd = self._open_workspaces(create=False)
            except FileNotFoundError:
                return CleanupReport(removed=0, skipped=0, failed=0)
        try:
            with _setup_errors(), os.scandir(workspaces_fd) as entries:
                names = sorted(entry.name for entry in entries)
            for name in names:
                try:
                    if not _is_run_folder(name, workspaces_fd):
                        skipped += 1
                    elif status_of(name, workspaces_fd).st_mtime < oldest_allowed:
                        remove_tree(name, workspaces_fd)
                        removed += 1
                except OSError:
                    failed += 1
        finally:
            os.close(workspaces_fd)
        return CleanupReport(removed=removed, skipped=skipped, failed=failed)

    def _open_workspaces(self, *, create: bool) -> int:
        """Open ``.workspaces``, and refuse it unless it is private to the current user."""
        root_fd = os.open(self._project_root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            if create:
                with suppress(FileExistsError):
                    create_folder(WORKSPACES_FOLDER, root_fd)
            fd = open_folder(WORKSPACES_FOLDER, root_fd)
        finally:
            os.close(root_fd)
        status = os.fstat(fd)
        if status.st_uid != os.geteuid() or status.st_mode & 0o077:
            os.close(fd)
            raise WorkspaceSetupError(
                "The .workspaces folder must belong to you and be private (permissions 700)."
            )
        return fd

    def _prepare(self, run_id: str, workspaces_fd: int) -> RunWorkspace:
        """Create the run's folders and copy the project into them."""
        run_fd = open_folder(run_id, workspaces_fd)
        try:
            create_folder(PROJECT_FOLDER, run_fd)
            create_folder(OUTPUT_FOLDER, run_fd)
            project_fd = open_folder(PROJECT_FOLDER, run_fd)
            try:
                self._copy_sample(project_fd)
                output_fd = open_folder(OUTPUT_FOLDER, run_fd)
            except BaseException:
                os.close(project_fd)
                raise
        finally:
            os.close(run_fd)
        folder = self._project_root / WORKSPACES_FOLDER / run_id
        return RunWorkspace(run_id, ProjectFiles(project_fd, self._settings), output_fd, folder)

    def _copy_sample(self, project_fd: int) -> None:
        source_fd = os.open(self._project_root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            for name in SAMPLE_PROJECT:
                child = open_folder(name, source_fd)
                os.close(source_fd)
                source_fd = child
            copy_project(source_fd, project_fd, self._settings)
        finally:
            os.close(source_fd)


def locate_project_root() -> Path:
    """The repository checkout that this package runs from.

    Raises:
        WorkspaceSetupError: the package isn't running from a checkout with the sample project.
    """
    root = Path(__file__).resolve().parents[3]
    if (root / "pyproject.toml").is_file() and root.joinpath(*SAMPLE_PROJECT).is_dir():
        return root
    raise WorkspaceSetupError("The sample project was not found. Run from a repository checkout.")


@contextmanager
def _setup_errors() -> Iterator[None]:
    """Turn system errors, whose text contains paths, into an error with a fixed message."""
    try:
        yield
    except OSError:
        raise WorkspaceSetupError("The workspace could not be prepared.") from None


def _flush(folder_fd: int) -> bool:
    """Ask the system to store a folder's changes, such as a rename. False if it can't."""
    try:
        os.fsync(folder_fd)
    except OSError:
        return False
    return True


def _is_at(path: Path, file: os.stat_result) -> bool:
    """Whether a path leads to exactly this file.

    Looks the full path up again on purpose. The open output folder can't answer this, because it
    stays usable after its path is gone.
    """
    try:
        return os.path.samestat(path.lstat(), file)
    except OSError:
        return False


def _valid(run_id: str) -> str:
    """The ID becomes a folder name, so nothing but the exact format is accepted."""
    if not _RUN_ID.fullmatch(run_id):
        raise ValueError("a run ID must have 32 lowercase hexadecimal digits")
    return run_id


def _write_owner(run_id: str, workspaces_fd: int) -> None:
    """Record in a new folder which run it was made for."""
    run_fd = open_folder(run_id, workspaces_fd)
    try:
        with os.fdopen(create_file(_OWNER_FILE, run_fd), "wb") as file:
            file.write(run_id.encode("ascii"))
    finally:
        os.close(run_fd)


def _owned_folder(run_id: str, workspaces_fd: int) -> os.stat_result:
    """The run's folder, if ``create_run`` made it for this ID.

    Raises:
        WorkspaceRemovalError: it belongs to somebody else, or names another run or none.
        OSError, IrregularFileError: it isn't a folder, or has no ordinary owner file.
    """
    run_fd = open_folder(run_id, workspaces_fd)
    try:
        folder = os.fstat(run_fd)
        with os.fdopen(open_regular_file(_OWNER_FILE, run_fd), "rb") as file:
            owner = file.read(len(run_id) + 1)
    finally:
        os.close(run_fd)
    if folder.st_uid != os.geteuid() or owner != run_id.encode("ascii"):
        raise WorkspaceRemovalError
    return folder


def _is_run_folder(name: str, workspaces_fd: int) -> bool:
    if not _RUN_ID.fullmatch(name):
        return False
    status = status_of(name, workspaces_fd)
    return stat.S_ISDIR(status.st_mode) and status.st_uid == os.geteuid()


def _remove_leftovers(
    run_id: str, workspaces_fd: int, created: os.stat_result | None = None
) -> bool:
    """Delete the project copy, or the whole run if nothing was saved. False if that failed.

    The saved file itself is the evidence, not a flag in memory, so an interruption right after
    the rename can't lose a saved result. If the check fails, the result is kept.

    ``created`` describes the folder that the caller made. If another one has taken its place, it
    is left alone.
    """
    try:
        if not exists(run_id, workspaces_fd):  # for example, removed by another run's cleanup
            return True
        run_fd = open_folder(run_id, workspaces_fd)
        try:
            if created is not None and not os.path.samestat(os.fstat(run_fd), created):
                return False
            saved = _has_output(run_fd)
            if saved and exists(PROJECT_FOLDER, run_fd):
                remove_tree(PROJECT_FOLDER, run_fd)
        finally:
            os.close(run_fd)
        if not saved:
            remove_tree(run_id, workspaces_fd)
    except OSError:
        return False
    return True


def _has_output(run_fd: int) -> bool:
    try:
        output_fd = open_folder(OUTPUT_FOLDER, run_fd)
    except FileNotFoundError:  # the run failed before the folder was created
        return False
    try:
        return exists(OUTPUT_FILE, output_fd)
    finally:
        os.close(output_fd)
