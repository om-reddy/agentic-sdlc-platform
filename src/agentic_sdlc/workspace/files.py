"""The read-only view of one run's project copy: all that agent tools will ever receive."""

import errno
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager

from pydantic import BaseModel, ConfigDict

from agentic_sdlc.workspace.descriptors import (
    IrregularFileError,
    open_folder,
    open_regular_file,
    status_of,
)
from agentic_sdlc.workspace.errors import FileErrorReason, ProjectFileError, WorkspaceClosedError
from agentic_sdlc.workspace.paths import has_unsafe_characters, is_hidden, split_path
from agentic_sdlc.workspace.settings import WorkspaceSettings


class ProjectFile(BaseModel):
    """One file in a listing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    size_bytes: int


class FileListing(BaseModel):
    """Files below a folder, sorted by path. ``truncated`` means that there are more."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    files: tuple[ProjectFile, ...]
    truncated: bool


class ProjectFiles:
    """Lists and reads the files of one project copy, until the run ends.

    It has no method that writes and none that reveals where the copy is. That makes it a narrow
    interface for well-behaved callers, not a security boundary: Python code can reach private
    attributes or call ``open()`` directly.
    """

    def __init__(self, project_fd: int, settings: WorkspaceSettings) -> None:
        """Take ownership of an open folder descriptor. Only the workspace manager does this."""
        self._project_fd: int | None = project_fd
        self._settings = settings

    def list_files(self, path: str = ".") -> FileListing:
        """List the regular files below a folder. Links, hidden and special files are left out.

        Raises:
            ProjectFileError: the path is refused, or is not a readable folder.
            WorkspaceClosedError: the run has ended.
        """
        parts = split_path(path)
        with self._open_folder(parts) as folder_fd, _safe_errors():
            found: list[ProjectFile] = []
            complete = self._collect(folder_fd, "/".join(parts), found)
            # A copied project is never empty. An empty root means that the copy was deleted
            # while still open, which some systems report as an empty folder, not as an error.
            if complete and not found and not parts:
                raise ProjectFileError(FileErrorReason.IO_ERROR)
        found.sort(key=lambda file: file.path)
        limit = self._settings.max_listed_files
        return FileListing(files=tuple(found[:limit]), truncated=not complete or len(found) > limit)

    def read_text(self, path: str) -> str:
        """Return the whole content of a UTF-8 text file, exactly as stored.

        Raises:
            ProjectFileError: the path is refused, or is not a readable text file of allowed size.
            WorkspaceClosedError: the run has ended.
        """
        parts = split_path(path)
        if not parts:
            raise ProjectFileError(FileErrorReason.NOT_REGULAR_FILE)
        limit = self._settings.max_read_bytes
        with self._open_folder(parts[:-1]) as folder_fd, _safe_errors():
            mode = status_of(parts[-1], folder_fd).st_mode
            if stat.S_ISLNK(mode):
                raise ProjectFileError(FileErrorReason.PATH_SYMLINK)
            if not stat.S_ISREG(mode):
                raise ProjectFileError(FileErrorReason.NOT_REGULAR_FILE)
            with os.fdopen(open_regular_file(parts[-1], folder_fd), "rb") as file:
                content = file.read(limit + 1)  # one extra byte shows that the file is too large
        if len(content) > limit:
            raise ProjectFileError(FileErrorReason.FILE_TOO_LARGE)
        return _decode(content)

    def _close(self) -> None:
        # Forget the number before closing it. The system may give the same number to the next
        # file it opens, so using it again could reach an unrelated file.
        fd, self._project_fd = self._project_fd, None
        if fd is not None:
            os.close(fd)

    @contextmanager
    def _open_folder(self, parts: tuple[str, ...]) -> Iterator[int]:
        """Open a folder by entering one part of its path at a time."""
        if self._project_fd is None:
            raise WorkspaceClosedError
        with _safe_errors():
            current = os.dup(self._project_fd)
        try:
            for part in parts:
                with _safe_errors():
                    mode = status_of(part, current).st_mode
                    if stat.S_ISLNK(mode):
                        raise ProjectFileError(FileErrorReason.PATH_SYMLINK)
                    if not stat.S_ISDIR(mode):
                        raise ProjectFileError(FileErrorReason.NOT_FOUND)
                    child = open_folder(part, current)
                os.close(current)
                current = child
            yield current
        finally:
            os.close(current)

    def _collect(self, folder_fd: int, prefix: str, found: list[ProjectFile]) -> bool:
        """Add every file below a folder. Returns False if the entry limit stopped the search."""
        budget = self._settings.max_project_entries
        pending = [(os.dup(folder_fd), prefix)]
        try:
            while pending:
                current, current_prefix = pending.pop()
                try:
                    with os.scandir(current) as entries:
                        names = [entry.name for entry in entries]
                    for name in names:
                        if budget == 0:
                            return False
                        budget -= 1
                        if is_hidden(name) or has_unsafe_characters(name):
                            continue
                        status = status_of(name, current)
                        path = f"{current_prefix}/{name}" if current_prefix else name
                        if stat.S_ISDIR(status.st_mode):
                            pending.append((open_folder(name, current), path))
                        elif stat.S_ISREG(status.st_mode) and status.st_nlink == 1:
                            found.append(ProjectFile(path=path, size_bytes=status.st_size))
                finally:
                    os.close(current)
            return True
        finally:
            for fd, _ in pending:
                os.close(fd)


def _decode(content: bytes) -> str:
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        raise ProjectFileError(FileErrorReason.NOT_TEXT) from None
    if "\0" in text:  # valid UTF-8, but a sign of binary data
        raise ProjectFileError(FileErrorReason.NOT_TEXT)
    return text


@contextmanager
def _safe_errors() -> Iterator[None]:
    """Turn system errors, whose text contains paths, into errors with fixed messages."""
    try:
        yield
    except IrregularFileError:
        raise ProjectFileError(FileErrorReason.NOT_REGULAR_FILE) from None
    except FileNotFoundError:
        raise ProjectFileError(FileErrorReason.NOT_FOUND) from None
    except OSError as error:
        # Refusing to follow a link gives ELOOP for a file and, for a folder, ENOTDIR. The link
        # check has already passed at that point, so the entry was swapped in between.
        swapped = error.errno in (errno.ELOOP, errno.ENOTDIR)
        reason = FileErrorReason.PATH_SYMLINK if swapped else FileErrorReason.IO_ERROR
        raise ProjectFileError(reason) from None
