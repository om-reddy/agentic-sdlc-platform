"""Copying the trusted sample project into a run, within limits.

Rules for each entry, in this order:

1. It counts toward the entry limit, whatever it is.
2. If its **name** is hidden (starts with ``.``) or is ``__pycache__``, it is skipped. Nothing else
   is looked at, so a skipped symlink is never followed, a skipped pipe is never opened and a
   skipped folder is never entered.
3. A folder is entered and a regular file with one name is copied.
4. Anything else (a symlink, hard link, pipe, socket or device) stops the copy.

Limits are applied to what is actually found and read, not to sizes reported in advance.
"""

import os
import stat

from agentic_sdlc.workspace.descriptors import (
    IrregularFileError,
    create_file,
    create_folder,
    open_folder,
    open_regular_file,
    status_of,
)
from agentic_sdlc.workspace.errors import WorkspaceSetupError
from agentic_sdlc.workspace.paths import has_unsafe_characters, is_hidden
from agentic_sdlc.workspace.settings import WorkspaceSettings

SKIPPED_NAMES = frozenset({"__pycache__"})

MAX_DEPTH = 20
"""Nested folders. Each level keeps two folders open, and systems limit open files."""

_CHUNK_BYTES = 64 * 1024

_UNSUPPORTED_ENTRY = "The sample project contains a link or another unsupported kind of file."


def copy_project(source_fd: int, target_fd: int, settings: WorkspaceSettings) -> None:
    """Copy the project's files into an empty folder. The source is never changed.

    Raises:
        WorkspaceSetupError: the project breaks a rule or a limit, or contains no files.
        OSError: a file operation failed.
    """
    copier = _Copier(settings)
    try:
        copier.copy_folder(source_fd, target_fd, depth=0)
    except IrregularFileError:
        raise WorkspaceSetupError(_UNSUPPORTED_ENTRY) from None
    if copier.files == 0:
        raise WorkspaceSetupError("The sample project contains no files.")


class _Copier:
    def __init__(self, settings: WorkspaceSettings) -> None:
        self._entries_left = settings.max_project_entries
        self._bytes_left = settings.max_project_bytes
        self.files = 0

    def copy_folder(self, source_fd: int, target_fd: int, depth: int) -> None:
        if depth > MAX_DEPTH:
            raise WorkspaceSetupError("The sample project has too many nested folders.")
        for name in self._names_in(source_fd):
            if is_hidden(name) or name in SKIPPED_NAMES:
                continue
            if has_unsafe_characters(name):
                raise WorkspaceSetupError("The sample project contains an unsupported file name.")
            mode = status_of(name, source_fd).st_mode
            if stat.S_ISDIR(mode):
                self._copy_subfolder(name, source_fd, target_fd, depth)
            elif stat.S_ISREG(mode):
                self._copy_file(name, source_fd, target_fd)
            else:
                raise WorkspaceSetupError(_UNSUPPORTED_ENTRY)

    def _names_in(self, folder_fd: int) -> list[str]:
        names = []
        with os.scandir(folder_fd) as entries:
            for entry in entries:  # one at a time, so a huge folder stops at the limit
                if self._entries_left == 0:
                    raise WorkspaceSetupError("The sample project has too many files or folders.")
                self._entries_left -= 1
                names.append(entry.name)
        return sorted(names)

    def _copy_subfolder(self, name: str, source_fd: int, target_fd: int, depth: int) -> None:
        create_folder(name, target_fd)
        child_source = open_folder(name, source_fd)
        try:
            child_target = open_folder(name, target_fd)
            try:
                self.copy_folder(child_source, child_target, depth + 1)
            finally:
                os.close(child_target)
        finally:
            os.close(child_source)

    def _copy_file(self, name: str, source_fd: int, target_fd: int) -> None:
        with (
            os.fdopen(open_regular_file(name, source_fd), "rb") as source,
            os.fdopen(create_file(name, target_fd), "wb") as target,
        ):
            while chunk := source.read(_CHUNK_BYTES):
                self._bytes_left -= len(chunk)
                if self._bytes_left < 0:
                    raise WorkspaceSetupError("The sample project is too large.")
                target.write(chunk)
        self.files += 1
