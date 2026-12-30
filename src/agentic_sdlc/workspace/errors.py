"""Workspace errors: fixed messages that never contain a path, file content or system error text.

They are raised ``from None``, which hides the original error from normal tracebacks. Python still
keeps it in ``__context__``, and it may hold a path. Log only the message and the reason code.
"""

from enum import StrEnum


class WorkspaceError(Exception):
    """Base class for every expected workspace failure."""


class WorkspaceSetupError(WorkspaceError):
    """A run could not be prepared, or the workspaces folder is not safe to use."""


class WorkspaceExistsError(WorkspaceSetupError):
    """A run with this ID already has a folder, which was left as it is."""

    def __init__(self) -> None:
        super().__init__("A workspace with this ID already exists.")


class WorkspaceRemovalError(WorkspaceError):
    """A run's folder isn't proven to be its own, or could not be deleted completely."""

    def __init__(self) -> None:
        super().__init__("The workspace could not be removed.")


class WorkspaceClosedError(WorkspaceError):
    """A workspace was used after its run ended. This is a programming error."""

    def __init__(self) -> None:
        super().__init__("The workspace is closed.")


class OutputSaveError(WorkspaceError):
    """The result was not saved, or is no longer available. A partial result is never visible."""


class FileErrorReason(StrEnum):
    """Why a project file or folder could not be used. Safe to log (ADR-0009, section 8)."""

    PATH_INVALID = "path_invalid"
    PATH_OUTSIDE_PROJECT = "path_outside_project"
    PATH_HIDDEN = "path_hidden"
    PATH_SYMLINK = "path_symlink"
    NOT_FOUND = "not_found"
    NOT_REGULAR_FILE = "not_regular_file"
    NOT_TEXT = "not_text"
    FILE_TOO_LARGE = "file_too_large"
    PROJECT_LIMIT = "project_limit"  # writing only; not in ADR-0009's list
    IO_ERROR = "io_error"


_MESSAGES = {
    FileErrorReason.PATH_INVALID: "The path is not valid.",
    FileErrorReason.PATH_OUTSIDE_PROJECT: "The path must be relative and stay in the project.",
    FileErrorReason.PATH_HIDDEN: "Hidden files and folders are not available.",
    FileErrorReason.PATH_SYMLINK: "Symbolic links are not available.",
    FileErrorReason.NOT_FOUND: "The file or folder was not found.",
    FileErrorReason.NOT_REGULAR_FILE: "The path is not a regular file.",
    FileErrorReason.NOT_TEXT: "The file is not UTF-8 text.",
    FileErrorReason.FILE_TOO_LARGE: "The file is too large.",
    FileErrorReason.PROJECT_LIMIT: "The project has reached its size limit.",
    FileErrorReason.IO_ERROR: "The file or folder could not be used.",
}

_BLOCKED = frozenset(
    {
        FileErrorReason.PATH_INVALID,
        FileErrorReason.PATH_OUTSIDE_PROJECT,
        FileErrorReason.PATH_HIDDEN,
        FileErrorReason.PATH_SYMLINK,
    }
)


class ProjectFileError(WorkspaceError):
    """A project file or folder could not be used."""

    def __init__(self, reason: FileErrorReason) -> None:
        super().__init__(_MESSAGES[reason])
        self.reason = reason

    @property
    def is_blocked(self) -> bool:
        """Whether the path itself was refused, which counts toward the run's limit."""
        return self.reason in _BLOCKED
