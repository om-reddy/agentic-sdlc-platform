"""Disposable workspaces: a private copy of the sample project for each run (ADR-0009).

``WorkspaceManager`` creates and removes runs, ``RunWorkspace`` saves a run's result, and
``ProjectFiles`` is the narrow, read-only view that agents' tools receive. ``ProjectWriter``, in
``files.py``, is not exported on purpose: no agent may write yet.

The package knows nothing about models, agents, tools or the CLI: it imports only the standard
library and Pydantic. It isolates files at the application level. It is not an operating-system
sandbox: other code in the same process can still open any file.
"""

from agentic_sdlc.workspace.errors import (
    FileErrorReason,
    OutputSaveError,
    ProjectFileError,
    WorkspaceClosedError,
    WorkspaceError,
    WorkspaceExistsError,
    WorkspaceRemovalError,
    WorkspaceSetupError,
)
from agentic_sdlc.workspace.files import FileListing, ProjectFile, ProjectFiles
from agentic_sdlc.workspace.manager import (
    CleanupReport,
    RunWorkspace,
    SavedOutput,
    WorkspaceManager,
    locate_project_root,
)
from agentic_sdlc.workspace.settings import WorkspaceSettings

__all__ = [
    "CleanupReport",
    "FileErrorReason",
    "FileListing",
    "OutputSaveError",
    "ProjectFile",
    "ProjectFileError",
    "ProjectFiles",
    "RunWorkspace",
    "SavedOutput",
    "WorkspaceClosedError",
    "WorkspaceError",
    "WorkspaceExistsError",
    "WorkspaceManager",
    "WorkspaceRemovalError",
    "WorkspaceSettings",
    "WorkspaceSetupError",
    "locate_project_root",
]
