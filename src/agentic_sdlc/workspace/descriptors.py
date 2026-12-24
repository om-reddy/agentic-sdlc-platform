"""Opening files and folders relative to an already open folder, without following links.

A folder *descriptor* is a number that the operating system gives a program for an open folder. It
keeps pointing to the same folder even if the folder is renamed or its path is replaced. Opening
each part of a path relative to the previous descriptor therefore leaves no moment when a changed
path could redirect the program (a "time of check to time of use", or TOCTOU, race).

macOS and Linux only: other systems lack these operations, so ``check_platform`` refuses them.
"""

import os
import shutil
import stat
import sys

from agentic_sdlc.workspace.errors import WorkspaceSetupError

SUPPORTED_PLATFORMS = ("darwin", "linux")
PRIVATE_FOLDER = 0o700
PRIVATE_FILE = 0o600


class IrregularFileError(Exception):
    """The opened object is not an ordinary file with exactly one name."""


def check_platform() -> None:
    """Refuse to continue unless every operation that the safety checks rely on exists."""
    has_flags = all(hasattr(os, name) for name in ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK"))
    relative = (os.open, os.stat, os.mkdir, os.unlink, os.rename)
    if not (
        sys.platform in SUPPORTED_PLATFORMS
        and has_flags
        and all(operation in os.supports_dir_fd for operation in relative)
        and os.stat in os.supports_follow_symlinks
        and os.scandir in os.supports_fd
        and shutil.rmtree.avoids_symlink_attacks
    ):
        raise WorkspaceSetupError("Workspaces need macOS or Linux with safe file operations.")


def open_folder(name: str, parent_fd: int) -> int:
    """Open a direct child folder. Fails with ``OSError`` for a symlink or anything else."""
    return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)


def open_regular_file(name: str, parent_fd: int) -> int:
    """Open a direct child file for reading.

    The checks look at the file that was opened, not at its name, so it can't be swapped between
    the check and the read. A file with several names (hard links) is refused, because one of the
    names could be a private file elsewhere. O_NONBLOCK stops a pipe from blocking forever.
    """
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd)
    try:
        status = os.fstat(fd)
        if not stat.S_ISREG(status.st_mode) or status.st_nlink != 1:
            raise IrregularFileError
    except BaseException:
        os.close(fd)
        raise
    return fd


def create_file(name: str, parent_fd: int) -> int:
    """Create a private file for writing. Fails if the name exists, even as a symlink."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    return os.open(name, flags, PRIVATE_FILE, dir_fd=parent_fd)


def create_folder(name: str, parent_fd: int) -> None:
    """Create a private folder. Fails if the name exists."""
    os.mkdir(name, PRIVATE_FOLDER, dir_fd=parent_fd)


def status_of(name: str, parent_fd: int) -> os.stat_result:
    """Describe a direct child without following it if it is a symlink."""
    return os.stat(name, dir_fd=parent_fd, follow_symlinks=False)


def exists(name: str, parent_fd: int) -> bool:
    """Whether a direct child exists, whatever it is."""
    try:
        status_of(name, parent_fd)
    except FileNotFoundError:
        return False
    return True


def remove_tree(name: str, parent_fd: int) -> None:
    """Delete a direct child folder and its contents. Links are removed, never followed."""
    shutil.rmtree(name, dir_fd=parent_fd)
