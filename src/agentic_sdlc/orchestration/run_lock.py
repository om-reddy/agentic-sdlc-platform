"""One process per run: an operating-system lock for as long as a run is worked on.

The system releases the lock when the process ends, even if it is killed. So there are no timeouts,
and a lock that is free proves that no process of ours is working on the run.

**One database must have one lock for each run, whatever path is used.** The lock files are in
``locks/`` next to the database. A second name for the same file could lead to a second ``locks/``
folder, so the database must not be a symlink or have a second name (hard link), and its folder must
not be a symlink. Another path that leads to the same folder gives the same lock file.

**Lock files are never deleted.** A process could still hold the lock on a deleted file, while
another one creates and locks a new file with the same name. An old lock file is empty and harmless.

**What this relies on, and what it can't do** (ADR-0013):

- macOS or Linux, with the folder on a local disk. On a network drive or in a folder that several
  computers synchronize, ``flock`` may not exclude the others.
- The folder belongs to the current user and is closed to others, so only the user's own programs
  could remove a lock file or move the folder while a run is worked on. Nothing here prevents that.
- It checks the usual permissions, not additional access lists (ACLs).
"""

import fcntl
import os
import re
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

LOCK_FOLDER = "locks"
PRIVATE_FOLDER = 0o700
PRIVATE_FILE = 0o600

_SAFE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
# Python never passes these open files on to a program that it starts, so neither is the lock.
_FOLDER_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
# O_NONBLOCK: opening something that isn't a normal file, such as a pipe, must never wait.
_LOCK_FLAGS = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK


class RunLockedError(Exception):
    """Another process is working on this run. Nothing was changed."""


class UnsafeLocationError(Exception):
    """The database or its lock files aren't in a safe place, so no run is worked on."""


@contextmanager
def hold_run_lock(database: Path, run_id: str) -> Iterator[None]:
    """Hold the run's lock, or fail at once. It never waits.

    Raises:
        RunLockedError: it is already held, also by this process.
        UnsafeLocationError: the database, a folder or the lock file isn't private and unambiguous.
        ValueError: the run ID isn't safe to use in a file name.
    """
    if not _SAFE_ID.fullmatch(run_id):
        raise ValueError("the run ID isn't valid")
    opened: list[int] = []
    try:
        folder = _open_folder(str(database.parent), None)
        opened.append(folder)
        _check_database(database.name, folder)
        locks = _open_lock_folder(folder)
        opened.append(locks)
        lock = _open_lock_file(f"{run_id}.lock", locks)
        opened.append(lock)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            locked = True
        except OSError:
            raise UnsafeLocationError("this filesystem doesn't support locks") from None
        else:
            locked = False
        if locked:
            raise RunLockedError("another process is working on this run")
        # The name must still lead to the file that is locked now.
        if not _is_same(lock, f"{run_id}.lock", locks) or not _is_same(locks, LOCK_FOLDER, folder):
            raise UnsafeLocationError("the lock file was replaced")
        yield
    finally:
        # Closing the file releases the lock.
        for descriptor in reversed(opened):
            os.close(descriptor)


def _open_folder(name: str, parent: int | None) -> int:
    try:
        descriptor = os.open(name, _FOLDER_FLAGS, dir_fd=parent)
    except OSError:
        raise UnsafeLocationError("the folder is missing, a symlink or not readable") from None
    # The opened folder is checked, not its name, so it can't be exchanged in between.
    status = os.fstat(descriptor)
    if not _is_private(status):
        os.close(descriptor)
        raise UnsafeLocationError("the folder must belong to you and be closed to others (700)")
    return descriptor


def _open_lock_folder(parent: int) -> int:
    try:
        os.mkdir(LOCK_FOLDER, PRIVATE_FOLDER, dir_fd=parent)
    except FileExistsError:
        pass  # checked below, whoever made it
    except OSError:
        raise UnsafeLocationError("the folder for lock files can't be created") from None
    return _open_folder(LOCK_FOLDER, parent)


def _open_lock_file(name: str, folder: int) -> int:
    try:
        descriptor = os.open(name, _LOCK_FLAGS, PRIVATE_FILE, dir_fd=folder)
    except OSError:
        raise UnsafeLocationError("the lock file is a symlink or can't be opened") from None
    status = os.fstat(descriptor)
    if not (stat.S_ISREG(status.st_mode) and status.st_nlink == 1 and _is_private(status)):
        os.close(descriptor)
        raise UnsafeLocationError("the lock file must be a normal file that only you can use (600)")
    return descriptor


def _check_database(name: str, folder: int) -> None:
    # Only its status. Opening and closing the file would drop this process's SQLite locks.
    try:
        status = os.stat(name, dir_fd=folder, follow_symlinks=False)
    except OSError:
        raise UnsafeLocationError("there is no database file") from None
    if not stat.S_ISREG(status.st_mode) or status.st_nlink != 1:
        raise UnsafeLocationError("the database must be a normal file with only one name")


def _is_private(status: os.stat_result) -> bool:
    return status.st_uid == os.geteuid() and not status.st_mode & 0o077


def _is_same(descriptor: int, name: str, folder: int) -> bool:
    try:
        named = os.stat(name, dir_fd=folder, follow_symlinks=False)
    except OSError:
        return False
    return os.path.samestat(os.fstat(descriptor), named)
