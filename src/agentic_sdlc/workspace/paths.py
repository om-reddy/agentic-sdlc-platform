"""Rules for names and paths, applied to the text alone, before anything is opened."""

import unicodedata

from agentic_sdlc.workspace.errors import FileErrorReason, ProjectFileError

MAX_PATH_CHARS = 500

# Control and invisible formatting characters, lone surrogates, and line and paragraph separators.
_UNSAFE_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})


def has_unsafe_characters(text: str) -> bool:
    """Whether the text contains a backslash or a character that is invisible or unprintable."""
    return "\\" in text or any(unicodedata.category(char) in _UNSAFE_CATEGORIES for char in text)


def is_hidden(name: str) -> bool:
    """Whether a single name is hidden, such as ``.env`` or ``.git``."""
    return name.startswith(".")


def split_path(path: str) -> tuple[str, ...]:
    """Split a relative path into safe names. The project root is an empty tuple.

    ``.`` and empty parts add nothing to a path, so ``./src//cart.py`` means ``src/cart.py``.

    Raises:
        ProjectFileError: the path is invalid, leaves the project or names something hidden.
    """
    if not path or len(path) > MAX_PATH_CHARS or has_unsafe_characters(path):
        raise ProjectFileError(FileErrorReason.PATH_INVALID)
    parts = tuple(part for part in path.split("/") if part not in ("", "."))
    if path.startswith("/") or ".." in parts:
        raise ProjectFileError(FileErrorReason.PATH_OUTSIDE_PROJECT)
    if any(is_hidden(part) for part in parts):
        raise ProjectFileError(FileErrorReason.PATH_HIDDEN)
    return parts
