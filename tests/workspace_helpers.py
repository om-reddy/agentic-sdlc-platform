"""Helpers for the workspace tests: a small fictional project in a temporary folder."""

import os
import stat
from pathlib import Path

FILES = {
    "README.md": "# Tiny shop\n",
    "docs/product.md": "Guests can browse. Café: £5.\n",
    "src/shop/cart.py": "MAX_COPIES = 10\n",
}


def make_project(root: Path) -> Path:
    """Create ``examples/acme-bookstore`` below a root, and return the sample's folder."""
    sample = root / "examples" / "acme-bookstore"
    for name, text in FILES.items():
        (sample / name).parent.mkdir(parents=True, exist_ok=True)
        (sample / name).write_text(text, encoding="utf-8")
    return sample


def run_folders(root: Path) -> list[Path]:
    """Every entry in ``.workspaces``, or nothing if it doesn't exist."""
    folder = root / ".workspaces"
    return sorted(folder.iterdir()) if folder.is_dir() else []


def permissions(path: Path) -> int:
    return stat.S_IMODE(path.lstat().st_mode)


def open_descriptors() -> set[int]:
    """Numbers of the files and folders that this process has open."""
    return {fd for fd in range(256) if _is_open(fd)}


def _is_open(fd: int) -> bool:
    try:
        os.fstat(fd)
    except OSError:
        return False
    return True
