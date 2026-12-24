"""The fictional sample project that agents will read (ADR-0009): small, readable and working."""

import os
import subprocess
import sys
from pathlib import Path

SAMPLE = Path(__file__).resolve().parent.parent / "examples" / "acme-bookstore"

EXPECTED_FILES = [
    "README.md",
    "docs/architecture.md",
    "docs/product.md",
    "src/acme_bookstore/__init__.py",
    "src/acme_bookstore/accounts.py",
    "src/acme_bookstore/cart.py",
    "src/acme_bookstore/catalog.py",
    "src/acme_bookstore/models.py",
    "src/acme_bookstore/orders.py",
    "tests/test_cart.py",
    "tests/test_catalog.py",
]

# Default limits from ADR-0009, section 7.
MAX_BYTES_PER_FILE = 24 * 1024
MAX_BYTES_PER_RUN = 64 * 1024


def test_the_sample_has_the_expected_files() -> None:
    # Files that a developer's own tools may leave behind are not part of the sample.
    found = [
        path.relative_to(SAMPLE).as_posix()
        for path in SAMPLE.rglob("*")
        if path.is_file()
        and not any(
            part.startswith((".", "__pycache__")) for part in path.relative_to(SAMPLE).parts
        )
    ]
    assert sorted(found) == EXPECTED_FILES


def test_an_agent_could_read_the_whole_sample_within_the_default_limits() -> None:
    sizes = [len((SAMPLE / name).read_text(encoding="utf-8").encode()) for name in EXPECTED_FILES]
    assert max(sizes) <= MAX_BYTES_PER_FILE
    assert sum(sizes) <= MAX_BYTES_PER_RUN


def test_the_sample_says_that_it_is_fictional() -> None:
    assert "Everything here is fictional" in (SAMPLE / "README.md").read_text(encoding="utf-8")


def test_the_samples_own_tests_pass() -> None:
    # In a separate process, because the main suite does not collect or import the sample.
    # -B and no:cacheprovider keep Python and pytest from writing files into the sample.
    environment = {**os.environ, "PYTHONPATH": str(SAMPLE / "src")}
    result = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
        cwd=SAMPLE,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "11 passed" in result.stdout
