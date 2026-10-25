"""Shared pytest fixtures and configuration for the AI Sentiment Scraper test suite.

Later tasks add fixtures here (e.g. VCR cassette configuration, sample
JobConfig objects, temporary output directories). For now this module
establishes the tests package and verifies the package is importable.
"""

from __future__ import annotations

from pathlib import Path

import pytest

# Repository layout anchors, handy for locating fixtures/cassettes later.
TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Absolute path to the repository root."""
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def cassette_dir() -> Path:
    """Directory where pytest-vcr cassettes are stored.

    Created on demand so recorded API responses can be committed and
    replayed in integration tests (no live API calls).
    """
    path = TESTS_DIR / "cassettes"
    path.mkdir(parents=True, exist_ok=True)
    return path
