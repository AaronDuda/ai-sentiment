"""Smoke test: the package and its sub-packages import cleanly.

This guards the Task 1.1 project scaffold. It intentionally avoids any
behavior that belongs to later tasks (config loading, models, adapters).
"""

from __future__ import annotations

import importlib

import pytest

SUBPACKAGES = [
    "ai_sentiment_scraper",
    "ai_sentiment_scraper.models",
    "ai_sentiment_scraper.adapters",
    "ai_sentiment_scraper.normalization",
    "ai_sentiment_scraper.storage",
    "ai_sentiment_scraper.sampling",
    "ai_sentiment_scraper.orchestrator",
    "ai_sentiment_scraper.gate",
    "ai_sentiment_scraper.analysis",
    "ai_sentiment_scraper.infra",
]


def test_package_has_version() -> None:
    pkg = importlib.import_module("ai_sentiment_scraper")
    assert isinstance(pkg.__version__, str)
    assert pkg.__version__


@pytest.mark.parametrize("module_name", SUBPACKAGES)
def test_subpackage_imports(module_name: str) -> None:
    assert importlib.import_module(module_name) is not None
