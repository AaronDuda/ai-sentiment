from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "plot_transcript_funnel.py"
SPEC = importlib.util.spec_from_file_location("plot_transcript_funnel", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def row(old: str, new: str) -> tuple[str, str]:
    return old, new


def test_summarize_counts_transcript_impact_without_double_counting() -> None:
    rows = [
        row("NOT_APPLICABLE", "YES"),
        row("NOT_APPLICABLE", "NO"),
        row("NOT_APPLICABLE", "NOT_APPLICABLE"),
        row("YES", "NO"),
        row("NO", "NO"),
    ]

    summary = MODULE.summarize(rows)

    assert summary["covered"] == 5
    assert summary["with_transcript_ai_related"] == 4
    assert summary["added_positive"] == 1
    assert summary["added_negative"] == 2
    assert summary["changed"] == 3

