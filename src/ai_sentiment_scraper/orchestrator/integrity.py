"""Batch referential-integrity / orphan reporting (task 9.4).

This module provides the orchestrator's authority over Correctness Property 1
(Comment-Post referential integrity) and Requirement 3.10 (orphan flagging).

What "referential integrity" means here
----------------------------------------
For every output batch, each ``Comment.post_record_id`` must match the
``record_id`` of some ``Post`` in the *same* batch (Property 1, Requirement
3.9)::

    forall c in Comments: c.post_record_id in {p.record_id | p in Posts}

A :class:`Comment` that violates this -- its ``post_record_id`` names a post
absent from the batch -- is an **orphan**. Requirement 3.10 says such a comment
must be *flagged in the run outcome*, not silently dropped. So this checker is
purely diagnostic: it reports the orphan comment ids and whether the batch is
clean; it never mutates or removes records. The caller (the orchestrator) keeps
the orphaned comments in ``RunResult.collected`` and records their ids in the
report, so retention itself stays measurable (the project's defining
no-deletion constraint).

Why a batch-level pure function
-------------------------------
The orchestrator already groups each comment under its parent post in a
:class:`~ai_sentiment_scraper.sampling.CollectedPost`, so under normal operation
no orphan can arise. But Requirement 3.9/3.10 is stated over the *flattened
batch*: a comment could in principle reference a post that was filtered out or
dropped elsewhere in the pipeline. Checking at the batch level (all posts'
record_ids vs all comments' post_record_ids) is therefore the literal, honest
implementation of the requirement.

Keeping the check a small pure function -- :func:`check_referential_integrity`
over plain lists of :class:`Post` / :class:`Comment` -- means the property test
(task 9.5) can target it directly with generated batches, independent of the
whole ``run_job`` machinery.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..models import Comment, Post

__all__ = [
    "IntegrityReport",
    "check_referential_integrity",
]


@dataclass(frozen=True)
class IntegrityReport:
    """The referential-integrity verdict for one output batch (Requirement 3.10).

    Attributes
    ----------
    orphan_comment_ids:
        The ``record_id`` of every comment whose ``post_record_id`` does not
        match any :class:`Post` in the batch, in first-seen order. Empty when
        the batch is clean. These comments are *flagged, not dropped*: the
        caller retains them in the run output.
    referential_integrity_ok:
        ``True`` iff there are no orphans (Property 1 holds for the batch).
    """

    orphan_comment_ids: list[str] = field(default_factory=list)

    @property
    def referential_integrity_ok(self) -> bool:
        """True when no orphan comments were found (Property 1 holds)."""
        return not self.orphan_comment_ids


def check_referential_integrity(
    posts: list[Post],
    comments: list[Comment],
) -> IntegrityReport:
    """Check batch referential integrity and report orphan comments.

    Implements Correctness Property 1 / Requirements 3.9 and 3.10 over a
    *flattened* batch: every ``Comment.post_record_id`` must match the
    ``record_id`` of some ``Post`` in ``posts``.

    Parameters
    ----------
    posts:
        All posts in the batch. Their ``record_id`` values form the set of
        valid referents.
    comments:
        All comments in the batch. Each is checked against the post id set.

    Returns
    -------
    IntegrityReport
        ``orphan_comment_ids`` lists -- in first-seen order -- the record_id of
        every comment whose ``post_record_id`` is absent from the batch;
        ``referential_integrity_ok`` is ``True`` when that list is empty.

    Notes
    -----
    This function is diagnostic only: it never mutates or drops records. An
    orphan is *flagged* (Requirement 3.10), leaving the decision to retain the
    comment to the caller -- which the orchestrator does, in keeping with the
    system-wide rule that no collected comment is ever deleted.
    """
    post_ids = {post.record_id for post in posts}

    orphan_ids: list[str] = []
    seen: set[str] = set()
    for comment in comments:
        if comment.post_record_id in post_ids:
            continue
        # Flag each distinct orphan once, preserving first-seen order.
        if comment.record_id in seen:
            continue
        seen.add(comment.record_id)
        orphan_ids.append(comment.record_id)

    return IntegrityReport(orphan_comment_ids=orphan_ids)
