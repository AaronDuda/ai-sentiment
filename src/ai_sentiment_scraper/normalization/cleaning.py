"""Text cleaning and PII redaction for the normalization layer.

Implements the body-text sanitization required by the design's Normalization
Layer and two acceptance criteria:

* Requirement 3.4 -- strip all HTML tags and markdown markup so the resulting
  ``body`` contains no HTML tag or markdown control characters.
* Requirement 11.1 -- redact email-address and phone-number substrings with a
  placeholder before the record is written, so the normalized ``body`` contains
  zero PII substrings (Correctness Property 3: No PII Leakage).

Ordering rationale
------------------
:func:`clean_body` strips HTML/markdown markup *first*, then redacts PII. Markup
is removed before the PII patterns run so that markup interleaved with an email
or phone number (e.g. ``foo@ex*ample*.com`` or ``555-<b>123</b>-4567``) cannot
defeat the redaction regexes. Stripping first collapses such text back to a
plain form the PII patterns can match.

Determinism
-----------
Everything here is pure, stdlib-only, and regex-driven: the same input always
produces the same output. No network, randomness, or ordering-dependent state is
involved, which keeps the pipeline reproducible.
"""

from __future__ import annotations

import html
import re
from html.parser import HTMLParser

# ---------------------------------------------------------------------------
# Redaction placeholders
# ---------------------------------------------------------------------------

EMAIL_PLACEHOLDER = "[EMAIL_REDACTED]"
PHONE_PLACEHOLDER = "[PHONE_REDACTED]"

# ---------------------------------------------------------------------------
# PII patterns (from the design's reference regexes; see Correctness Property 3)
# ---------------------------------------------------------------------------

# EMAIL: a local part, an "@", and a dotted domain.
EMAIL_PATTERN = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")

# PHONE: optional US country code, 3-digit area code (optionally parenthesized),
# then 3 and 4 digit groups separated by space, dot, or hyphen.
PHONE_PATTERN = re.compile(
    r"\b(\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b"
)

# ---------------------------------------------------------------------------
# Markdown control markup
# ---------------------------------------------------------------------------

# Inline/image/reference link syntax: [text](url), ![alt](url), [text][ref].
# Keep the human-readable "text", drop the target and the surrounding brackets.
_MD_INLINE_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_MD_REFERENCE_LINK = re.compile(r"!?\[([^\]]*)\]\[[^\]]*\]")

# Any remaining markdown control characters to neutralize once link text has
# been unwrapped. Covers emphasis/code (* _ ` ~), headings/anchors (#),
# blockquotes (>), list/rule markers and leftover link brackets/pipes.
_MD_CONTROL_CHARS = re.compile(r"[*_`~#>\[\]()|]")

# Leading block markers at the start of a line: "> " quotes, "- "/"+ "/"* "
# bullets, and ordered-list "1. " markers. Stripped so the readable text stays
# but the control markup does not.
_MD_LINE_MARKERS = re.compile(r"(?m)^[ \t]*(?:>+|[-+*]|\d+\.)[ \t]+")

# Horizontal rules made of --- or *** or ___ on their own line.
_MD_HR = re.compile(r"(?m)^[ \t]*(?:[-*_][ \t]*){3,}$")

# Collapse runs of whitespace left behind by stripping markup.
_WHITESPACE_RUN = re.compile(r"[ \t]{2,}")


class _HTMLStripper(HTMLParser):
    """Collect only the text nodes of an HTML fragment.

    Start/end/self-closing tags and comments are dropped; character data and
    entity references are preserved (entities are unescaped by the parser).
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []

    def handle_data(self, data: str) -> None:
        self._chunks.append(data)

    def get_text(self) -> str:
        return "".join(self._chunks)


def strip_html(text: str) -> str:
    """Remove HTML tags from ``text``, preserving the readable text content.

    Uses the stdlib :class:`html.parser.HTMLParser` for deterministic parsing
    and unescapes HTML entities (``&amp;`` -> ``&``). Any residual stray angle
    brackets (malformed/unclosed tags the parser leaves behind) are removed so
    the result contains no HTML tag characters.
    """
    if not text:
        return text
    stripper = _HTMLStripper()
    stripper.feed(text)
    stripper.close()
    result = stripper.get_text()
    # Defensive: drop any angle-bracketed remnants the parser passed through
    # (e.g. unterminated or malformed tags), then unescape once more in case
    # entities were revealed by that removal.
    result = re.sub(r"<[^>]*>", "", result)
    result = result.replace("<", "").replace(">", "")
    return html.unescape(result)


def strip_markdown(text: str) -> str:
    """Remove markdown control markup from ``text``, keeping readable content.

    Unwraps link/image syntax to its visible text, strips leading block markers
    (blockquotes, list bullets, ordered-list numbers), removes horizontal rules,
    and neutralizes remaining inline control characters (``* _ ` ~ # > [ ] ( )
    |``). The resulting text contains no markdown control characters.
    """
    if not text:
        return text
    result = _MD_HR.sub("", text)
    result = _MD_LINE_MARKERS.sub("", result)
    # Unwrap links/images repeatedly to handle nested or adjacent cases.
    while True:
        new = _MD_INLINE_LINK.sub(r"\1", result)
        new = _MD_REFERENCE_LINK.sub(r"\1", new)
        if new == result:
            break
        result = new
    result = _MD_CONTROL_CHARS.sub("", result)
    result = _WHITESPACE_RUN.sub(" ", result)
    return result


def strip_markup(text: str) -> str:
    """Strip HTML tags then markdown markup from ``text``.

    Convenience wrapper applying :func:`strip_html` followed by
    :func:`strip_markdown`. The result contains no HTML tag characters and no
    markdown control characters.
    """
    if not text:
        return text
    return strip_markdown(strip_html(text))


def redact_pii(text: str) -> str:
    """Replace email and phone substrings in ``text`` with placeholders.

    Emails are redacted before phones so an email's digits cannot be partially
    captured by the phone pattern. Returns text with zero substrings matching
    the design's EMAIL/PHONE patterns (Correctness Property 3).
    """
    if not text:
        return text
    result = EMAIL_PATTERN.sub(EMAIL_PLACEHOLDER, text)
    result = PHONE_PATTERN.sub(PHONE_PLACEHOLDER, result)
    return result


def clean_body(text: str | None) -> str | None:
    """Normalize a record ``body``: strip markup, then redact PII.

    ``None`` passes through unchanged (``Post.body`` is nullable). Markup is
    stripped first so markup interleaved with PII cannot defeat redaction; see
    the module docstring for the full ordering rationale. Leading/trailing
    whitespace left by stripping is trimmed. Satisfies Requirements 3.4 and
    11.1.
    """
    if text is None:
        return None
    stripped = strip_markup(text)
    redacted = redact_pii(stripped)
    return redacted.strip()
