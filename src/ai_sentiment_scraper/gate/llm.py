"""Stage 2 of the Phase 0 opinion gate: the pluggable LLM classifier.

Every comment that survives Stage 1 (the deterministic pre-filter) reaches
Stage 2, where a large language model decides whether the comment expresses an
*opinion* and, if so, its *stance* and the *evidence* behind it. This module is
the provider abstraction and the deterministic wiring around it:

Provider abstraction (Requirement 8.3)
--------------------------------------
``GATE_PROVIDER`` selects one of three concrete providers at runtime --
``openai``, ``anthropic``, or ``local`` -- via :func:`build_provider`. Each
provider implements :class:`GateLLMProvider`, taking a comment body and
returning a :class:`GateJudgment`. The OpenAI and Anthropic SDKs are *optional*
dependencies; they are **never** imported at module scope. Each concrete
provider imports its SDK lazily (inside ``__init__``) and raises a clear
:class:`GateProviderUnavailable` if the SDK is missing, so importing this module
never fails on a base install. The local provider talks to an Ollama-style HTTP
endpoint using :mod:`requests` (a base dependency).

Determinism (Requirement 6.9)
-----------------------------
Every provider prompts at **temperature 0** against a **versioned prompt**
(:data:`PROMPT_VERSION`). The ``gate_model`` recorded on the resulting
:class:`~ai_sentiment_scraper.models.GateResult` combines the concrete model
name with the prompt version as ``f"{model_name}@{PROMPT_VERSION}"`` so a gate
decision is always attributable to an exact model + prompt pair. The parsing
and evidence-validation logic below is pure and deterministic.

Classification contract (Requirements 6.3, 6.4, 6.5)
----------------------------------------------------
:func:`classify_comment` is the Stage 2 entry point:

* **not an opinion** -> ``GateResult(status=DROPPED_LLM, stage_dropped=LLM)``
  (Requirement 6.4).
* **an opinion** -> ``GateResult(status=KEPT, is_opinion=True, stance=...,
  evidence=[...validated...])`` (Requirement 6.3).
* **evidence validation** -- every retained :class:`EvidenceItem` has a
  ``verbatim_span`` that is an *exact substring* of the comment body
  (Requirement 6.5). Items whose span is not a substring are dropped (and
  logged) so the substring invariant always holds on the output.

Resilience (Requirement 10.7)
-----------------------------
A transient provider failure is retried a bounded number of times. When the
retries are exhausted, :func:`classify_comment` does **not** raise -- it returns
``GateResult(status=ERROR)``, which retains the comment for re-processing rather
than dropping it from the dataset (Requirement 6.7 / 10.7).

Testability
-----------
:class:`FakeProvider` is an in-process provider returning canned judgments. It
needs no SDK and makes no network call, so the test suite and verification can
exercise the full Stage 2 path (kept / dropped_llm / error, plus evidence
validation) deterministically.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Optional

from loguru import logger

from ..config import AppConfig, GateProvider
from ..models import EvidenceItem, GateResult, GateStatus, StageDropped, Stance
from .prefilter import apply_prefilter

__all__ = [
    "PROMPT_VERSION",
    "GateProviderError",
    "GateProviderUnavailable",
    "GateLLMProvider",
    "GateJudgment",
    "build_prompt",
    "parse_judgment",
    "OpenAIProvider",
    "AnthropicProvider",
    "LocalProvider",
    "FakeProvider",
    "build_provider",
    "classify_comment",
    "run_gate",
    "GATE_LLM_MAX_ATTEMPTS",
]

#: Versioned prompt identifier. Bump this whenever the prompt text or the
#: expected response schema changes so a stored ``gate_model`` stays an exact,
#: attributable (model, prompt) pair (Requirement 6.9). Format: ``v<MAJOR>``.
PROMPT_VERSION = "v1"

#: Default bound on provider call attempts before Stage 2 gives up and records
#: ``gate.status = error`` (Requirement 10.7): the initial try plus two retries.
GATE_LLM_MAX_ATTEMPTS = 3

# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class GateProviderError(Exception):
    """Base for provider-related failures in the Stage 2 gate."""


class GateProviderUnavailable(GateProviderError):
    """A provider cannot be constructed because its SDK is not installed.

    Raised (with an actionable message) by a concrete provider's constructor
    when its optional SDK import fails. Importing this module never triggers
    this; only *building* an OpenAI/Anthropic provider without the SDK does.
    """


# --------------------------------------------------------------------------- #
# Judgment value object
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class GateJudgment:
    """A provider's structured verdict for one comment body.

    This is the provider-agnostic contract every :class:`GateLLMProvider`
    returns; :func:`classify_comment` turns it into a persisted
    :class:`GateResult` (validating evidence along the way).

    Attributes
    ----------
    is_opinion:
        Whether the comment expresses an opinion (Requirement 6.3). When
        ``False``, stance/evidence are ignored and the comment is dropped
        (Requirement 6.4).
    stance:
        The overall stance when ``is_opinion`` is ``True``; ``None`` otherwise.
    evidence:
        The reasons extracted from the comment, each a validated
        :class:`EvidenceItem`. May be empty even for an opinion.
    model_name:
        The concrete model that produced this judgment (e.g. ``gpt-4o-mini``).
        Combined with :data:`PROMPT_VERSION` to form ``gate_model``.
    confidence:
        Optional model-reported confidence in ``[0, 1]``; ``None`` when the
        provider does not supply one.
    """

    is_opinion: bool
    stance: Optional[Stance] = None
    evidence: list[EvidenceItem] = field(default_factory=list)
    model_name: str = "unknown"
    confidence: Optional[float] = None


# --------------------------------------------------------------------------- #
# Prompt + response parsing (deterministic, provider-agnostic)
# --------------------------------------------------------------------------- #

#: The instruction sent to every provider. Kept provider-agnostic: each concrete
#: provider wraps it for its own chat/completions API, but the text is identical
#: so a given (model, PROMPT_VERSION) pair is reproducible. The model is asked
#: for a strict JSON object we can parse deterministically.
_PROMPT_INSTRUCTIONS = (
    "You are a strict relevance and opinion classifier for public comments "
    "about AI and AI data centers. Decide whether the comment expresses an "
    "opinion. If it does, determine the overall stance and extract the "
    "specific reasons.\n\n"
    "Respond with a single JSON object and nothing else, using this schema:\n"
    "{\n"
    '  "is_opinion": boolean,\n'
    '  "stance": "positive" | "negative" | "in-between" | null,\n'
    '  "confidence": number between 0 and 1 or null,\n'
    '  "evidence": [\n'
    "    {\n"
    '      "verbatim_span": "an EXACT substring copied verbatim from the '
    'comment",\n'
    '      "normalized_claim": "a short paraphrase of the reason",\n'
    '      "stance": "positive" | "negative" | "in-between"\n'
    "    }\n"
    "  ]\n"
    "}\n\n"
    "Rules: every verbatim_span MUST be copied exactly from the comment body. "
    "If the comment states no opinion, set is_opinion to false, stance to null, "
    "and evidence to an empty list."
)


def build_prompt(comment_body: str) -> str:
    """Build the full, versioned prompt for a comment body (Requirement 6.9).

    Deterministic: the same body always yields the same prompt string. The
    prompt embeds :data:`PROMPT_VERSION` so prompt changes are observable and
    so ``gate_model`` stays attributable.
    """
    return (
        f"{_PROMPT_INSTRUCTIONS}\n\n"
        f"[prompt_version: {PROMPT_VERSION}]\n"
        f"Comment:\n\"\"\"\n{comment_body}\n\"\"\""
    )


def _coerce_stance(value: object) -> Optional[Stance]:
    """Coerce a raw stance value into a :class:`Stance`, or ``None``.

    Accepts the enum values (``positive`` / ``negative`` / ``in-between``).
    Unknown or missing values become ``None`` rather than raising, so a slightly
    off-spec model response degrades gracefully instead of erroring the gate.
    """
    if value is None:
        return None
    try:
        return Stance(str(value).strip().lower())
    except ValueError:
        return None


def parse_judgment(raw: str, *, model_name: str) -> GateJudgment:
    """Parse a provider's raw JSON response into a :class:`GateJudgment`.

    Deterministic and pure: no I/O, same input -> same output. Tolerant of
    surrounding whitespace and of a response wrapped in a ```json`` fenced
    block (some models insist on fencing). Evidence items missing a
    ``verbatim_span`` or ``normalized_claim`` are skipped here; substring
    validation against the actual comment body happens later in
    :func:`classify_comment` (which owns the body).

    Raises:
        GateProviderError: If the response is not a JSON object with the
            expected shape. This is treated as a (non-transient) failure by the
            caller's retry loop's classifier -- see :func:`classify_comment`.
    """
    text = raw.strip()
    # Strip a leading/trailing markdown code fence if present.
    if text.startswith("```"):
        text = text.split("\n", 1)[-1] if "\n" in text else text
        if text.endswith("```"):
            text = text[: -len("```")]
        text = text.strip()
        if text.startswith("json"):
            text = text[len("json") :].strip()

    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError) as exc:
        raise GateProviderError(
            f"LLM response was not valid JSON: {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise GateProviderError(
            f"LLM response was not a JSON object (got {type(data).__name__})."
        )

    is_opinion = bool(data.get("is_opinion", False))
    stance = _coerce_stance(data.get("stance"))
    confidence_raw = data.get("confidence")
    confidence: Optional[float]
    try:
        confidence = float(confidence_raw) if confidence_raw is not None else None
    except (TypeError, ValueError):
        confidence = None

    evidence: list[EvidenceItem] = []
    raw_evidence = data.get("evidence") or []
    if isinstance(raw_evidence, list):
        for item in raw_evidence:
            if not isinstance(item, dict):
                continue
            span = item.get("verbatim_span")
            claim = item.get("normalized_claim")
            if not isinstance(span, str) or not isinstance(claim, str):
                continue
            item_stance = _coerce_stance(item.get("stance")) or stance
            if item_stance is None:
                # An evidence item with no determinable stance is unusable.
                continue
            evidence.append(
                EvidenceItem(
                    verbatim_span=span,
                    normalized_claim=claim,
                    stance=item_stance,
                )
            )

    return GateJudgment(
        is_opinion=is_opinion,
        stance=stance,
        evidence=evidence,
        model_name=model_name,
        confidence=confidence,
    )


# --------------------------------------------------------------------------- #
# Provider abstraction
# --------------------------------------------------------------------------- #


class GateLLMProvider(ABC):
    """Abstract Stage 2 provider: comment body -> :class:`GateJudgment`.

    Concrete providers prompt a model at temperature 0 with the versioned
    prompt (:func:`build_prompt`) and parse the structured JSON response
    (:func:`parse_judgment`). A provider is free to raise on a transient
    failure (network, rate limit, timeout); :func:`classify_comment` owns the
    bounded-retry policy and the error fallback.
    """

    #: Concrete model name, e.g. ``gpt-4o-mini``. Combined with
    #: :data:`PROMPT_VERSION` by :func:`classify_comment` to form ``gate_model``.
    model_name: str = "unknown"

    @abstractmethod
    def classify(self, comment_body: str) -> GateJudgment:
        """Classify a single comment body, returning a structured judgment."""
        raise NotImplementedError


class OpenAIProvider(GateLLMProvider):
    """OpenAI-backed provider (``gpt-4o-mini`` by default), temperature 0.

    The ``openai`` SDK is an *optional* dependency and is imported lazily in
    ``__init__``; a missing SDK raises :class:`GateProviderUnavailable` rather
    than failing at import time.
    """

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "gpt-4o-mini",
    ) -> None:
        try:
            from openai import OpenAI  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - exercised without SDK
            raise GateProviderUnavailable(
                "The 'openai' package is required for GATE_PROVIDER=openai. "
                "Install it with 'pip install openai'."
            ) from exc
        self.model_name = model
        self._client = OpenAI(api_key=api_key)

    def classify(self, comment_body: str) -> GateJudgment:
        prompt = build_prompt(comment_body)
        # temperature=0 for determinism (Requirement 6.9).
        response = self._client.chat.completions.create(
            model=self.model_name,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt}],
        )
        content = response.choices[0].message.content or ""
        return parse_judgment(content, model_name=self.model_name)


class AnthropicProvider(GateLLMProvider):
    """Anthropic-backed provider (Claude Haiku by default), temperature 0.

    The ``anthropic`` SDK is an *optional* dependency imported lazily in
    ``__init__``; a missing SDK raises :class:`GateProviderUnavailable`.
    """

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "claude-3-haiku-20240307",
        max_tokens: int = 1024,
    ) -> None:
        try:
            import anthropic  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - exercised without SDK
            raise GateProviderUnavailable(
                "The 'anthropic' package is required for "
                "GATE_PROVIDER=anthropic. Install it with "
                "'pip install anthropic'."
            ) from exc
        self.model_name = model
        self._max_tokens = max_tokens
        self._client = anthropic.Anthropic(api_key=api_key)

    def classify(self, comment_body: str) -> GateJudgment:
        prompt = build_prompt(comment_body)
        # temperature=0 for determinism (Requirement 6.9).
        message = self._client.messages.create(
            model=self.model_name,
            max_tokens=self._max_tokens,
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )
        # The Messages API returns a list of content blocks; concatenate text.
        parts = getattr(message, "content", []) or []
        text = "".join(
            getattr(block, "text", "") for block in parts
        )
        return parse_judgment(text, model_name=self.model_name)


class LocalProvider(GateLLMProvider):
    """Local LLM provider talking to an Ollama-style HTTP endpoint.

    Uses :mod:`requests` (a base dependency) to POST a prompt to a local model
    server at temperature 0. The default request shape targets Ollama's
    ``/api/generate`` convention; the endpoint is taken verbatim from config.
    No optional SDK is needed, so this provider always constructs.
    """

    def __init__(
        self,
        endpoint: str,
        model: str,
        *,
        timeout: float = 60.0,
    ) -> None:
        self.model_name = model
        self._endpoint = endpoint.rstrip("/")
        self._timeout = timeout

    def classify(self, comment_body: str) -> GateJudgment:
        import requests

        prompt = build_prompt(comment_body)
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            # temperature=0 for determinism (Requirement 6.9).
            "options": {"temperature": 0},
        }
        url = f"{self._endpoint}/api/generate"
        resp = requests.post(url, json=payload, timeout=self._timeout)
        resp.raise_for_status()
        data = resp.json()
        # Ollama returns the model text under "response".
        content = data.get("response", "") if isinstance(data, dict) else ""
        return parse_judgment(content, model_name=self.model_name)


class FakeProvider(GateLLMProvider):
    """In-process provider returning canned judgments (no SDK, no network).

    Intended for tests and verification: wire a mapping from comment body to a
    :class:`GateJudgment`, or pass ``default`` for any unmatched body, or pass
    an ``error`` exception to make every ``classify`` raise (to exercise the
    bounded-retry + error-fallback path of :func:`classify_comment`).

    Parameters
    ----------
    responses:
        Optional exact-match mapping of comment body -> judgment.
    default:
        Judgment returned for any body not in ``responses``. When ``None`` and
        no match is found, a non-opinion judgment is returned.
    error:
        When set, every call raises this exception instead of returning -- used
        to verify the error fallback. Takes precedence over ``responses`` /
        ``default``.
    model_name:
        The model name reported on returned judgments (default ``fake-model``).
    """

    def __init__(
        self,
        *,
        responses: Optional[dict[str, GateJudgment]] = None,
        default: Optional[GateJudgment] = None,
        error: Optional[Exception] = None,
        model_name: str = "fake-model",
    ) -> None:
        self.model_name = model_name
        self._responses = responses or {}
        self._default = default
        self._error = error
        #: How many times ``classify`` has been invoked (handy for asserting
        #: the bounded-retry count in tests).
        self.calls = 0

    def classify(self, comment_body: str) -> GateJudgment:
        self.calls += 1
        if self._error is not None:
            raise self._error
        if comment_body in self._responses:
            return self._responses[comment_body]
        if self._default is not None:
            return self._default
        return GateJudgment(is_opinion=False, model_name=self.model_name)


# --------------------------------------------------------------------------- #
# Provider factory (Requirement 8.3)
# --------------------------------------------------------------------------- #


def build_provider(config: AppConfig) -> GateLLMProvider:
    """Select and construct the Stage 2 provider from config (Requirement 8.3).

    ``config.gate_provider`` chooses the concrete provider; credentials are
    pulled from ``config.get_credential`` (which reads them from the
    environment, never source):

    * ``openai`` -> :class:`OpenAIProvider` with ``OPENAI_API_KEY``.
    * ``anthropic`` -> :class:`AnthropicProvider` with ``ANTHROPIC_API_KEY``.
    * ``local`` -> :class:`LocalProvider` with ``LOCAL_LLM_ENDPOINT`` +
      ``LOCAL_LLM_MODEL``.

    Raises:
        GateProviderUnavailable: If the selected provider's optional SDK is not
            installed (openai / anthropic).
        ConfigError: If a required credential was not loaded (propagated from
            :meth:`AppConfig.get_credential`).
    """
    provider = config.gate_provider
    if provider is GateProvider.OPENAI:
        return OpenAIProvider(api_key=config.get_credential("OPENAI_API_KEY"))
    if provider is GateProvider.ANTHROPIC:
        return AnthropicProvider(
            api_key=config.get_credential("ANTHROPIC_API_KEY")
        )
    if provider is GateProvider.LOCAL:
        return LocalProvider(
            endpoint=config.get_credential("LOCAL_LLM_ENDPOINT"),
            model=config.get_credential("LOCAL_LLM_MODEL"),
        )
    # Defensive: GateProvider is a closed enum, so this is unreachable.
    raise GateProviderError(  # pragma: no cover
        f"Unsupported gate provider: {provider!r}"
    )


# --------------------------------------------------------------------------- #
# Stage 2 entry point
# --------------------------------------------------------------------------- #


def _gate_model(model_name: str) -> str:
    """Combine a model name and the prompt version into ``gate_model``.

    Requirement 6.9: ``gate_model`` records *both* the model name and the
    prompt version. Format: ``"{model_name}@{PROMPT_VERSION}"``.
    """
    return f"{model_name}@{PROMPT_VERSION}"


def _validate_evidence(
    evidence: list[EvidenceItem], comment_body: str
) -> list[EvidenceItem]:
    """Keep only evidence whose ``verbatim_span`` is a substring of the body.

    Requirement 6.5: every recorded ``verbatim_span`` must be an exact substring
    of the comment body. We enforce this by *dropping* any item that fails the
    check (and logging a warning) so the substring invariant always holds on the
    persisted :class:`GateResult`. ``normalized_claim`` and ``stance`` on the
    kept items are preserved as-is.
    """
    kept: list[EvidenceItem] = []
    for item in evidence:
        if item.verbatim_span and item.verbatim_span in comment_body:
            kept.append(item)
        else:
            logger.warning(
                "Dropping evidence item: verbatim_span is not an exact "
                "substring of the comment body (claim={claim!r}).",
                claim=item.normalized_claim,
            )
    return kept


def classify_comment(
    comment,
    provider: GateLLMProvider,
    *,
    max_attempts: int = GATE_LLM_MAX_ATTEMPTS,
    sleep: Optional[Callable[[float], None]] = None,
) -> GateResult:
    """Run Stage 2 on a comment that survived Stage 1 (Requirements 6.3-6.5, 10.7).

    Calls ``provider.classify(comment.body)`` with a bounded number of retries
    on any provider failure. The outcome:

    * **not an opinion** -> ``GateResult(status=DROPPED_LLM,
      stage_dropped=LLM, is_opinion=False, gate_model=...)`` (Requirement 6.4).
    * **an opinion** -> ``GateResult(status=KEPT, is_opinion=True, stance=...,
      evidence=[...validated...], gate_model=..., gate_confidence=...)``
      (Requirement 6.3). Evidence is validated so every ``verbatim_span`` is an
      exact substring of ``comment.body`` (Requirement 6.5).
    * **failure after ``max_attempts``** -> ``GateResult(status=ERROR,
      is_opinion=False, drop_reason=<error>, gate_model=...)``; the comment is
      *retained* for re-processing and this function does **not** raise
      (Requirement 10.7).

    Args:
        comment: The surviving comment; only ``.body`` is read here.
        provider: The Stage 2 provider to call.
        max_attempts: Bound on provider call attempts (default
            :data:`GATE_LLM_MAX_ATTEMPTS`). Must be at least 1.
        sleep: Unused placeholder for a future back-off hook; accepted so
            callers/tests can pass a no-op without back-off side effects. The
            current policy retries immediately (no sleep) to keep Stage 2 fast
            and deterministic in tests.

    Returns:
        The finalized :class:`GateResult` for the comment.
    """
    attempts = max(1, max_attempts)
    model_name = getattr(provider, "model_name", "unknown")
    last_error: Optional[Exception] = None

    for attempt in range(1, attempts + 1):
        try:
            judgment = provider.classify(comment.body)
        except Exception as exc:  # noqa: BLE001 - bounded retry over any failure
            last_error = exc
            logger.warning(
                "LLM gate attempt {n}/{max} failed ({err}: {msg}).",
                n=attempt,
                max=attempts,
                err=exc.__class__.__name__,
                msg=exc,
            )
            if sleep is not None:
                sleep(0.0)
            continue

        # Success: turn the judgment into a finalized GateResult.
        judgment_model = judgment.model_name or model_name
        gate_model = _gate_model(judgment_model)

        if not judgment.is_opinion:
            return GateResult(
                status=GateStatus.DROPPED_LLM,
                stage_dropped=StageDropped.LLM,
                is_opinion=False,
                gate_model=gate_model,
                gate_confidence=judgment.confidence,
            )

        evidence = _validate_evidence(judgment.evidence, comment.body)
        return GateResult(
            status=GateStatus.KEPT,
            is_opinion=True,
            stance=judgment.stance,
            evidence=evidence,
            gate_model=gate_model,
            gate_confidence=judgment.confidence,
        )

    # All attempts exhausted: record an error and retain for re-processing.
    logger.error(
        "LLM gate failed after {max} attempts; marking gate.status=error and "
        "retaining the comment for re-processing.",
        max=attempts,
    )
    err_type = last_error.__class__.__name__ if last_error else "UnknownError"
    err_msg = str(last_error) if last_error else "unknown error"
    return GateResult(
        status=GateStatus.ERROR,
        is_opinion=False,
        drop_reason=f"llm_error: {err_type}: {err_msg}",
        gate_model=_gate_model(model_name),
    )


def run_gate(
    comment,
    provider: GateLLMProvider,
    *,
    max_attempts: int = GATE_LLM_MAX_ATTEMPTS,
) -> GateResult:
    """Run the Stage 1 + Stage 2 cascade for a single comment.

    Applies the deterministic pre-filter first (:func:`apply_prefilter`); if it
    drops the comment, that drop :class:`GateResult` is returned and the LLM is
    never called. Otherwise the comment is forwarded to :func:`classify_comment`
    (Stage 2).

    Stage 3 (the human-review sampler) and the Gate_Report are separate later
    tasks and are intentionally not invoked here.
    """
    prefilter_result = apply_prefilter(comment)
    if prefilter_result is not None:
        return prefilter_result
    return classify_comment(comment, provider, max_attempts=max_attempts)
