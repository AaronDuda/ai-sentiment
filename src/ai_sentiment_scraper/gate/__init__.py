"""Phase 0 relevance / opinion gate.

A three-stage non-destructive cascade: deterministic pre-filter,
pluggable LLM classifier, and human-review sampler. No comment is
ever deleted; each receives a gate.status.
"""

from .llm import (
    GATE_LLM_MAX_ATTEMPTS,
    PROMPT_VERSION,
    AnthropicProvider,
    FakeProvider,
    GateJudgment,
    GateLLMProvider,
    GateProviderError,
    GateProviderUnavailable,
    LocalProvider,
    OpenAIProvider,
    build_prompt,
    build_provider,
    classify_comment,
    parse_judgment,
    run_gate,
)
from .prefilter import PrefilterReason, apply_prefilter, evaluate_prefilter
from .report import GateReport, run_gate_over_batch
from .sampler import DEFAULT_SAMPLE_SIZE, ReviewSample, build_review_sample

__all__ = [
    # Stage 1 -- deterministic pre-filter
    "PrefilterReason",
    "apply_prefilter",
    "evaluate_prefilter",
    # Stage 2 -- pluggable LLM gate
    "PROMPT_VERSION",
    "GATE_LLM_MAX_ATTEMPTS",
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
    # Stage 3 -- human-review sampler
    "ReviewSample",
    "build_review_sample",
    "DEFAULT_SAMPLE_SIZE",
    # Gate report + non-destructive retention
    "GateReport",
    "run_gate_over_batch",
]
