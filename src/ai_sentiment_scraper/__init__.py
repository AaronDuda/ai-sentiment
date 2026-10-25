"""AI Sentiment Scraper.

A multi-platform data collection and deterministic sentiment-analysis
pipeline for public discourse about AI and AI data centers.

The package is organized into layers that mirror the design document:

- ``models``        - shared pydantic schema (Post, Comment, GateResult, JobConfig, ...)
- ``adapters``      - per-platform data fetchers (YouTube, X, Reddit, Hacker News, LinkedIn)
- ``normalization`` - maps raw platform objects into the shared schema
- ``storage``       - serializes normalized records (JSONL / CSV / SQLite) with dedup + manifest
- ``sampling``      - three-tier hybrid sampling (seed / browse / snowball)
- ``orchestrator``  - job fan-out, rate limiting, retries, caps enforcement
- ``gate``          - Phase 0 relevance / opinion gate
- ``analysis``      - deterministic post-collection NLP pipeline (Phases 1-3)
- ``infra``         - AWS CDK infrastructure-as-code
"""

__version__ = "0.1.0"
