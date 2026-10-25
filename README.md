# AI Sentiment Scraper

A multi-platform data collection and deterministic sentiment-analysis pipeline for
public discourse about AI and AI data centers. Collects posts and comment threads
from YouTube, X (Twitter), Reddit, Hacker News, and optionally LinkedIn, normalizes
them into a shared schema, gates every comment for opinion/stance/evidence
(non-destructively), and runs a deterministic NLP pipeline over kept comments.

## Project layout

```
src/ai_sentiment_scraper/
  models/          shared pydantic schema
  adapters/        per-platform data fetchers
  normalization/   raw -> shared schema mapping
  storage/         JSONL / CSV / SQLite writers, dedup, manifest
  sampling/        three-tier hybrid sampling
  orchestrator/    job fan-out, rate limiting, retries, caps
  gate/            Phase 0 relevance / opinion gate
  analysis/        deterministic NLP pipeline (Phases 1-3)
  infra/           AWS CDK infrastructure-as-code
tests/             pytest suite (+ VCR cassettes, hypothesis)
```

## Setup

Requires Python 3.12+.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Optional extras (installed on demand, not part of the base install):

```powershell
pip install -e ".[analysis]"   # spaCy, scikit-learn, hdbscan, gensim, VADER, AFINN
pip install -e ".[aws]"        # aws-cdk-lib, constructs, boto3
```

## Configuration

All credentials load from environment variables or a `.env` file; nothing is
hardcoded. Copy `.env.example` to `.env` and fill in the credentials for the
platforms you enable.

## Testing

```powershell
pytest
```
