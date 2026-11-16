# AI Sentiment Scraper — Project Log

A brief record of work on the multi-platform AI/AI-data-center sentiment scraper.
Dates are grounded in git history and file timestamps; where a date is
approximate it is marked *(approx.)*.

## Overview

Goal: collect public comment/post discourse about AI and AI data centers from
free sources, deploy collection asynchronously on AWS Lambda, store to S3, and
classify sentiment with a typed decision model — with an emphasis on time
diversity and low selection bias.

- **Sources:** YouTube Data API v3 (quota-limited), Hacker News via Algolia
  (free). Reddit was dropped (IP-blocked from AWS and home IP).
- **Infra:** AWS CDK stack — Collector Lambda (scheduled) writing JSONL to a
  retained S3 bucket, plus a Reaper Lambda for self-halt thresholds.
- **Classification:** Jev (TypeSafe AI) "System One" decision model, five
  categories: `YES / NO / DEPENDS / UNSURE / NOT_APPLICABLE`.

## Timeline

### Oct 21, 2026 — Foundations
- Project scaffolding and spec (design / requirements / tasks).
- Core layers implemented: models, config, normalization, storage (with
  dedup-by-`record_id`), platform adapters (Hacker News, YouTube, Reddit JSON,
  others), three-tier sampling, orchestrator, Phase-0 gate, NLP pipeline.
- AWS CDK infra (`stack.py`), prebuilt Lambda asset (`build_lambda_asset.py`).
- Local Reddit scripts (later shelved — Reddit blocked).

### Oct 25, 2026 — Deploy, collect, classify
- Deployed collector to AWS Lambda; verified end-to-end collection into S3.
- Wired YouTube into the Lambda (API key via env var) with a persistent daily
  quota counter in S3 (`_manifest/youtube_quota.json`).
- Year-windowed YouTube search for time diversity.
- Raised reaper threshold (`MAX_RECORDS`) to 2,000,000 to keep collecting.
- Found the data heavily duplicated (~77%) from the scheduled re-scrapes;
  confirmed dedup-by-`record_id` is the fix.
- Built **`classify_jev.py`** — dedup comments + classify each with Jev into the
  five categories; resumable, cost-aware (~$0.042/1M input tokens, output free).
- Built **`plot_categories.py`** — category pie charts (all / Hacker News /
  YouTube).
- Built **`classify_posts_jev.py`** — same classification for posts.
- Built **`plot_categories_by_year.py`** — stacked bars by year (2013–2026),
  per platform, with normalized and opinion-only (`--exclude-na`) views and
  low-sample fading (`--min-sample`).

### Oct 26, 2026 — Coverage, throughput, and bias work
- **YouTube stateless sweep rotation** (`youtube.py`): month-level windows plus
  a per-run `sweep_offset` so successive runs cover different slices and
  discover new videos instead of re-fetching the same page (quota efficiency).
- **`stack.py` hardened** so `cdk deploy` reproduces the running env instead of
  clobbering tuned values; all runtime knobs added as env vars.
- **Hacker News even-time sweep** (`hackernews.py`): date-windowed
  `search_by_date` across 2013–2026 with the same rotating offset.
- **More unique posts per search**: YouTube now harvests the full ~50-video
  search page (`YT_POSTS_PER_SEARCH`) instead of discarding down to the post
  cap — a single run jumped post collection from ~1.1k total to ~2k in one run.
- **Hacker News throughput fix**: raised Algolia `hitsPerPage` and, crucially,
  made the per-adapter rate limiter env-tunable — HN had been throttled to
  1 req/s (the real reason it lagged YouTube), now ~20 req/s.
- **`snowball_offline.py`** — offline Tier-3 snowball: mines candidate keywords
  from **opinion-bearing records only** (excludes `NOT_APPLICABLE`), presents a
  ranked CSV for human approval, then emits an expanded `KEYWORDS` set. Reduces
  selection bias by sourcing new terms from the data rather than hand-picking.

## Current State (as of Oct 26, 2026)

- Collector deployed and collecting (HN + YouTube); Reddit dropped.
- ~96k classified comments and ~4k classified posts in `output_classified/`.
- Across opinion-bearing comments, negative (`NO`) outweighs positive (`YES`)
  roughly 2:1; Hacker News shows more `DEPENDS`/`UNSURE` (more nuanced) than
  YouTube.
- Snowball candidate CSV generated and awaiting keyword approval.

## Key Scripts

| Script | Purpose |
| --- | --- |
| `scripts/classify_jev.py` | Dedup + classify comments with Jev |
| `scripts/classify_posts_jev.py` | Dedup + classify posts with Jev |
| `scripts/plot_categories.py` | Category pie charts (all / HN / YouTube) |
| `scripts/plot_categories_by_year.py` | Stacked bars by year, per platform |
| `scripts/snowball_offline.py` | Offline snowball keyword expansion (opinion-only) |
| `scripts/build_lambda_asset.py` | Build the Lambda deployment asset |

## Known Caveats

- Jev's self-reported accuracy is ~68%; labels are not yet validated against a
  hand-labeled sample.
- Collection still skews to recent (current-year) content despite time windows.
- Snowball candidates are single words, and widen within the existing keyword
  neighborhood rather than discovering wholly new topics.
