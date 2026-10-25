# Implementation Plan: AI Sentiment Scraper

## Overview

This plan implements the AI Sentiment Scraper in Python as an incremental, test-driven build. Foundational pieces (project layout, config loading, shared pydantic schema) come first, then the normalization and storage layers, then platform adapters (simplest first), then sampling, the orchestrator, the Phase 0 opinion gate, the deterministic NLP pipeline, and finally the AWS CDK infrastructure. Property-based tests for the 11 correctness properties are placed next to the code they validate so errors surface early, and an end-to-end integration run with VCR cassettes wires everything together.

Each task is a concrete coding step that builds on prior tasks. Test sub-tasks are marked optional with `*`. Requirement references use the format `_Requirements: R.C_` (requirement number . acceptance-criterion number).

## Tasks

- [x] 1. Project scaffolding and configuration
  - [x] 1.1 Create Python project layout and dependency management
    - Create package structure: `src/ai_sentiment_scraper/` with sub-packages `models/`, `adapters/`, `normalization/`, `storage/`, `sampling/`, `orchestrator/`, `gate/`, `analysis/`, `infra/`
    - Author `pyproject.toml` (or `requirements.txt`) pinning collection deps: `google-api-python-client`, `tweepy`, `praw`, `requests`, `pydantic`, `pandas`, `python-dotenv`, `tenacity`, `loguru`
    - Set up `pytest`, `pytest-vcr`, and `hypothesis` as dev dependencies and a `tests/` directory with `conftest.py`
    - _Requirements: 8.1_

  - [x] 1.2 Implement environment-based config loader
    - Load all platform API keys and LLM gate credentials from environment variables / `.env` via `python-dotenv`; never from hardcoded values
    - Validate `GATE_PROVIDER` is one of `openai`, `anthropic`, `local`; raise a config error naming the invalid value and accepted values otherwise
    - Validate that each enabled platform and the selected gate provider has its required credential present; raise a config error naming the missing credential and its owner before any collection work
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5_

  - [ ]* 1.3 Write unit tests for config loader
    - Test missing-credential, invalid `GATE_PROVIDER`, and happy-path cases
    - Assert no credential value is read from source literals
    - _Requirements: 8.2, 8.4, 8.5_

- [x] 2. Core data models (shared schema)
  - [x] 2.1 Implement pydantic models for the shared schema
    - Define `EngagementMetrics`, `Post`, `Comment`, `EvidenceItem`, `GateResult`, and `JobConfig` as pydantic models with the fields and enums from the design (platform enum, discovery_tier enum, gate.status enum, stance enum)
    - Define `Analysis` block type referenced by `Comment.analysis` (nullable)
    - Enforce field-level validation: non-negative `depth`, enum membership, nullable fields as specified
    - _Requirements: 3.1, 3.3, 3.6, 3.7_

  - [x] 2.2 Implement JobConfig validation rules
    - Validate `max_posts_per_keyword`, `max_comments_per_post`, `comment_depth`, `max_searches` are non-negative integers; validate `date_from <= date_to`; raise a config error naming the invalid field and do not begin collection
    - Validate `output_formats` subset of {json, csv, sqlite} and `platforms` subset of the platform enum
    - _Requirements: 4.1, 4.9_

  - [ ]* 2.3 Write unit tests for model validation
    - Test invalid JobConfig fields (negative caps, inverted date range) raise config errors
    - Test enum rejection and non-negative depth enforcement
    - _Requirements: 3.7, 4.9_

- [x] 3. Normalization layer
  - [x] 3.1 Implement timestamp and record_id utilities
    - Convert platform-specific timestamps to ISO 8601 UTC strings
    - Generate `record_id` as `"{platform}_{native_id}"`
    - _Requirements: 3.2, 3.3_

  - [x] 3.2 Implement text cleaning and PII redaction
    - Strip HTML tags and markdown markup so `body` contains no HTML/markdown control characters
    - Redact email-address and phone-number substrings in `body` with a redaction placeholder before records are written
    - _Requirements: 3.4, 11.1_

  - [x] 3.3 Implement platform-agnostic Post/Comment mapping
    - Map raw platform objects into `Post`/`Comment` with standardized names; retain original response in `raw_platform_data`
    - Set `Comment.post_record_id` to parent `Post.record_id`; set `depth` with 0 = top-level
    - On unmappable objects, skip, log a warning identifying the object, and continue
    - Attach `discovery_tier`, `sample_method`, and `keyword_match` placeholders for the sampling layer to populate
    - _Requirements: 3.1, 3.5, 3.6, 3.7, 3.8_

  - [ ]* 3.4 Write property test for timestamp validity
    - **Property 2: Timestamp Validity (ISO 8601 UTC)** — all `published_at`/`collected_at` are valid ISO 8601 UTC strings
    - **Validates: Requirements 3.11, 3.2**

  - [ ]* 3.5 Write property test for record_id format and PII redaction
    - **Property 3: No PII Leakage** — normalized `body` contains no email or phone substrings
    - **Validates: Requirements 11.1, 3.4**

  - [ ]* 3.6 Write unit tests for mapping and skip-on-unmappable
    - Test HTML/markdown stripping, parent linkage, depth assignment, and warning-and-continue on malformed objects
    - _Requirements: 3.4, 3.6, 3.7, 3.8_

- [x] 4. Storage layer
  - [x] 4.1 Implement JSONL, CSV, and SQLite writers
    - Write records to each format listed in `JobConfig.output_formats`, only to `JobConfig.output_dir`
    - Partition output by platform identifier + UTC calendar day (YYYY-MM-DD) of `collected_at`
    - _Requirements: 9.1, 9.4, 4.8_

  - [x] 4.2 Implement dedup, manifest, and write-failure safety
    - Deduplicate by `record_id`, keeping the most recent `collected_at`; on tie, keep the version processed last
    - Write a run manifest (job id, UTC start/end, total records, output file paths + formats, per-partition counts)
    - On any write failure, abort the write, leave no partial file, and return an error naming the file and partition
    - Set output file permissions to owner read/write only
    - _Requirements: 9.2, 9.3, 9.5, 9.7, 10.10, 11.4_

  - [ ]* 4.3 Write property test for record_id uniqueness
    - **Property 4: record_id Uniqueness** — no two stored records share a `record_id`
    - **Validates: Requirements 9.2, 9.3**

  - [ ]* 4.4 Write property test for valid output file structure
    - **Property 6: Valid Output File Structure** — every output file parses cleanly in its declared format (JSONL line-parseable, CSV uniform field count, SQLite valid DB with record table)
    - **Validates: Requirements 9.6**

  - [ ]* 4.5 Write unit tests for dedup tie-break and write-failure rollback
    - Test collected_at tie-break and no-partial-file-on-failure behavior
    - _Requirements: 9.3, 9.7_

- [x] 5. Checkpoint — foundation
  - Ensure all tests pass, ask the user if questions arise.

- [x] 6. Platform adapters
  - [x] 6.1 Define the adapter interface
    - Define a common adapter protocol: accepts keywords/browse directives and a quota/rate context, yields raw platform objects for normalization
    - _Requirements: 1.7_

  - [x] 6.2 Implement Hacker News adapter (no auth)
    - Fetch story metadata and full comment trees via the Algolia HN Search API without authentication
    - Support keyword search and Tier 2 front-page / ask browse
    - _Requirements: 1.4, 1.7_

  - [ ]* 6.3 Write unit tests for HN adapter field mapping
    - Test against fixture API responses for metadata and comment-tree mapping
    - _Requirements: 1.4_

  - [x] 6.4 Implement Reddit adapter (PRAW)
    - Collect post metadata and comment trees via PRAW using OAuth2 client credentials; honor configurable comment depth
    - Support keyword search and Tier 2 hot/top browse of curated subreddits
    - _Requirements: 1.3, 1.7_

  - [ ]* 6.5 Write unit tests for Reddit adapter field mapping
    - Test metadata and comment-tree mapping against fixtures
    - _Requirements: 1.3_

  - [x] 6.6 Implement YouTube adapter (Data API v3) with quota accounting
    - Collect video metadata and comment threads via `commentThreads.list`/`comments.list`; keyword search via `search.list`
    - Maintain running quota_unit total; reserve 100 units per `search.list`, cap job at 10,000 units/day; halt `search.list` when remaining < 100 while continuing 1-unit comment fetches until budget hits zero; resume after daily reset
    - Use `videos.list` (1 unit) rather than `search.list` for Tier 2 browse enumeration
    - _Requirements: 1.1, 1.7, 5.1, 5.2, 5.3, 5.4, 5.5, 5.6_

  - [ ]* 6.7 Write unit tests for YouTube quota budgeting
    - Test reservation, halt-at-<100, continue-cheap-fetches, and browse-prefers-videos.list logic
    - _Requirements: 5.1, 5.3, 5.4, 5.6_

  - [x] 6.8 Implement X/Twitter adapter (API v2)
    - Collect tweet content and author metadata via X API v2 bearer token; collect replies associated by `conversation_id`
    - _Requirements: 1.2, 1.7_

  - [ ]* 6.9 Write unit tests for X/Twitter adapter field mapping
    - Test tweet/author/reply mapping against fixtures
    - _Requirements: 1.2_

  - [x] 6.10 Implement LinkedIn adapter stub (disabled by default)
    - Default to disabled; when disabled and requested, reject with an error indicating ToS review pending without fetching; when enabled, record outcome success/unavailable
    - _Requirements: 1.5, 1.6, 11.7, 11.8_

  - [ ]* 6.11 Write unit tests for LinkedIn disabled-by-default behavior
    - Test reject-on-request-while-disabled and skip-when-absent
    - _Requirements: 1.6, 11.7, 11.8_

- [x] 7. Checkpoint — adapters
  - Ensure all tests pass, ask the user if questions arise.

- [x] 8. Three-tier hybrid sampling
  - [x] 8.1 Implement Tier 1 (seed) and Tier 2 (browse) tagging
    - Tier 1: collect using `JobConfig.keywords`, tag `discovery_tier="seed"`, set `keyword_match` to matched seed terms
    - Tier 2: collect from platform-native browse with no keyword filter, tag `discovery_tier="browse"`, set `keyword_match=[]`
    - Set `sample_method` on every record identifying the specific collection method
    - _Requirements: 2.1, 2.2, 2.7, 2.8, 2.9, 2.10_

  - [x] 8.2 Implement Tier 3 snowball expansion with human-approval gate
    - Derive candidate terms from already-collected records via TF-IDF/frequency analysis; present the list for human review
    - Do not issue any Tier 3 collection call until each candidate is approved/rejected; if none approved, record the outcome and continue without aborting
    - Tag Tier 3 records `discovery_tier="snowball"` with `keyword_match` set to matched approved terms
    - _Requirements: 2.3, 2.4, 2.5, 2.6, 2.9_

  - [ ]* 8.3 Write property test for keyword-match traceability
    - **Property 7: Keyword Match Traceability** — every record has a non-empty `keyword_match` or a non-"seed" `discovery_tier`
    - **Validates: Requirements 11.6, 2.9, 2.10**

  - [ ]* 8.4 Write unit tests for tier tagging and snowball gate
    - Test tier/sample_method tagging and the no-Tier-3-until-approved and none-approved-continue paths
    - _Requirements: 2.5, 2.6, 2.8_

- [x] 9. Orchestrator
  - [x] 9.1 Implement JobConfig-driven fan-out and caps enforcement
    - Dispatch to enabled adapters; skip platforms absent from `JobConfig.platforms` without needing their credentials
    - Enforce `max_posts_per_keyword`, `max_comments_per_post`, `max_searches`, and the `comment_depth` retention bound; apply date-range and language filters (exclude records with undeterminable language when a filter is set)
    - _Requirements: 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.10, 4.11, 1.8_

  - [x] 9.2 Implement per-adapter rate limiting
    - Enforce a configurable per-adapter max rate (default <= 1 req/s and <= 60 req / 60s window); delay rather than issue when the next request would exceed the limit
    - Exclude LinkedIn from dispatched work while disabled
    - _Requirements: 11.2, 11.3, 11.7_

  - [x] 9.3 Implement retry/back-off and graceful degradation
    - 429: exponential back-off with jitter, max 5 attempts, capped delay (tenacity)
    - OAuth expiry: bounded token refresh; if auth cannot be restored, log and abort that adapter only
    - Comments disabled: record post with comment_count 0, skip comment fetch
    - Malformed/missing-field responses: warn, skip record, continue
    - Network timeout: retry up to 3 times, then mark adapter degraded in run outcome
    - YouTube quota exhausted: halt search.list, continue cheap fetches until reset
    - On single-platform failure, continue remaining platforms and record the failed platform in the run outcome
    - _Requirements: 1.10, 10.1, 10.2, 10.3, 10.4, 10.5, 10.6, 10.8, 10.9_

  - [x] 9.4 Implement batch run outcome and referential-integrity / orphan reporting
    - Verify every `Comment.post_record_id` matches a `Post.record_id` in the same batch; flag orphans in the run outcome
    - _Requirements: 3.9, 3.10_

  - [ ]* 9.5 Write property test for comment-post referential integrity
    - **Property 1: Comment-Post Referential Integrity** — every `Comment.post_record_id` is in the batch's `Post` record_ids
    - **Validates: Requirements 3.9**

  - [ ]* 9.6 Write property test for comment depth bound
    - **Property 5: Comment Depth Within Bound** — no retained `Comment.depth` exceeds `JobConfig.comment_depth`
    - **Validates: Requirements 4.4**

  - [ ]* 9.7 Write unit tests for caps, rate limiting, and degradation paths
    - Test cap enforcement, rate-limit delay, single-platform-failure continuation, and comments-disabled handling
    - _Requirements: 4.2, 4.3, 4.5, 10.3, 10.4, 1.10_

- [x] 10. Checkpoint — collection pipeline
  - Ensure all tests pass, ask the user if questions arise.

- [x] 11. Phase 0 Relevance & Opinion Gate
  - [x] 11.1 Implement Stage 1 deterministic pre-filter
    - Drop a comment when: trimmed length < 3 chars, no alphabetic characters, or body is solely a URL or @-mention with no other words
    - On drop, set `gate.status="dropped_prefilter"` and record the specific heuristic condition that fired
    - _Requirements: 6.1, 6.2_

  - [x] 11.2 Implement pluggable LLM gate provider (Stage 2)
    - Provider abstraction selected by `GATE_PROVIDER` (openai / anthropic / local); temperature 0; record model name + prompt version in `gate_model`
    - Return `is_opinion`, `stance` (positive/negative/in-between), and `evidence[]`; if not opinion, set `gate.status="dropped_llm"`
    - Each `EvidenceItem.verbatim_span` must be an exact substring of the comment body, with `normalized_claim` and a stance
    - On LLM failure after bounded retries, set `gate.status="error"` and retain for re-processing
    - _Requirements: 6.3, 6.4, 6.5, 6.9, 8.3, 10.7_

  - [x] 11.3 Implement Stage 3 human-review sampler
    - Produce a stratified sample of at least 100 gate decisions (or all if fewer), stratified across gate.status values and platform, for human labeling
    - _Requirements: 6.6_

  - [x] 11.4 Implement Gate Report and non-destructive retention
    - Never delete a collected comment; retain every comment with a gate.status in {kept, dropped_prefilter, dropped_llm, error}
    - Produce a per-job Gate Report: overall kept vs dropped %, breakdown by stage_dropped, drop rates by platform / subreddit-channel / discovery_tier / sample_method, and a drop-reason frequency table
    - _Requirements: 6.7, 6.8_

  - [ ]* 11.5 Write property test for no-comment-dropped retention
    - **Property 8: No Comment Dropped From Dataset** — every collected comment retains a valid gate.status
    - **Validates: Requirements 6.7**

  - [ ]* 11.6 Write unit tests for pre-filter heuristics and evidence substring rule
    - Test each Stage 1 condition and the verbatim_span exact-substring constraint
    - _Requirements: 6.1, 6.5_

- [x] 12. Post-collection deterministic NLP pipeline
  - [x] 12.1 Implement Phase 1 topic/evidence discovery
    - Add analysis-pipeline deps (`spacy` + `en_core_web_sm`, `scikit-learn`, `hdbscan`, `gensim`, `vaderSentiment`, `afinn`)
    - Process only comments with `gate.status=kept`; cluster `normalized_claim` spans per stance with TF-IDF + HDBSCAN; fall back to K-Means when HDBSCAN yields no cluster (<2 spans or all noise)
    - Run LDA in parallel as cross-validation; flag spans where LDA topic disagrees with the TF-IDF/HDBSCAN cluster for human review
    - Extract ORG/PRODUCT/GPE/LAW/EVENT entities via spaCy NER; emit `TopicBucket` outputs; use no LLM-generated categories
    - _Requirements: 7.1, 7.4, 7.5, 7.6, 7.7, 7.8, 7.13_

  - [x] 12.2 Implement Phase 2 sentiment reason scoring
    - Compute deterministic VADER + AFINN scores; extract (aspect, opinion_word) pairs via spaCy dependency parsing against the aspect taxonomy
    - Flip polarity when a negation arc is detected; emit `AspectSentiment[]`
    - Populate the `analysis` block iff gate.status is kept; leave it absent otherwise
    - _Requirements: 7.2, 7.3, 7.9, 7.10, 7.11, 7.13_

  - [x] 12.3 Implement Phase 3 human-review CSV workflow
    - Export candidate buckets to CSV; import annotator decisions (`approved_label`/`merge_into`/`notes`); write `bucket_annotations.json` while preserving original auto-labels
    - _Requirements: 7.12_

  - [ ]* 12.4 Write property test for analysis-only-on-kept
    - **Property 9: Analysis Only On Kept Comments** — a comment has a populated analysis block iff its gate.status is kept
    - **Validates: Requirements 7.2, 7.3**

  - [ ]* 12.5 Write property test for pipeline determinism
    - Running the pipeline twice over identical kept comments with identical config yields identical cluster assignments, sentiment scores, and aspect/opinion pairs
    - **Validates: Requirements 7.14**

  - [ ]* 12.6 Write unit tests for HDBSCAN fallback and negation flip
    - Test K-Means fallback trigger and negation-arc polarity flip
    - _Requirements: 7.5, 7.11_

- [x] 13. Checkpoint — gate and analysis
  - Ensure all tests pass, ask the user if questions arise.

- [x] 14. AWS CDK infrastructure
  - [x] 14.1 Scaffold the CDK (Python) app and stack
    - Add `aws-cdk-lib` + `constructs` and `boto3`; create the CDK app entry and a single stack module under `infra/`
    - Define deployment config inputs: `COLLECT_SCHEDULE`, `REAPER_SCHEDULE`, `MAX_DATA_BYTES`/`MAX_RECORDS`, `MAX_DAYS`, `NOTIFY_EMAIL`, `S3_BUCKET_NAME`
    - _Requirements: 12.1_

  - [x] 14.2 Define S3 bucket, Secrets Manager, and least-privilege IAM
    - Versioned S3 bucket with `RemovalPolicy.RETAIN`; manifest prefix for run manifest + cumulative volume counter
    - Store platform/LLM credentials in Secrets Manager or encrypted Lambda env (never in CDK source)
    - Scope execution roles least-privilege: read own secrets, write only own S3 prefix; reaper may toggle schedules and publish SNS
    - _Requirements: 12.5, 12.6, 13.1, 13.3, 13.4, 13.5, 14.2_

  - [x] 14.3 Implement Collector Lambda and EventBridge schedule
    - Collector Lambda triggered by `COLLECT_SCHEDULE`; each invocation runs exactly one quota-bounded batch honoring JobConfig caps + YouTube quota, writes S3 output partitioned by platform + UTC date, updates cumulative `record_count`/`volume_bytes`, then exits
    - Support the same container running as an ECS Fargate scheduled task fallback when a batch would exceed the Lambda duration limit
    - _Requirements: 12.2, 12.3, 12.4, 12.7, 13.2, 13.3_

  - [x] 14.4 Implement Reaper Lambda self-destruct logic
    - Reaper Lambda triggered by `REAPER_SCHEDULE`; evaluate cumulative volume against `MAX_DATA_BYTES`/`MAX_RECORDS` (primary) and elapsed days against `MAX_DAYS` (backstop)
    - On first threshold reached, disable the collector EventBridge schedule; preserve the S3 bucket and data; publish SNS notification to `NOTIFY_EMAIL`
    - _Requirements: 14.4, 14.5, 14.6, 14.7, 14.8, 14.9_

  - [x] 14.5 Implement manual destroy and confirmed force-delete path
    - `cdk destroy` removes compute, schedules, IAM, and notification resources in one command while retaining the bucket by default
    - Provide an explicit operator-confirmed force path that empties and deletes the bucket, never automatic
    - _Requirements: 14.1, 14.2, 14.3_

  - [ ]* 14.6 Write property test for S3 data survives teardown
    - **Property 10: S3 Data Survives Teardown** — automatic self-destruct removes only compute/schedules; bucket and object count unchanged
    - **Validates: Requirements 13.5, 14.7**

  - [ ]* 14.7 Write property test for self-destruct fires on first threshold
    - **Property 11: Self-Destruct Fires On First Threshold** — collector disabled iff volume_bytes >= MAX_DATA_BYTES or record_count >= MAX_RECORDS or elapsed_days >= MAX_DAYS
    - **Validates: Requirements 14.6, 14.9**

  - [ ]* 14.8 Write unit tests for CDK synthesis assertions
    - Assert bucket retain policy, least-privilege role scoping, and both schedules synthesize correctly
    - _Requirements: 12.6, 14.2_

- [x] 15. Integration and end-to-end wiring
  - [x] 15.1 Wire a single-keyword single-platform end-to-end run
    - Compose config -> orchestrator -> HN adapter -> normalization -> gate -> storage into one entry point; verify output structure and record counts with recorded VCR cassettes (no live API calls)
    - _Requirements: 1.4, 1.7, 9.1, 9.5_

  - [ ]* 15.2 Write integration test for local S3 sync retrieval verification
    - Simulate `aws s3 sync` against a local/mocked bucket and verify the full dataset round-trips to local storage with partitioning intact
    - _Requirements: 13.2, 13.3_

- [x] 16. Final checkpoint
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional (tests and stretch verification) and can be skipped for a faster MVP.
- The zero-cost MVP path is Hacker News (no key) + Reddit (free key) + a local LLM gate; this runs the full pipeline end-to-end with no paid API.
- Each task references specific requirement acceptance criteria for traceability.
- All 11 correctness properties from the design are implemented as hypothesis property tests, placed next to the code they validate.
- Checkpoints provide incremental validation points between major areas.

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1"] },
    { "id": 1, "tasks": ["1.2", "2.1"] },
    { "id": 2, "tasks": ["1.3", "2.2", "3.1", "3.2"] },
    { "id": 3, "tasks": ["2.3", "3.3", "4.1"] },
    { "id": 4, "tasks": ["3.4", "3.5", "3.6", "4.2", "6.1"] },
    { "id": 5, "tasks": ["4.3", "4.4", "4.5", "6.2", "6.4", "6.6", "6.8", "6.10"] },
    { "id": 6, "tasks": ["6.3", "6.5", "6.7", "6.9", "6.11", "8.1"] },
    { "id": 7, "tasks": ["8.2", "9.1"] },
    { "id": 8, "tasks": ["8.3", "8.4", "9.2", "9.3"] },
    { "id": 9, "tasks": ["9.4", "11.1", "11.2"] },
    { "id": 10, "tasks": ["9.5", "9.6", "9.7", "11.3", "11.4"] },
    { "id": 11, "tasks": ["11.5", "11.6", "12.1", "12.2"] },
    { "id": 12, "tasks": ["12.3", "12.4", "12.5", "12.6", "14.1"] },
    { "id": 13, "tasks": ["14.2"] },
    { "id": 14, "tasks": ["14.3", "14.4", "14.5"] },
    { "id": 15, "tasks": ["14.6", "14.7", "14.8", "15.1"] },
    { "id": 16, "tasks": ["15.2"] }
  ]
}
```
