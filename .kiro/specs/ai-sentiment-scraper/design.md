# Design Document: AI Sentiment Scraper

## Overview

The AI Sentiment Scraper is a multi-platform data collection system that gathers posts and comment threads from YouTube, X (Twitter), Reddit, Hacker News, and optionally LinkedIn. Its primary purpose is to collect public discourse -- with emphasis on comment-level data -- about AI and AI data centers, capturing the *reasons and rationales* behind people's sentiments.

The system uses a **three-tier hybrid sampling strategy** (neutral seed keywords, platform-native browse, and snowball vocabulary expansion) to reduce the selection bias that comes from hand-picking search terms. After collection, comments pass through a **relevance/opinion gate** and a **deterministic NLP pipeline** that surfaces why people hold their views. Each platform adapter normalizes collected data into a shared schema before writing to structured output (JSON Lines, CSV, or SQLite).

## Architecture

The system is organized into four layers: Platform Adapters (per-source data fetching), a Normalization Layer (common schema mapping), an Orchestrator (job scheduling and coordination), and a Storage Layer (output serialization). A separate post-collection analysis pipeline runs afterward.

```mermaid
graph TD
    CFG[Config / Keywords] --> ORCH[Orchestrator]
    ORCH --> YT[YouTube Adapter]
    ORCH --> XA[X/Twitter Adapter]
    ORCH --> RD[Reddit Adapter]
    ORCH --> HN[Hacker News Adapter]
    ORCH --> LI[LinkedIn Adapter - optional]
    YT --> NORM[Normalization Layer]
    XA --> NORM
    RD --> NORM
    HN --> NORM
    LI --> NORM
    NORM --> STORE[Storage Layer]
    STORE --> OUT[JSONL / CSV / SQLite]
    OUT --> GATE[Phase 0: Relevance/Opinion Gate]
    GATE --> NLP[Phases 1-3: NLP + Human Review]
```

## Components and Interfaces

### Orchestrator

**Purpose**: Entry point for scrape jobs. Reads the keyword configuration, dispatches tasks to each platform adapter, handles rate limiting and retry logic, and coordinates output writing. Treats `search.list`-style calls as the limiting factor when budgeting a job (see YouTube Quota Cost Model).

### Platform Adapters

Each adapter is responsible for one platform. It accepts a list of search keywords (and/or browse directives) and returns raw platform-specific data objects that are then passed to the normalization layer.

#### YouTube Adapter
- **API**: YouTube Data API v3
- **Auth**: API key (search, metadata, public comments) or OAuth 2.0
- **Data**: video metadata (title, description, channel, view/like/comment counts) and comment threads via `commentThreads.list`
- **Search approach**: `search.list` by keyword plus Tier 2 browse via `videos.list` on category/channel enumeration

#### X / Twitter Adapter
- **API**: X API v2 (Basic or higher tier required for search)
- **Auth**: Bearer token (app-only)
- **Data**: tweet text, author, engagement metrics; replies via `conversation_id`
- **Search approach**: `GET /2/tweets/search/recent` (7-day window on Basic) or `search/all` (Academic/Pro for full archive)

#### Reddit Adapter
- **API**: PRAW over Reddit's official API
- **Auth**: OAuth2 client credentials (script app type)
- **Data**: post metadata and full comment trees with configurable depth
- **Approach**: keyword search plus Tier 2 browse of curated subreddits sorted by hot/top

#### Hacker News Adapter
- **API**: Algolia HN Search API (public, no auth)
- **Data**: story metadata and full comment trees via `/items/{id}`
- **Approach**: keyword search plus Tier 2 front-page / ask browse

#### LinkedIn Adapter *(Optional / disabled by default)*
- **Status**: severe API restrictions; general scraping is against ToS. Flagged optional; never blocks the pipeline.

### Normalization Layer

Maps each platform's raw objects into the common `Post` and `Comment` schemas: standardizes field names, normalizes timestamps to ISO 8601 UTC, strips HTML/markdown, assigns a globally unique `record_id`, and attaches `discovery_tier`, `sample_method`, and `keyword_match`.

### Storage Layer

Serializes normalized records to JSON Lines, CSV, and/or SQLite. Deduplicates by `record_id`, partitions output by platform and date, and maintains a run manifest.

## API Keys & Prerequisites

All credentials load from environment variables or a `.env` file -- never hardcoded. Disable any platform in `JobConfig.platforms` to skip its setup.

### Platform Credentials

| Platform | Where | Type | Cost | Env vars |
|---|---|---|---|---|
| YouTube | Google Cloud Console -> enable "YouTube Data API v3" -> API key | API key | Free, 10,000 units/day. **Search is the limiter** (100 units each); comments cheap (1 unit / 100 comments) | `YOUTUBE_API_KEY` |
| X / Twitter | developer.x.com -> Project + App -> keys | Bearer token (app-only) | **Paid.** Free tier has no search; Basic (~$200/mo) = 7-day search; Pro/Enterprise = full archive | `X_BEARER_TOKEN` |
| Reddit | reddit.com/prefs/apps -> create app -> type "script" | OAuth2 client credentials | Free within 60 req/min | `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`, `REDDIT_USER_AGENT` |
| Hacker News | nothing to sign up for | None (public API) | Free | none |
| LinkedIn | LinkedIn Developer portal (partner approval) | OAuth2 (partner) | Not granted for general scraping | none |

### LLM Gate Credentials (Phase 0)

Choose ONE provider. Set `GATE_PROVIDER` to select it at runtime.

| Option | Where | Model | Cost | Env vars |
|---|---|---|---|---|
| A. OpenAI | platform.openai.com | `gpt-4o-mini` | Pay-per-token; scales with comments surviving Stage 1 | `GATE_PROVIDER=openai`, `OPENAI_API_KEY` |
| B. Anthropic | console.anthropic.com | Claude Haiku | Pay-per-token | `GATE_PROVIDER=anthropic`, `ANTHROPIC_API_KEY` |
| C. Local | Ollama + pulled model | `llama3.1` / `mistral` | Free; needs hardware; fully private | `GATE_PROVIDER=local`, `LOCAL_LLM_ENDPOINT`, `LOCAL_LLM_MODEL` |

**Zero-cost starting point**: enable Hacker News (no key) and Reddit (free key), use a local LLM for the gate. Runs the full pipeline end-to-end with no paid API.

## Data Models

### Post (Normalized)

```
Post
  record_id         : string        # "{platform}_{native_id}", globally unique
  platform          : enum          # youtube | twitter | reddit | hackernews | linkedin
  native_id         : string
  url               : string
  title             : string | null # null for tweets
  body              : string | null
  author_name       : string
  author_id         : string | null
  published_at      : datetime (ISO 8601 UTC)
  collected_at      : datetime (ISO 8601 UTC)
  keyword_match     : string[]      # empty for browse-tier posts
  discovery_tier    : enum          # seed | browse | snowball
  sample_method     : string        # keyword_search | subreddit_hot | channel_browse | hn_frontpage | etc.
  engagement        : EngagementMetrics
  comment_count     : int | null
  language          : string | null
  raw_platform_data : object
```

### Comment (Normalized)

```
Comment
  record_id         : string
  platform          : enum
  native_id         : string
  post_record_id    : string        # FK -> Post.record_id
  parent_comment_id : string | null
  depth             : int           # 0 = top-level
  body              : string
  author_name       : string
  author_id         : string | null
  published_at      : datetime (ISO 8601 UTC)
  collected_at      : datetime (ISO 8601 UTC)
  engagement        : EngagementMetrics
  gate              : GateResult     # relevance/opinion gate output (Phase 0)
  analysis          : Analysis | null # populated only if gate.status = kept
  raw_platform_data : object
```

### GateResult

```
GateResult
  status          : enum    # kept | dropped_prefilter | dropped_llm | error
  stage_dropped   : enum    # prefilter | llm | null (null when kept)
  drop_reason     : string  # heuristic name or LLM rationale
  is_opinion      : bool
  stance          : enum    # positive | negative | in-between | null
  evidence        : EvidenceItem[]   # empty unless is_opinion
  gate_model      : string  # model name + prompt version
  gate_confidence : float

EvidenceItem
  verbatim_span   : string  # exact quote from the comment (auditable)
  normalized_claim: string  # short paraphrase (used for clustering)
  stance          : enum    # positive | negative | in-between
```

### EngagementMetrics

```
EngagementMetrics
  likes | dislikes | replies | shares | views | score : int | null
```

### JobConfig

```
JobConfig
  keywords              : string[]
  platforms             : enum[]
  max_posts_per_keyword : int
  max_comments_per_post : int
  comment_depth         : int
  max_searches          : int        # cap on paid/quota-limited search calls
  date_from / date_to   : date | null
  language_filter       : string | null
  output_formats        : enum[]     # json | csv | sqlite
  output_dir            : string
```

## Sampling Strategy & Bias Reduction

Purely keyword-driven sampling introduces selection bias. A three-tier hybrid approach drives discovery as much by community engagement as by our assumptions.

### Tier 1 -- Neutral Seed Keywords
Smallest set of terms people use regardless of opinion: product names (ChatGPT, Gemini, Claude), category labels (artificial intelligence, machine learning, LLM), infrastructure terms (data center, GPU cluster, Nvidia), company names (OpenAI, Anthropic). No opinion-loaded phrases.

### Tier 2 -- Platform-Native Browse (No Keywords)
Each adapter also collects from community-curated feeds with no keyword filter: YouTube category/channel browse via `videos.list`, Reddit hot/top on curated subreddits, HN front page and ask stories, X recent search (API-limited).

### Tier 3 -- Snowball Vocabulary Expansion
1. Run Tier 1 + Tier 2 to collect an initial batch (~5,000-10,000 comments).
2. Extract top 50-100 emergent non-seed terms via TF-IDF / frequency analysis.
3. Human reviews candidate terms and removes any that introduce directional bias.
4. Re-run with approved terms; records tagged `snowball` in `discovery_tier`.

### Bias Documentation
Every record carries `discovery_tier`, `keyword_match`, and `sample_method` so downstream analysis can stratify or weight results. Even with these mitigations, the sample is limited to people who post publicly on these platforms during the collection window -- it is not representative of the general population.

## Phase 0 -- Relevance & Opinion Gate

Before categorization, decide per comment: (1) does it express an opinion about AI/data centers, (2) its stance, and (3) the evidence given. Lexicon methods are too weak here, so we use a hybrid cascade. **No comment is ever deleted** -- dropped comments are retained and tagged for retention statistics.

### Stage 1 -- Deterministic Pre-Filter (cheap)
Fast heuristics drop obvious noise (empty, emoji-only, spam, no AI/DC keyword or entity in comment or parent post). Dropped -> `status = dropped_prefilter` with the heuristic that fired.

### Stage 2 -- LLM on Survivors (the hard call)
For each survivor, an LLM (temperature 0, versioned prompt) returns:
1. **is_opinion** -- if false, tag `status = dropped_llm` and stop.
2. **stance** -- positive | negative | in-between.
3. **evidence[]** -- the reasons given; a comment can yield multiple items, each with `verbatim_span` (exact quote), `normalized_claim` (paraphrase), and its own stance.

### Stage 3 -- Human Review of the Gate
A stratified sample of gate decisions (kept and dropped) is human-labeled to measure precision/recall and detect drift. The labeled sample doubles as evaluation ground-truth.

### Gate Report (per job)
Retention is data, not waste. Each job produces: overall kept vs dropped %, breakdown by `stage_dropped`, drop rate segmented by platform / subreddit-channel / `discovery_tier` / `sample_method`, and a drop-reason frequency table.

Only comments with `gate.status = kept` flow into Phase 1, which clusters the `normalized_claim` evidence spans (not raw text), separately per stance.

## Post-Collection Analysis Pipeline

After the gate, kept comments pass through a deterministic NLP pipeline. LLM-generated categories are deliberately avoided here (the LLM is used only in the Phase 0 gate).

### Phase 1 -- Topic / Evidence Discovery
Clusters the `normalized_claim` evidence spans per stance.
- **TF-IDF + HDBSCAN** (preferred; K-Means fallback). Clusters auto-labelled from top-5 TF-IDF terms.
- **LDA** in parallel as a cross-validation signal; coherence score (Cv) selects K; disagreements flagged for review.
- **spaCy NER** extracts ORG / PRODUCT / GPE / LAW / EVENT entities as structured tags.
- Output per cluster -- `TopicBucket`: bucket_id, auto_label, method, comment_ids, top_terms, example comments, coherence_score.

### Phase 2 -- Sentiment Reason Scoring
- **VADER + AFINN** lexicon scoring: compound score, pos/neg/neutral ratios, top driving words. Fully deterministic.
- **ABSA** via spaCy dependency parsing: extract (aspect, opinion_word) pairs matching a known aspect taxonomy (Energy & Environment, Labor & Economy, Safety & Alignment, Privacy & Surveillance, Creativity & Autonomy, Regulation & Policy, Infrastructure Cost). Negation detection flips polarity via `neg` arcs.
- Output per comment -- `AspectSentiment[]`: aspect_term, aspect_category, opinion_word, polarity, negated, sentence_span.

### Phase 3 -- Human Review Interface
CSV-based workflow: export candidate buckets, annotator fills `approved_label` / `merge_into` / `notes`, import writes `bucket_annotations.json` mapping comment_ids to final labels. Original auto-labels preserved; no data destroyed.

### Analysis Pipeline Dependencies

| Dependency | Purpose |
|---|---|
| `spacy` + `en_core_web_sm` | Dependency parsing, NER, tokenization |
| `scikit-learn` | TF-IDF vectorization, K-Means fallback |
| `hdbscan` | Density-based clustering (primary) |
| `gensim` | LDA topic modeling, coherence scoring |
| `vaderSentiment` | Social-media sentiment scoring |
| `afinn` | Word-level sentiment intensity |
| `openai` / `anthropic` / `ollama` | LLM client for the Phase 0 gate (pick one) |
| `matplotlib` / `wordcloud` | Optional visualizations for human review |

## AWS Deployment & Lifecycle

Because API rate limits force collection to run in small batches over days rather than in one pass, the system deploys as a scheduled, serverless batch pipeline on AWS. It is defined entirely as Infrastructure-as-Code using **AWS CDK (Python)** so the whole stack can be stood up or torn down with one command.

`mermaid
graph TD
    EB[EventBridge Schedule<br/>every N hours] --> CL[Collector Lambda]
    CL --> API[Platform + LLM Gate APIs]
    CL --> S3[(S3 Bucket<br/>JSONL / CSV output)]
    CL --> META[S3 run manifest + volume counter]
    EBR[EventBridge Schedule<br/>daily] --> RL[Reaper Lambda]
    META --> RL
    RL -->|threshold reached| DIS[Disable collector schedule]
    RL -->|notify| SNS[SNS / Email: data ready to pull]
    S3 -. preserved .-> PULL[aws s3 sync -> local]

### Compute: Scheduled Lambda

- **Collector Lambda**: triggered by an **EventBridge** schedule (e.g. every N hours). Each invocation runs one quota-bounded collection batch using the same JobConfig limits defined for local runs, writes output to S3, updates a cumulative volume counter, and exits. Pay-per-invocation keeps cost near zero.
- **Batch sizing**: each run respects the per-platform rate limits and the YouTube quota budget. Spreading many small runs across days is how the system stays within API limits while still accumulating a large dataset.
- **Fallback**: if a single batch ever exceeds the Lambda 15-minute limit, the same container image can run as an **ECS Fargate scheduled task** instead. Lambda is the default.

### Storage: S3

- Normalized output (JSON Lines / CSV) is written to a dedicated **S3 bucket**, partitioned by platform and UTC date exactly as in the local Storage Layer.
- A small `_manifest/` prefix holds the run manifest and a cumulative `volume_bytes` / `record_count` counter that the reaper reads.
- The bucket is **versioned and retained** across teardown of compute resources, so collected data is never lost to the self-destruct logic.

### Data Retrieval (local / zero-cost pull)

- Pull everything to local storage with a single command: `aws s3 sync s3://<bucket> ./output`.
- Text data at this scale typically stays within the S3 free tier (5 GB) and incurs negligible egress. Once pulled and verified locally, the bucket can be emptied via the manual destroy switch.

### Teardown: Two Layers

**1. Manual destroy switch** -- because the stack is CDK, `cdk destroy` tears down the entire stack (Lambdas, schedules, IAM roles, SNS) in one command. By default the S3 bucket is **retained** (CDK `RemovalPolicy.RETAIN`) so data survives; a separate explicit `--force` path empties and deletes the bucket only when the operator confirms the data has been pulled.

**2. Automatic self-destruct (data-volume primary, days backstop)** -- a separate **Reaper Lambda** on a daily EventBridge schedule evaluates two thresholds from configuration:
- `MAX_DATA_BYTES` / `MAX_RECORDS` -- the **primary** trigger; expected to be hit first.
- `MAX_DAYS` -- a **generous backstop** in case collection stalls below the data threshold.

When **either** threshold is reached (whichever comes first), the reaper:
1. Disables the collector EventBridge schedule so no further collection runs.
2. Optionally deletes the collector Lambda / compute to stop all spend.
3. **Preserves the S3 bucket and its data.**
4. Publishes an **SNS notification** ("collection complete -- data ready to pull; bucket retained") so the operator knows to run the sync and, afterward, the manual destroy.

This separation is deliberate: automatic logic halts *spend* and *collection*, but final deletion of the *data* is always a human-confirmed manual step, so the self-destruct can never erase results before they are retrieved.

### Deployment Configuration

| Setting | Purpose |
|---|---|
| `COLLECT_SCHEDULE` | EventBridge rate for the collector Lambda (e.g. `rate(4 hours)`) |
| `REAPER_SCHEDULE` | EventBridge rate for the reaper Lambda (e.g. `rate(1 day)`) |
| `MAX_DATA_BYTES` / `MAX_RECORDS` | Primary self-destruct threshold (data volume) |
| `MAX_DAYS` | Backstop self-destruct threshold (elapsed days) |
| `NOTIFY_EMAIL` | SNS subscription for completion / teardown notifications |
| `S3_BUCKET_NAME` | Output bucket (retained on teardown) |

Secrets (platform API keys, LLM gate credentials) are stored in **AWS Secrets Manager** or encrypted Lambda environment variables -- never in the CDK source. The Lambda execution role is scoped to least privilege: read its secrets, write its S3 prefix, and (for the reaper) toggle schedules and publish to SNS.

### AWS Dependencies

| Dependency | Purpose |
|---|---|
| `aws-cdk-lib` + `constructs` | Infrastructure-as-Code (Python) |
| `boto3` | AWS SDK used inside the Lambdas (S3, EventBridge, SNS, Secrets Manager) |

## Error Handling

| Scenario | Response |
|---|---|
| API rate limit (HTTP 429) | Exponential back-off with jitter; configurable max retries |
| Auth token expired | Refresh token flow if OAuth; abort adapter + log error if API key |
| Comments disabled on post | Record post with comment_count = 0; skip comment fetch |
| Malformed JSON from API | Log warning, skip record, continue pipeline |
| Network timeout | Retry up to 3 times; mark adapter degraded after repeated failure |
| LLM gate call fails | Retry with back-off; if still failing, tag gate.status = error and retain for re-processing |
| YouTube quota exhausted | Halt further search.list calls; continue cheap comment fetches until daily reset |
| LinkedIn unavailable | Skip silently if marked optional |
| Duplicate record_id | Deduplicate at storage layer; keep most recently collected version |

## Platform API Summary

| Platform | API | Auth | Free Limits | Comment Access |
|---|---|---|---|---|
| YouTube | Data API v3 | API key / OAuth | 10,000 units/day | commentThreads.list - full thread |
| X / Twitter | X API v2 | Bearer token | 500k tweets/month (Basic) | Replies via conversation search |
| Reddit | Reddit API / PRAW | OAuth2 client | 60 req/min | Full comment trees via PRAW |
| Hacker News | Algolia Search API | None | Generous (unofficial) | Full item trees |
| LinkedIn | LinkedIn API | OAuth2 (partner) | Very restricted | Limited - optional only |

### YouTube Quota Cost Model

10,000 units/day (resets midnight Pacific). A "unit" is a per-call cost, not a request count.

| Call | Cost | Returns |
|---|---|---|
| `search.list` | **100 units** | Up to 50 videos per keyword query |
| `videos.list` | 1 unit | Batch video metadata |
| `commentThreads.list` | 1 unit | One page of top-level comments (up to 100) |
| `comments.list` | 1 unit | One page of replies |

Search is the scarce resource; comments are cheap. This is why Tier 2 browse (`videos.list` at 1 unit vs `search.list` at 100) matters for YouTube.

## Security Considerations

- API keys and OAuth tokens in environment variables or a secrets manager -- never committed to source control
- Rate limits configured conservatively to avoid account suspension
- No storage of user PII beyond what platforms expose publicly
- Output files treated as sensitive research data; restrict filesystem permissions
- LinkedIn adapter disabled by default given ToS concerns
- Review each platform's Terms of Service before deployment

## Dependencies

| Dependency | Purpose |
|---|---|
| `google-api-python-client` | YouTube Data API v3 client |
| `tweepy` | X API v2 client |
| `praw` | Reddit API wrapper |
| `requests` | HTTP client for HN Algolia API |
| `pydantic` | Data model validation and serialization |
| `pandas` | CSV output and data manipulation |
| `python-dotenv` | Environment variable management |
| `tenacity` | Retry logic with exponential back-off |
| `loguru` | Structured logging |
| `pytest` + `pytest-vcr` | Testing with recorded API responses |
| `hypothesis` | Property-based testing |

Analysis-pipeline packages are listed in the Analysis Pipeline Dependencies table above.

## Testing Strategy

### Unit Testing
- Each adapter's field mapping tested against fixture API responses
- record_id generation tested for uniqueness and determinism
- Timestamp parsing tested against platform-specific formats
- Gate pre-filter heuristics tested with labeled noise/relevant examples

### Integration Testing
- Each adapter tested against sandbox API or recorded VCR cassettes
- End-to-end run: single keyword, single platform, verify output structure and counts
- Gate tested against a fixed labeled sample to track precision/recall over time

### Property-Based Testing
- All correctness properties implemented as hypothesis tests

## Correctness Properties

Executable invariants that must hold over every output batch.

### Property 1: Comment-Post Referential Integrity
Every `Comment` references a `Post` in the same batch.
`forall c in Comments: c.post_record_id in {p.record_id | p in Posts}`

### Property 2: Timestamp Validity (ISO 8601 UTC)
All `published_at` and `collected_at` fields are valid ISO 8601 UTC strings.
`forall r in Records: iso8601_utc(r.published_at) and iso8601_utc(r.collected_at)`

### Property 3: No PII Leakage
Normalized `body` fields contain no email addresses or phone numbers.
`forall r in Records: not contains_email(r.body) and not contains_phone(r.body)`

### Property 4: record_id Uniqueness
No two records share the same `record_id`.
`forall r1, r2 in Records: r1 != r2 implies r1.record_id != r2.record_id`

### Property 5: Comment Depth Within Bound
No `Comment.depth` exceeds `JobConfig.comment_depth`.
`forall c in Comments: c.depth <= job_config.comment_depth`

### Property 6: Valid Output File Structure
Every output file parses cleanly in its declared format.
`forall f in OutputFiles: parse(f, f.format) succeeds`

### Property 7: Keyword Match Traceability
Every record has a keyword match OR a non-seed discovery tier.
`forall r in Records: len(r.keyword_match) > 0 or r.discovery_tier != "seed"`

### Property 8: No Comment Dropped From Dataset
Gating never deletes records; every collected comment retains a gate status.
`forall c in CollectedComments: c.gate.status in {kept, dropped_prefilter, dropped_llm, error}`

### Property 9: Analysis Only On Kept Comments
A comment has a populated analysis block iff its gate status is kept.
`forall c in Comments: (c.analysis != null) iff (c.gate.status == kept)`
### Property 10: S3 Data Survives Teardown
Automatic self-destruct never deletes the S3 bucket or its data; only compute and schedules are removed.
`after reaper_self_destruct(): s3_bucket.exists() and s3_bucket.object_count unchanged`

### Property 11: Self-Destruct Fires On First Threshold
Collection halts when either the data-volume or days threshold is reached, whichever comes first.
`collector_disabled iff (volume_bytes >= MAX_DATA_BYTES or record_count >= MAX_RECORDS or elapsed_days >= MAX_DAYS)`