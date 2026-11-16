# Data Summary — AI Sentiment Scraper

What the collected dataset is, where it came from, how it's structured, and the
caveats to keep in mind when analyzing it. Counts below reflect the classified
dataset as of **Oct 27, 2026**.

## What this data is

Public **comments and posts about AI and AI data centers**, scraped from free
online sources and labeled with an AI-opinion category. The emphasis is on
*comment-level* discourse — the reasons and sentiments people express about AI —
with posts (the videos / stories the comments hang off) collected as context and
also labeled.

Two record types:

- **Posts** — the top-level items: YouTube videos and Hacker News stories.
- **Comments** — replies/comment-thread entries attached to those posts.

Each comment links to its parent post via `post_record_id`.

## Sources

| Platform | API | Auth | Notes |
| --- | --- | --- | --- |
| YouTube | Data API v3 | API key | Quota-limited (10,000 units/day; search = 100 units) |
| Hacker News | Algolia HN Search API | none | Free, no quota |
| Reddit | — | — | **Dropped**: public endpoints IP-blocked from AWS and home IP |

Collection runs on a scheduled AWS Lambda that writes newline-delimited JSON
(JSONL) to S3, partitioned by `platform/date/{posts,comments}/`. Discovery uses
time-windowed keyword search (swept across years for temporal spread) plus a
platform-native browse feed (YouTube most-popular, HN front page).

Seed keywords (the search terms driving collection): *artificial intelligence,
AI, machine learning, deep learning, neural network, LLM, ChatGPT, OpenAI,
Anthropic, Nvidia, AI data center, GPU cluster, AI energy consumption, data
center water usage, AI regulation.*

## Classification

Every comment and post is labeled by **Jev (TypeSafe AI)**, a typed decision
model, into exactly one of five AI-opinion categories:

| Category | Meaning |
| --- | --- |
| `YES` | Expresses a positive/supportive opinion of AI or AI data centers |
| `NO` | Expresses a negative/critical opinion |
| `DEPENDS` | Mixed or conditional opinion |
| `UNSURE` | On-topic and opinionated but genuinely ambivalent/vague |
| `NOT_APPLICABLE` | No AI opinion (off-topic, factual, a question, spam, etc.) |

Each label carries a calibrated `confidence` and a probability over all five
categories (in the `jev_category` field).

## Dataset size and composition

**Comments — 97,690 classified records** (year range 2014–2026):
- By platform: YouTube 77,650 · Hacker News 20,040
- By category: NOT_APPLICABLE 76,316 · NO 13,156 · YES 5,590 · DEPENDS 1,873 · UNSURE 755
- Opinion-bearing (non-NOT_APPLICABLE): ~21,400 (~22%)

**Posts — 4,022 classified records** (year range 2013–2026):
- By platform: YouTube 3,866 · Hacker News 156
- By category: NOT_APPLICABLE 2,650 · YES 700 · NO 433 · DEPENDS 167 · UNSURE 72

Headline read: among comments that *do* express a stance, negative (`NO`)
outweighs positive (`YES`) roughly **2:1**. Hacker News carries proportionally
more `DEPENDS`/`UNSURE` (more nuanced discussion) than YouTube.

## File layout

- `output_classified/comments_classified.jsonl` — all classified comments (~204 MB)
- `output_classified/posts_classified.jsonl` — all classified posts (~21 MB)
- `output_classified/split/comments/` — the comments file split into <10 MB parts
- `output_classified/split/posts/` — the posts file split into <10 MB parts
- Raw (pre-classification) collection lives under `output/<platform>/<date>/`

Records are deduplicated by `record_id` (the scheduled scraper re-collects
popular items, so the raw data has heavy duplication that dedup removes).

## Record schema

Common identity/engagement/timestamp fields plus the Jev label. Key fields:

**Post**
```
record_id        unique id ("<platform>_<native_id>")
platform         youtube | hackernews
native_id        platform's own id (video id / HN object id)
url, title, body headline + description/self-text
author_name/id   channel (YouTube) or submitter (HN)
published_at     ISO-8601 UTC publish time
collected_at     when we scraped it
keyword_match    which seed term(s) surfaced it ([] for browse-tier)
discovery_tier   seed | browse  (how it was found)
sample_method    specific method, e.g. keyword_search:<year-month> / hn_frontpage
engagement       {likes, dislikes, replies, shares, views, score}  (nullable)
comment_count    reported comment count
jev_category     {category, confidence, probabilities, model}
raw_platform_data untouched original API object
```

**Comment**
```
record_id        unique id
platform         youtube | hackernews
post_record_id   links to the parent Post
parent_comment_id / depth   thread position (0 = top-level)
body             comment text
author_name/id, published_at, collected_at, engagement
gate             Phase-0 opinion-gate block (mostly unused; see caveats)
analysis         deterministic NLP block (null unless the NLP pass ran)
jev_category     {category, confidence, probabilities, model}
raw_platform_data untouched original API object
```

## Caveats (read before analyzing)

- **Classifier accuracy:** Jev self-reports ~68% accuracy; labels are **not yet
  validated** against a hand-labeled sample. Trust year-over-year *trends* more
  than any single exact split.
- **Recency skew:** despite time-windowed sweeps, collection still skews heavily
  to recent (current-year) content. Pre-2021 years — and almost all Hacker News
  *posts* — rest on small samples; treat their percentages as noisy.
- **Platform imbalance:** the corpus is YouTube-dominant, especially for posts
  (3,866 YouTube vs 156 HN). "All-platform" aggregates mostly reflect YouTube.
- **Not a population sample:** this is only people who post publicly on these
  platforms during the collection window — not representative of the general
  public.
- **`gate` / `analysis` fields:** the inline Phase-0 gate and NLP analysis were
  largely skipped during collection ("collect first, classify later"), so those
  fields are typically empty/default. The authoritative label is `jev_category`.
- **PII:** bodies are public user comments; `raw_platform_data` retains original
  author handles. Handle accordingly.
