# Requirements Document

## Introduction

The AI Sentiment Scraper is a multi-platform data collection and analysis system that gathers public posts and comment threads about AI and AI data centers from YouTube, X (Twitter), Reddit, Hacker News, and optionally LinkedIn. Comment-level data is the primary focus, since the research goal is to capture the reasons and rationales behind people's sentiments, not merely sentiment polarity.

The system reduces keyword selection bias through a three-tier hybrid sampling strategy (neutral seed keywords, platform-native browse, and snowball vocabulary expansion). Collected data is normalized into a shared schema, then every comment passes through a non-destructive relevance/opinion gate (Phase 0) and a deterministic post-collection NLP pipeline (Phases 1-3) that surfaces why people hold their views. A defining constraint of the design is that no collected comment is ever deleted: comments that fail the gate are retained and tagged so that retention itself becomes measurable data.

These requirements are derived from the approved design document and are written in EARS format. They capture the technical intent of the design, including the nine executable correctness properties, which appear here as testable acceptance criteria.

## Glossary

- **System**: The complete AI Sentiment Scraper, including collection, normalization, gating, analysis, and storage components.
- **Orchestrator**: The System component that reads job configuration, dispatches work to platform adapters, enforces rate limiting and quota budgets, and coordinates output writing.
- **Platform_Adapter**: A per-source component (YouTube, X/Twitter, Reddit, Hacker News, LinkedIn) that fetches raw platform-specific data and returns it for normalization.
- **Normalization_Layer**: The System component that maps raw platform objects into the shared Post and Comment schemas.
- **Storage_Layer**: The System component that serializes normalized records to JSON Lines, CSV, or SQLite, deduplicates, partitions output, and maintains a run manifest.
- **Opinion_Gate**: The Phase 0 component that decides, per comment, whether it expresses an opinion, its stance, and its evidence, using a three-stage hybrid cascade.
- **LLM_Gate**: The Stage 2 large-language-model classifier inside the Opinion_Gate.
- **Analysis_Pipeline**: The deterministic post-collection NLP component (Phases 1-3) that discovers topics, scores sentiment reasons, and supports human review.
- **Post**: A normalized top-level content record (video, tweet, submission, story).
- **Comment**: A normalized reply/comment record associated with a Post.
- **record_id**: A globally unique identifier for a normalized record, formatted "{platform}_{native_id}".
- **discovery_tier**: The sampling tier that produced a record: seed, browse, or snowball.
- **keyword_match**: The list of seed/snowball keywords a record matched; empty for browse-tier records.
- **sample_method**: The specific collection method that produced a record (e.g., keyword_search, subreddit_hot, channel_browse, hn_frontpage).
- **JobConfig**: The configuration object describing a collection job (keywords, platforms, caps, date range, language filter, output formats, output directory).
- **GateResult**: The Opinion_Gate output attached to each Comment (status, stance, evidence, model, confidence).
- **gate.status**: The retention outcome for a comment: kept, dropped_prefilter, dropped_llm, or error.
- **EvidenceItem**: A single reason extracted from a comment, with verbatim_span, normalized_claim, and stance.
- **Gate_Report**: A per-job retention report with kept/dropped statistics segmented by platform, subreddit/channel, discovery_tier, and sample_method.
- **quota_unit**: A YouTube Data API v3 per-call cost; the daily budget is 10,000 units.
- **ISO_8601_UTC**: A timestamp string in ISO 8601 format normalized to the UTC timezone.
- **PII**: Personally identifiable information; here specifically email addresses and phone numbers in normalized body text.

## Requirements

### Requirement 1: Multi-Platform Collection

**User Story:** As a researcher, I want to collect posts and comment threads from multiple social platforms, so that I can study public discourse about AI across diverse communities.

#### Acceptance Criteria

1. WHEN a collection job runs with YouTube enabled, THE System SHALL collect video metadata via the YouTube Data API v3 and comment threads via commentThreads.list.
2. WHEN a collection job runs with X/Twitter enabled, THE System SHALL collect tweet content and author metadata via the X API v2 and replies associated by conversation_id.
3. WHEN a collection job runs with Reddit enabled, THE System SHALL collect post metadata and comment trees via PRAW using OAuth2 client credentials.
4. WHEN a collection job runs with Hacker News enabled, THE System SHALL collect story metadata and comment trees via the Algolia HN Search API without authentication.
5. WHERE the LinkedIn platform is enabled in JobConfig, THE System SHALL attempt LinkedIn collection and record an outcome of success or unavailable; otherwise THE System SHALL skip LinkedIn.
6. THE System SHALL disable the LinkedIn platform by default.
7. WHEN collecting from any enabled platform, THE System SHALL retrieve both post metadata and the comment threads associated with each collected post.
8. IF a platform is absent from JobConfig.platforms, THEN THE System SHALL skip that platform without requiring its credentials.
9. IF an enabled platform is missing a required credential, THEN THE System SHALL report a configuration error naming that platform before collection begins.
10. IF one enabled platform fails during collection, THEN THE System SHALL continue collecting from the remaining enabled platforms and record the failed platform in the run outcome.

### Requirement 2: Three-Tier Hybrid Sampling

**User Story:** As a researcher, I want discovery driven by community engagement as well as my own keywords, so that I reduce the selection bias of hand-picked search terms.

#### Acceptance Criteria

1. WHEN sampling in Tier 1, THE System SHALL collect records using the seed keywords listed in JobConfig.keywords and tag each resulting record with discovery_tier set to "seed".
2. WHEN sampling in Tier 2, THE System SHALL collect records from platform-native browse feeds with no keyword filter applied and tag each resulting record with discovery_tier set to "browse".
3. WHEN sampling in Tier 3, THE System SHALL collect records using only human-approved snowball-expanded terms and tag each resulting record with discovery_tier set to "snowball".
4. WHEN expanding vocabulary for Tier 3, THE System SHALL derive candidate terms from the records already collected in the current job using TF-IDF/frequency analysis and present the candidate term list for human review before any Tier 3 collection call is issued.
5. WHILE awaiting human review of Tier 3 candidate terms, THE System SHALL not issue any Tier 3 collection call until the reviewer has either approved or rejected each candidate term.
6. IF no candidate term is approved during Tier 3 human review, THEN THE System SHALL skip Tier 3 collection, record an outcome indicating that no snowball terms were approved, and continue the job without aborting.
7. THE System SHALL tag every normalized record with a discovery_tier value of "seed", "browse", or "snowball".
8. THE System SHALL tag every normalized record with a sample_method value identifying the specific collection method that produced that record.
9. WHEN a record is produced by a seed-tier or snowball-tier method, THE System SHALL set that record's keyword_match to the list of seed or approved-snowball keywords the record matched.
10. IF a record is produced by a browse-tier method, THEN THE System SHALL set that record's keyword_match to an empty list.

### Requirement 3: Normalized Data Schema

**User Story:** As a data consumer, I want all platforms mapped into one consistent schema, so that I can analyze records uniformly regardless of source.

#### Acceptance Criteria

1. WHEN a raw platform object is received, THE Normalization_Layer SHALL map it into the shared Post or Comment schema with standardized field names.
2. WHEN normalizing any record, THE Normalization_Layer SHALL convert all published_at and collected_at timestamps to ISO_8601_UTC.
3. WHEN normalizing any record, THE Normalization_Layer SHALL assign a globally unique record_id formatted as "{platform}_{native_id}".
4. WHEN normalizing body text, THE Normalization_Layer SHALL remove all HTML tags and markdown markup so that the resulting body field contains no HTML tag or markdown control characters.
5. WHEN normalizing any record, THE Normalization_Layer SHALL retain the original platform response in the raw_platform_data field.
6. WHEN normalizing a Comment, THE Normalization_Layer SHALL set post_record_id to the record_id of its parent Post.
7. WHEN normalizing a Comment, THE Normalization_Layer SHALL set depth to a non-negative integer with 0 denoting a top-level comment.
8. IF a raw platform object cannot be mapped to either the Post or Comment schema, THEN THE Normalization_Layer SHALL skip the object, log a warning identifying it, and continue processing.
9. FOR ALL Comments in an output batch, THE System SHALL ensure each Comment.post_record_id matches the record_id of a Post in the same batch (referential integrity).
10. IF a Comment references a post_record_id that is absent from the same output batch, THEN THE System SHALL flag that Comment as an orphan in the run outcome.
11. FOR ALL records in an output batch, THE System SHALL ensure published_at and collected_at are valid ISO_8601_UTC strings (timestamp validity).

### Requirement 4: Configurable Collection Jobs

**User Story:** As an operator, I want to configure the scope and limits of a collection job, so that I can control cost, volume, and coverage.

#### Acceptance Criteria

1. THE System SHALL accept a JobConfig specifying keywords, platforms, max_posts_per_keyword, max_comments_per_post, comment_depth, max_searches, date_from, date_to, language_filter, output_formats, and output_dir.
2. WHILE collecting posts for a keyword, THE System SHALL stop collecting once the number of posts collected for that keyword reaches max_posts_per_keyword, and SHALL NOT collect more than max_posts_per_keyword posts for that keyword.
3. WHILE collecting comments for a post, THE System SHALL stop collecting once the number of comments collected for that post reaches max_comments_per_post, and SHALL NOT collect more than max_comments_per_post comments for that post.
4. WHEN collecting comment threads, THE System SHALL not retain any Comment whose depth exceeds JobConfig.comment_depth (comment depth bound).
5. WHILE executing a job, THE System SHALL stop issuing search calls once the number of search calls made reaches max_searches, and SHALL NOT issue more than max_searches search calls.
6. WHERE a date range is specified, THE System SHALL restrict collected records to those whose published_at is greater than or equal to date_from and less than or equal to date_to.
7. WHERE a language_filter is specified, THE System SHALL restrict collected records to those whose detected language equals language_filter.
8. THE System SHALL write output only in the formats listed in JobConfig.output_formats and only to JobConfig.output_dir.
9. IF JobConfig contains an invalid value, including max_posts_per_keyword, max_comments_per_post, comment_depth, or max_searches that is not a non-negative integer, or date_from greater than date_to, THEN THE System SHALL report a configuration error identifying the invalid field and SHALL NOT begin collection.
10. WHERE a language_filter is specified and a record's language cannot be determined, THE System SHALL exclude that record from collected output.
11. WHERE no date range is specified, THE System SHALL apply no publication-date restriction to collected records.

### Requirement 5: YouTube Quota Management

**User Story:** As an operator, I want the system to respect YouTube's daily quota and spend it wisely, so that collection continues as long as possible without exceeding the budget.

#### Acceptance Criteria

1. WHILE a YouTube job is running, THE System SHALL maintain a running total of consumed quota_units and reserve 100 quota_units for each search.list call before issuing it.
2. THE System SHALL cap total consumed quota_units for a YouTube job at the 10,000 units/day budget.
3. IF the remaining quota budget is less than 100 quota_units, THEN THE System SHALL not issue any further search.list call.
4. WHILE search.list calls are halted due to insufficient remaining quota, THE System SHALL continue issuing commentThreads.list and comments.list calls (1 quota_unit each) until the remaining budget reaches zero.
5. THE System SHALL resume issuing search.list calls after the next daily quota reset (midnight Pacific).
6. WHERE Tier 2 browse is used for YouTube, THE System SHALL select videos.list (1 quota_unit) rather than search.list (100 quota_units) for video enumeration.

### Requirement 6: Phase 0 Relevance & Opinion Gate

**User Story:** As a researcher, I want each comment classified for opinion, stance, and evidence without losing any data, so that I can focus analysis on opinionated comments while keeping full auditability.

#### Acceptance Criteria

1. WHEN a comment enters the Opinion_Gate, THE System SHALL apply Stage 1 deterministic pre-filter heuristics that drop a comment when it matches at least one of the following observable conditions: body text length after trimming is fewer than 3 characters, body text contains no alphabetic characters, or body text consists solely of a URL or an @-mention with no other words.
2. IF a comment is dropped by the Stage 1 pre-filter, THEN THE System SHALL set gate.status to "dropped_prefilter" and record the identifier of the specific heuristic condition that fired.
3. WHEN a comment survives Stage 1, THE LLM_Gate SHALL return is_opinion, stance (positive, negative, or in-between), and an evidence list.
4. IF the LLM_Gate determines a comment is not an opinion, THEN THE System SHALL set gate.status to "dropped_llm".
5. WHEN the LLM_Gate returns evidence, THE System SHALL record each EvidenceItem with a verbatim_span that is an exact substring of the comment body, a normalized_claim, and a stance of positive, negative, or in-between.
6. WHEN running Stage 3, THE System SHALL produce a stratified sample of at least 100 gate decisions, or all decisions when fewer than 100 exist, stratified across gate.status values (kept, dropped_prefilter, dropped_llm) and across platform, for human labeling.
7. THE System SHALL never delete a collected comment; THE System SHALL retain every collected comment with a gate.status of kept, dropped_prefilter, dropped_llm, or error (no comment dropped from dataset).
8. WHEN a collection job completes, THE System SHALL produce a Gate_Report with overall kept-versus-dropped percentages, a breakdown by stage_dropped, drop rates segmented by platform, subreddit/channel, discovery_tier, and sample_method, and a drop-reason frequency table.
9. WHEN running the LLM_Gate, THE System SHALL use temperature 0 and record the model name and prompt version in gate_model.

### Requirement 7: Post-Collection Deterministic NLP Pipeline

**User Story:** As a researcher, I want a deterministic analysis pipeline over kept comments, so that topic and sentiment results are reproducible and not dependent on LLM-generated categories.

#### Acceptance Criteria

1. THE Analysis_Pipeline SHALL process only Comments whose gate.status is kept.
2. FOR ALL Comments, THE System SHALL populate the analysis block if and only if gate.status is kept (analysis only on kept comments).
3. IF a Comment's gate.status is not kept, THEN THE System SHALL leave the analysis block absent for that Comment.
4. WHEN running Phase 1, THE Analysis_Pipeline SHALL cluster normalized_claim evidence spans separately per stance using TF-IDF features with HDBSCAN clustering.
5. IF HDBSCAN clustering fails to produce at least one cluster (all spans labeled as noise or fewer than 2 input spans), THEN THE Analysis_Pipeline SHALL fall back to K-Means clustering for that stance.
6. WHEN running Phase 1, THE Analysis_Pipeline SHALL run LDA topic modeling in parallel with the TF-IDF clustering as a cross-validation signal.
7. IF the LDA-assigned topic for an evidence span differs from its TF-IDF/HDBSCAN cluster assignment, THEN THE Analysis_Pipeline SHALL set a disagreement flag on that span indicating it requires human review.
8. WHEN running Phase 1, THE Analysis_Pipeline SHALL extract ORG, PRODUCT, GPE, LAW, and EVENT entities using spaCy NER as structured tags.
9. WHEN running Phase 2, THE Analysis_Pipeline SHALL compute deterministic sentiment scores using VADER and the AFINN lexicon.
10. WHEN running Phase 2, THE Analysis_Pipeline SHALL extract aspect/opinion-word pairs via dependency parsing against the defined aspect taxonomy.
11. IF a negation arc is detected in the dependency parse of an extracted aspect/opinion-word pair, THEN THE Analysis_Pipeline SHALL flip the polarity of that pair's sentiment.
12. WHEN running Phase 3, THE System SHALL export candidate buckets to CSV, import annotator decisions, and write bucket_annotations.json while preserving original auto-labels (non-destructive audit trail).
13. THE Analysis_Pipeline SHALL NOT use LLM-generated categories for topic or sentiment labeling.
14. WHEN the Analysis_Pipeline is run two or more times over an identical set of kept Comments with identical configuration, THE Analysis_Pipeline SHALL produce identical topic cluster assignments, sentiment scores, and aspect/opinion-word pairs on each run.

### Requirement 8: Credentials & Configuration

**User Story:** As an operator, I want all secrets loaded from the environment, so that credentials are never committed to source control.

#### Acceptance Criteria

1. THE System SHALL load all platform API keys and LLM gate credentials from environment variables or a .env file.
2. THE System SHALL NOT read credentials from hardcoded values in source code.
3. WHERE GATE_PROVIDER is set to openai, anthropic, or local, THE System SHALL select the corresponding LLM gate provider at runtime.
4. IF a required credential for an enabled platform or the selected gate provider is missing, THEN THE System SHALL report a configuration error that names the missing credential and the platform or gate provider it belongs to, and THE System SHALL NOT begin any collection work.
5. IF GATE_PROVIDER is unset or set to a value other than openai, anthropic, or local, THEN THE System SHALL report a configuration error that names the invalid GATE_PROVIDER value and the accepted values, and THE System SHALL NOT begin any collection work.

### Requirement 9: Output & Storage

**User Story:** As a data consumer, I want structured, deduplicated, partitioned output with a manifest, so that I can locate and trust the collected data.

#### Acceptance Criteria

1. WHEN serializing records, THE Storage_Layer SHALL write to JSON Lines, CSV, or SQLite as specified in JobConfig.output_formats.
2. FOR ALL records, THE Storage_Layer SHALL ensure no two records share the same record_id (record_id uniqueness).
3. IF two records share a record_id, THEN THE Storage_Layer SHALL deduplicate them by retaining the single version with the most recent collected_at timestamp, and IF two versions share identical collected_at timestamps, THEN THE Storage_Layer SHALL retain the version processed last and discard the other.
4. WHEN writing output, THE Storage_Layer SHALL partition records using a partition key composed of the platform identifier and the UTC calendar day (YYYY-MM-DD) of each record's collected_at timestamp.
5. WHEN a collection job completes, THE Storage_Layer SHALL write a run manifest enumerating the job identifier, job start and end timestamps in UTC, the total count of records written, the list of output file paths with their declared formats, and the per-partition record counts.
6. FOR ALL output files, THE System SHALL validate that each file parses cleanly against its declared format, where JSON Lines requires every line to be a parseable JSON object, CSV requires a header row with every data row containing the same field count as the header, and SQLite requires the file to open as a valid database with the expected record table present (valid output structure).
7. IF writing any output file or the run manifest fails, THEN THE Storage_Layer SHALL abort the write operation, leave no partially written output file in place, and return an error indicating which file and partition failed.

### Requirement 10: Error Handling & Resilience

**User Story:** As an operator, I want the system to recover from transient failures and degrade gracefully, so that a single error does not abort an entire collection job.

#### Acceptance Criteria

1. IF a platform API returns HTTP 429, THEN THE System SHALL retry using exponential back-off with jitter up to a maximum of 5 attempts with a capped per-attempt delay.
2. IF an OAuth token has expired, THEN THE System SHALL attempt a token refresh up to a bounded number of attempts.
3. IF authentication cannot be restored for an adapter, THEN THE System SHALL log the error and abort that adapter only, leaving other adapters running.
4. IF comments are disabled on a post, THEN THE System SHALL record the post with comment_count 0 and skip the comment fetch.
5. IF an API response is missing schema-required fields or cannot be parsed, THEN THE System SHALL log a warning, skip the affected record, and continue the pipeline.
6. IF a network timeout occurs, THEN THE System SHALL retry up to 3 times and mark the adapter degraded in the run outcome after the retries are exhausted.
7. IF an LLM_Gate call fails after a bounded number of retries, THEN THE System SHALL set gate.status to "error" and retain the comment for re-processing.
8. IF the YouTube quota is exhausted, THEN THE System SHALL halt search.list calls and continue cheap comment fetches until the daily reset.
9. IF LinkedIn is unavailable and marked optional, THEN THE System SHALL skip it without blocking the pipeline.
10. IF a duplicate record_id is encountered, THEN THE Storage_Layer SHALL deduplicate at the storage layer.

### Requirement 11: Security & Research Ethics

**User Story:** As a research lead, I want privacy, rate-limit safety, and auditable sampling-bias documentation, so that collection is ethical and defensible.

#### Acceptance Criteria

1. FOR ALL records, THE Normalization_Layer SHALL ensure normalized body fields contain zero substrings matching an email-address pattern and zero substrings matching a phone-number pattern, replacing any such match with a redaction placeholder before the record is written (no PII leakage).
2. THE Orchestrator SHALL enforce a configurable per-adapter maximum request rate, defaulting to no more than 1 request per second and no more than 60 requests per 60-second window per adapter.
3. IF an adapter's request rate would exceed its configured maximum, THEN THE Orchestrator SHALL delay the next request until the rate falls within the configured limit rather than issuing it immediately.
4. WHEN the System writes an output file, THE Storage_Layer SHALL set that file's filesystem permissions so that only the owning user has read and write access and all other users have no access.
5. FOR ALL records, THE System SHALL retain a non-null discovery_tier value, a keyword_match list (possibly empty), and a non-null sample_method value on every record.
6. FOR ALL records, THE System SHALL ensure each record has either a non-empty keyword_match list or a discovery_tier value other than "seed" (keyword-match traceability).
7. WHILE the LinkedIn adapter is disabled, THE Orchestrator SHALL exclude LinkedIn from dispatched work, and the LinkedIn adapter SHALL default to disabled unless explicitly enabled in JobConfig.
8. IF a collection job requests the LinkedIn adapter while it is disabled, THEN THE Orchestrator SHALL reject the request and return an error indicating the LinkedIn adapter is disabled pending Terms-of-Service review, without fetching any LinkedIn data.
### Requirement 12: AWS Scheduled Deployment

**User Story:** As an operator, I want collection to run as scheduled serverless batches on AWS, so that the system can spread work across days to respect API rate limits without an always-on server.

#### Acceptance Criteria

1. THE System SHALL define all AWS infrastructure as code using AWS CDK (Python).
2. THE System SHALL deploy a Collector Lambda triggered by an EventBridge schedule configured by COLLECT_SCHEDULE.
3. WHEN the Collector Lambda is invoked, THE System SHALL run exactly one quota-bounded collection batch that respects the JobConfig per-platform caps and the YouTube quota budget, then exit.
4. WHEN the Collector Lambda completes a batch, THE System SHALL write that batch's normalized output to the S3 bucket partitioned by platform and UTC date, and SHALL update a cumulative volume counter (record_count and volume_bytes) under the manifest prefix.
5. THE System SHALL store platform API keys and LLM gate credentials in AWS Secrets Manager or encrypted Lambda environment variables, and SHALL NOT place them in the CDK source.
6. THE System SHALL scope the Lambda execution role to least privilege: read its own secrets, write only its S3 prefix, and (for the Reaper Lambda) toggle schedules and publish to SNS.
7. IF a single collection batch would exceed the Lambda maximum execution duration, THEN THE System SHALL support running the same collection container as an ECS Fargate scheduled task as a fallback.

### Requirement 13: Data Retrieval & Durable Storage

**User Story:** As a data consumer, I want collected data stored durably in S3 and easy to pull to local storage, so that I can retrieve results at near-zero cost.

#### Acceptance Criteria

1. THE System SHALL write all collected output to a dedicated S3 bucket with versioning enabled.
2. THE System SHALL support retrieving the full dataset to local storage via a single `aws s3 sync` command against the output bucket.
3. THE System SHALL partition S3 output by platform and UTC calendar day consistent with the local Storage_Layer partitioning.
4. THE System SHALL maintain a run manifest and cumulative volume counter under a dedicated manifest prefix in the bucket.
5. WHILE any teardown of compute resources occurs, THE System SHALL retain the S3 bucket and its data.

### Requirement 14: Teardown & Self-Destruct

**User Story:** As an operator, I want a manual destroy switch and an automatic self-destruct that halts spend after enough data is collected, so that infrastructure does not run or incur cost longer than needed while never erasing data prematurely.

#### Acceptance Criteria

1. THE System SHALL provide a manual teardown via `cdk destroy` that removes all compute, schedule, IAM, and notification resources in a single command.
2. THE System SHALL apply a retain removal policy to the S3 bucket so that `cdk destroy` does not delete collected data by default.
3. THE System SHALL delete the S3 bucket only through an explicit, operator-confirmed force path, never automatically.
4. THE System SHALL deploy a Reaper Lambda triggered by an EventBridge schedule configured by REAPER_SCHEDULE.
5. WHEN the Reaper Lambda runs, THE System SHALL evaluate the cumulative data volume against MAX_DATA_BYTES/MAX_RECORDS and the elapsed days against MAX_DAYS.
6. IF either the data-volume threshold or the days threshold is reached, whichever comes first, THEN THE Reaper Lambda SHALL disable the collector EventBridge schedule so that no further collection runs.
7. WHEN the Reaper Lambda triggers self-destruct, THE System SHALL preserve the S3 bucket and its data.
8. WHEN the Reaper Lambda triggers self-destruct, THE System SHALL publish an SNS notification to NOTIFY_EMAIL indicating that collection is complete and the data is ready to pull.
9. THE System SHALL treat the data-volume threshold as the primary trigger and the days threshold as a backstop.