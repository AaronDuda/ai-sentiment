# How the YouTube data was collected, and what it can support

## How videos are found

1. **Search.** About 70 AI-related phrases (e.g. "ChatGPT", "AI data center", "AI jobs") are searched one month at a time, from 2020 to now. Each search returns at most 50 videos. The same phrase and month are re-searched under different orderings (relevance, date, view count, rating) to surface different videos.
2. **Channel crawl.** For channels already found, we list their recent uploads and keep videos whose title, tags or description mention AI.
3. **No repeats.** A registry in S3 records every video collected, so each run only takes unseen ones.
4. **Cap.** At most 1,500 videos per publish year, so recent years don't swamp older ones.
5. **Budget.** The YouTube API allows 10,000 quota units a day. A search costs 100. Comments and channel listings cost 1. So the budget, not the amount of content on YouTube, decides how much we collect.

## How comments are found

- Per video, **one page of up to 100 top-level comments**, plus replies embedded in that page. No extra reply pages.
- Videos with zero comments are skipped.
- **Old data (before Nov 16, 2026):** newest comments first.
- **New data:** "top" comments first (YouTube's relevance ranking, which favors liked comments).

## What we can and cannot assume

| Topic | What to assume |
|---|---|
| **Not random** | This is a search-based sample, not a random sample of YouTube. Do not report it as "what YouTube thinks". |
| **Search bias** | Videos that name AI in the title, tags or description are over-represented. People discussing AI inside videos about something else are missed. |
| **Popularity bias** | View-count and relevance orderings favor popular videos and large channels. Small channels are under-represented. |
| **Channel clustering** | 3,866 videos come from 2,693 channels. Comments under one channel are not independent. Audience effects can look like sentiment effects. |
| **Time** | Videos are 2020 and later, capped per year, so video counts are roughly balanced by year. Comment dates are not: 40,979 of about 98,000 comments are from 2026 even though only 70 videos are. Report by comment year and video year separately. |
| **Depth** | Each video contributes at most about 100 comments. A video with 20,000 comments is represented by 100 of them. |
| **Ranking change** | Old data is newest-first, new data is top-first. Top-first favors liked, longer and more agreeable comments. Compare the two separately before pooling them. |
| **Language** | Search is set to prefer English, which is a preference and not a filter. Some non-English comments are present. |
| **Who comments** | Commenters are a small, self-selected group. Bots and spam are present, so bot-likely labels matter. |
| **Missing content** | Deleted videos, disabled comments, held-for-review comments and hidden channels never appear. |
| **Coverage** | We do not collect everything that matches. Shares within the data are meaningful. Total counts are not. |

## Safe claims

- "Among sampled comments on AI-related YouTube videos, X% expressed Y."
- Trends by year, if you also check them with the sampling changes in mind.
- Comparisons between reasons, stances and platforms.

## Claims to avoid

- Anything about the volume of AI discussion on YouTube.
- Anything about "the public" or all YouTube users.
- Pooling old and new comment samples without a check.
