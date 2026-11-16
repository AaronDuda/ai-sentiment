# output_classified/

Organized outputs of the classification + reasons pipeline.

```
output_classified/
├── masters/           Source classified data (never modified by the reasons pipeline)
│   ├── comments_classified.jsonl       full scraped+classified comments
│   ├── posts_classified.jsonl          full scraped+classified posts
│   └── *.done                          completion markers
│
├── llm_input/         Minimized, mojibake-cleaned inputs for the LLM (NOT_APPLICABLE dropped,
│   │                  bulky fields stripped, comments joined to parent-post context)
│   ├── comments_llm_input.jsonl
│   └── posts_llm_input.jsonl
│
├── reasons_words/     Single-WORD reasons track
│   ├── {posts,comments}.reasons.jsonl            raw LLM sidecar (record_id -> reasons)
│   ├── {posts,comments}_with_reasons.jsonl       full records + `reasons` array
│   ├── {posts,comments}_reason_counts.csv        category -> record count
│   ├── {posts,comments}_reason_umbrellas.{csv,json}  semantic umbrella clusters
│   └── reason_embeddings.json                    cached Titan embeddings (clustering input)
│
├── reasons_phrases/   Short-PHRASE reasons track (richer, captures stance)
│   ├── {posts,comments}.reason_phrases.jsonl            raw LLM sidecar
│   └── {posts,comments}_with_reason_phrases.jsonl       full records + `reason_phrases` array
│
├── plots/             Category charts (.png)
├── snowball/          snowball_candidates.csv (keyword discovery)
└── split/             Size-capped line-boundary splits of the master files
```

## Pipeline (scripts live in the repo root unless noted)

1. `build_llm_input.py`  masters/ -> llm_input/
2. `extract_reasons.py <kind> --mode words|phrases`  llm_input/ -> reasons_{words,phrases}/ sidecar
3. `merge_reasons.py <kind> --mode words|phrases`  sidecar + masters/ -> *_with_reason[_phrases].jsonl
4. `count_reasons.py`  reasons_words/*_with_reasons -> *_reason_counts.csv
5. `embed_reasons.py`  counts -> reason_embeddings.json (Bedrock Titan)
6. `merge_reason_categories.py [--threshold 0.66]`  embeddings -> *_reason_umbrellas.*

`scripts/plot_categories*.py`, `scripts/snowball_offline.py`, and
`scripts/split_classified.py` read masters/ and write to plots/ | snowball/ | split/.
