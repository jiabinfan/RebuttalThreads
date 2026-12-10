# Reconstruct From The Local Archive

The benchmark definition is in `AAAI2027/main/sections/3_benchmark.tex`. The supplementary Dataset Card, Split Construction, and LLM Label-Extraction Protocol describe the source records and score-update labels.

## Load The Existing Labels

From `RebuttalThreads/`, run:

```sh
python3.11 -m rebuttalthreads import-archive --legacy-root ../rebuttal-llm-reviewer \
  --out work/archive/threads.jsonl
```

The adapter reads three files under `rebuttal-llm-reviewer/data/`: the corpus in `processed/rebuttal_threads_v3/continuation_instances.jsonl`, the ICLR 2023 score pairs in `processed/iclr2023_public_v1/review_threads.jsonl`, and the extracted labels in `silver_labels/tier_b_full_v1.jsonl`. It joins records by thread ID and writes metadata and labels without calling OpenReview or an LLM.

Use `delta_s_eval` as the directional target and `delta_s_source` to select snapshot or LLM supervision. Keep `skip`, invalid outputs, and silent threads outside directional evaluation. Join the metadata to locally reconstructed inputs by `thread_id`; where historical rows lack note references, use the frozen local text or rebuild references from cached forums.

## Freeze And Validate

```sh
python3.11 -m rebuttalthreads release --threads work/archive/threads.jsonl \
  --version 0.1.0 --out work/archive-release
python3.11 -m rebuttalthreads validate --release work/archive-release
```

For held-out evaluation, pass your curated manifest with `--test-ids`. The release command derives the evaluation subsets and excludes all threads of frozen test papers from the development pool. For a rebuild from OpenReview forums rather than the archive, see [data and preprocessing](../README.md#data-and-preprocessing).
