# RebuttalThreads

Code for building and maintaining the benchmark described in **When the Reviewer Goes Silent, Who Answers the Rebuttal?** (AAAI 2027). RebuttalThreads studies silent-reviewer assistance: given a manuscript, an initial review, and the authors' rebuttal, predict a plausible reviewer follow-up (FG) and the direction of a score update (SUP).

The manuscript reports **123,043 threads from 29,116 papers** across ICLR, NeurIPS, COLM, CoRL, MIDL, and AKBC (2019–2025), comprising **64,725 engaged threads** with observed reviewer follow-ups and **58,318 silent threads** representing the unlabelled target population.

Start by [loading recovered score-update labels](#load-recovered-score-update-labels) from the AC-copilot workspace, or [rebuild the benchmark](#data-and-preprocessing) from public OpenReview forums and frozen label inputs.

## Setup

Use Python **3.11 or newer**. The core CLI relies only on the standard library. Run commands from this directory, replacing `python3.11` with your Python 3.11+ executable if named differently. `pdftotext` from Poppler is optional. The historical experiment audit uses the original research environment (including NumPy).

```sh
python3.11 -m rebuttalthreads --help
python3.11 -m unittest discover -s tests -v
```

## Quick Start

This example runs offline using fictional papers, reviews, and scores. Run it in a fresh workspace, as versioned release directories are preserved rather than overwritten.

```sh
python3.11 -m rebuttalthreads build --venue ICLR-2023 \
  --raw data/sample/forums.jsonl --out work/demo/threads.jsonl
python3.11 -m rebuttalthreads label --threads work/demo/threads.jsonl \
  --snapshots data/sample/snapshots.jsonl --out work/demo/labelled.jsonl
python3.11 -m rebuttalthreads release --version 0.1.0 \
  --threads work/demo/labelled.jsonl --test-ids data/sample/test_ids.json --out work/demo-release
python3.11 -m rebuttalthreads validate --release work/demo-release
python3.11 -m rebuttalthreads hydrate --threads work/demo-release/threads.jsonl \
  --raw data/sample/forums.jsonl --out work/demo/text.jsonl
python3.11 -m rebuttalthreads prepare --release work/demo-release --split test \
  --local-text work/demo/text.jsonl --out work/demo/eval
```

Expected output: two papers, three threads, two snapshot labels, one silent thread without a target, and one held-out test case. `inputs.jsonl` contains join IDs and the three allowed input fields; `references.jsonl` holds the withheld follow-up and score label. Models should consume only the three text fields from `inputs.jsonl`.

## Load Recovered Score-Update Labels

Import existing labels from the sibling `rebuttal-llm-reviewer` workspace without calling an external model API:

```sh
python3.11 -m rebuttalthreads import-archive --legacy-root ../rebuttal-llm-reviewer \
  --out work/archive/threads.jsonl
```

Each JSONL row represents one reviewer thread. Read `delta_s_eval` for `raise`, `keep`, or `lower`, and `delta_s_source` to distinguish `snapshot` from `llm` labels. A `null` evaluation label indicates no directional supervision. Join labels to thread inputs or a split manifest using `thread_id`. See the [data format](docs/data.md) for the full schema and the [archive workflow](docs/reproducibility.md) for source files and validation commands.

## Data And Preprocessing

### Collect public forums

[Venue configuration](configs/venues.json) records the API generation and submission invitation for each venue-year. The crawler queries anonymous public endpoints ([OpenReview API guide](https://docs.openreview.net/getting-started/using-the-api)) and excludes nonpublic or deleted notes. Use `--limit` for an initial venue smoke test, then rerun to a new cache path without the limit (small sample crawls may contain no rebuttal threads).

```sh
python3.11 -m rebuttalthreads crawl --venue ICLR-2025 --limit 20 \
  --out work/iclr25-smoke/forums.jsonl
python3.11 -m rebuttalthreads build --venue ICLR-2025 \
  --raw work/iclr25-smoke/forums.jsonl --out work/iclr25-smoke/threads.jsonl
```

The builder links notes by `replyto`, starts from official review notes, and requires a visible author response. It falls back to a paper-level author response only when explicitly marked as such and no reviewer-specific rebuttal exists. Same-reviewer replies with nonempty text must follow the first rebuttal, and subsequent author replies are excluded from the rebuttal input. Reviewer signatures are matched in memory only and are never stored as thread IDs. Because venue formats and public visibility on OpenReview evolve over time, a live crawl reflects current public state and may differ slightly from the historical archive.

### Recover text locally

Run `hydrate --threads PATH --out work/text.jsonl` to fetch public notes by forum and join stored note IDs, or pass `--raw` to hydrate from an offline cache. Pass `--ids PATH` with a JSON list to hydrate selected threads only. Missing references raise an explicit error rather than falling back to alternative notes. Optional `--pdf` extracts text from public PDFs via `pdftotext`, truncates to 12,000 characters, and falls back to title and abstract when a PDF is unavailable or contains no extractable text.

Use `--pre-raw` with a verified pre-rebuttal cache to pin the submission and initial review. To prevent leakage from post-rebuttal edits or outcome disclosures, live `--pdf` hydration is incompatible with `--pre-raw`. For exact evaluation, hydrate from the frozen pre-rebuttal input texts (including the pre-rebuttal manuscript revision) rather than newly downloaded text.

### Build score supervision

**ICLR 2023 snapshots.** Supply a verified pre-rebuttal archive (the paper uses `2022-11-05`) and a frozen final capture in the [forum JSONL format](docs/data.md). `snapshot-index` aligns paper and review IDs across both captures, records the supplied capture dates as metadata, and normalizes numeric scores to a 1–10 scale using the declared rubric endpoints. Attach the resulting observations with `label --snapshots`. A `keep` label requires an observed score in both captures; single-point ratings and missing scores are excluded from `keep`.

```sh
python3.11 -m rebuttalthreads snapshot-index --pre work/pre.jsonl --post work/post.jsonl \
  --pre-date 2022-11-05 --post-date "$FINAL_CAPTURE_DATE" --out work/snapshots.jsonl
```

**Other venues.** The [four-way extraction prompt](rebuttalthreads/labels.py) takes only the reviewer follow-up as input. `skip` and invalid outputs are excluded from directional supervision, and `keep` requires an explicit commitment to maintain the score rather than a polite acknowledgment. `silver-requests` writes local Batch API request files without making network calls; review OpenReview and API provider terms before uploading.

```sh
python3.11 -m rebuttalthreads silver-requests --threads work/threads.jsonl \
  --local-text work/text.jsonl --model gpt-5.4-mini-2026-03-17 --out work/requests.jsonl
# Submit the JSONL via the OpenAI Batch API, then download the output and error files.
python3.11 -m rebuttalthreads silver-results --requests work/requests.jsonl \
  --responses work/batch-output.jsonl work/batch-errors.jsonl --out work/silver.jsonl
python3.11 -m rebuttalthreads label --threads work/threads.jsonl \
  --silver work/silver.jsonl --out work/labelled.jsonl
```

See the [Batch API guide](https://developers.openai.com/api/docs/guides/batch) for upload instructions, job creation, and file size limits. For large runs, build request files per venue or shard them to fit provider limits, then pass all downloaded result files back against the unsharded request file. Missing responses are treated as invalid; omit `batch-errors.jsonl` if no error file is returned. The included prompt implements the paper's four-way taxonomy. Re-running LLM extraction may yield minor variations from the archived labels due to model nondeterminism and API updates; use the archived labels for exact reproduction.

## Splits And Evaluation

Pass the author-curated test IDs via `release --test-ids` to reproduce the official split. A release exports the combined test set, its snapshot and LLM subsets, engaged and silent thread IDs, both labelled pools, and a development pool that excludes **every thread belonging to any frozen test paper**. For known resubmissions under different forum IDs, group and exclude equivalent papers prior to training.


## Maintenance

See [release steps](docs/maintenance.md) for adding a venue, preserving frozen splits, and handling retractions. The [schema](docs/data.md) documents all four release artifacts and their fields. The repository layout is inspired by [PeerQA](https://github.com/UKPLab/PeerQA).

## Citation And License

If you use this benchmark, please cite *When the Reviewer Goes Silent, Who Answers the Rebuttal?* (AAAI 2027) and report the benchmark version and manifest checksums. A complete BibTeX entry and DOI will be added upon publication.

The codebase is licensed under the [MIT License](LICENSE). Author-created benchmark artifacts and metadata are intended for release under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). In accordance with OpenReview's terms of use, releases distribute note IDs and derived metadata only—without raw forum text, PDFs, reviewer signatures, or cached responses. This benchmark is intended solely for research on peer-review assistance and should not be used to deanonymize reviewers or automate acceptance decisions.