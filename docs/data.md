# Data Format

## Working Files

The crawler writes one JSON object per paper forum to a local JSONL file:

```json
{"submission":{"id":"demoA","readers":["everyone"],"content":{}},"notes":[]}
```

Notes retain their source `id`, `forum`, `replyto`, invitation(s), `cdate`/`tcdate`, `readers`, `signatures`, and `content`. v1 flat content and v2 `{ "value": ... }` wrappers are supported. For migration, the loader also accepts `submission_note` and `forum_notes` from the research crawler. See the [synthetic example](../data/sample/forums.jsonl). Raw caches may contain public identities and text; keep them out of version control and release bundles.

`snapshot-index` expects two files in that forum format, one per frozen observation. Its output, or an equivalent curated score index, is JSONL keyed by `thread_id`, with numeric `s0`, `s1` on a 1–10 scale and optional `q0` on a 1–5 scale. Dated snapshot provenance should be verified and recorded separately. The old research pipeline read HDF snapshots; the archive adapter uses the derived ICLR 2023 `review_threads.jsonl` instead of requiring HDF input or inferring scores from the live API.

`silver-results` emits `thread_id`, `label` (`raise`, `keep`, `lower`, `skip`, or null on failure), and `model`. The extractor may return a rationale locally but it is not exported with the labels.

## Release Artifacts

| File | Purpose |
| --- | --- |
| `threads.jsonl` | One text-free row per review thread. |
| `splits.json` | Ordered `test_frozen` IDs, active `test`, `test_snapshot`, `test_llm`, `engaged`, `silent`, `snapshot_labelled`, `llm_labelled`, `development_pool`. Both labelled pools include their respective test rows; use `development_pool` for training/development. |
| `stats.json` | Aggregate counts, test label distribution, venue-year and extractor coverage. Corpus totals retain tombstones; partition counts exclude retractions. |
| `manifest.json` | Version, schema, profile, previous version, and SHA-256 of the three artifacts. |

| Thread field | Meaning |
| --- | --- |
| `thread_id` | Stable `paper_id:review_note_id`; not an identity or cross-venue reviewer key. |
| `paper_id`, `review_note_id` | Public OpenReview forum and initial review IDs. |
| `venue`, `venue_year` | Canonical venue family and year. |
| `rebuttal_note_ids`, `followup_note_ids` | Ordered public note references; `[]` means no follow-up, `null` means the archive lacks references. A new build must have reference lists. |
| `engaged` | The same reviewer posted a nonempty reply after the rebuttal. |
| `s0`, `s1`, `q0` | Verified original and final scores and original confidence when available. This implementation does not infer original scores/confidence from a live review; the included path populates them from paired ICLR 2023 snapshots for engaged threads. |
| `delta_s_snapshot`, `delta_s_eval`, `delta_s_source` | Snapshot-derived direction when available, directional supervision, and `snapshot`, `llm` or `missing`. A missing label is JSON `null`. |
| `silver_status`, `silver_model` | Optional extractor outcome (`raise`, `keep`, `lower`, `skip`, `invalid`) and model identifier, separate from the evaluation label. |
| `paper_decision`, `paper_acceptance_track` | Normalized public outcome and optional poster/spotlight/oral track; neither is model input. |
| `retracted` | Paper-level tombstone, consistent across its threads. |

Local `hydrate` output contains manuscript, review, rebuttal and continuation text; the prep command separates model inputs from references. No note contents, rationale text, author/reviewer identities or PDFs are in the release schema.
