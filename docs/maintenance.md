# Maintenance

## Add A Venue

1. Add a venue-year to `configs/venues.json` (or pass a reviewed custom file with `--config`). Verify the submission invitation and API version against OpenReview. Check that public notes expose a visible rebuttal phase and that engagement is distinguishable; missing public records are not necessarily actual reviewer silence.
2. Crawl to a new local cache. Build a small trial and manually verify note roles, reply ancestry, review fields, decisions and timestamps. Add a synthetic regression test for a new note shape before using a broad fallback. Record collection time in UTC, API version, invitation IDs, canonical venue, and raw-cache hashes in a private build record. Run the test suite.
3. Run the full crawl and build, reconstruct local text, and validate label provenance. When repeated submissions share a manuscript but have distinct forum IDs, keep an equivalence list and exclude any evaluation overlap before training. Only ICLR 2023 uses score snapshots in this version; any new snapshot-backed venue requires a reviewed rubric and a protocol update.
4. If generating silver labels, store prompt/model version, date, batch IDs, failures, and checksums in the private build record. Review a sample of all four outcomes; never substitute `keep` for a missing or ambiguous label. Do not overwrite the historical extraction cache.

## Freeze A Version

Pass disjoint input shards to `release --threads`. The validator rejects duplicate IDs, unsupported label provenance, inconsistent paper state, and metadata fields not on the release allowlist. An initial release without `--test-ids` has an empty test and should be considered exploratory. To audit a purported reproduction of the manuscript, also pass `--check-paper`; it checks corpus, extraction and test counts, the extractor family, and completeness of note references. It does not authenticate the supplied ID list or the underlying inputs. The authors must confirm the canonical files independently.

Non-major updates must preserve thread IDs and frozen test membership, order, label, and label source. A new version can add venues and record metadata corrections without touching earlier release directories. Only an explicitly versioned major update may replace the frozen set. Use `--previous` for every update to enforce these rules. Carry forward the previous metadata plus any new, nonoverlapping shards; if a shard corrects existing rows, replace those records in the input rather than appending duplicates.

```sh
python3.11 -m rebuttalthreads release --version 1.1.0 --previous releases/1.0.0 \
  --threads releases/1.0.0/threads.jsonl work/new-venue-labelled.jsonl \
  --retractions work/retracted_paper_ids.json --out releases/1.1.0
python3.11 -m rebuttalthreads validate --release releases/1.1.0
```

`--retractions` takes a JSON list of paper IDs and is optional. Confirm retraction with the venue/public record rather than treating a transient API error as a removal. All threads of a retracted paper remain in metadata with `retracted: true` and are removed from active subsets; `test_frozen` continues to document the original set. Retractions carry forward; prior releases are not rewritten.

Before publishing, review the audited release counts and file list, confirm redistribution terms and attribution, update the changelog, and attach only the validated text-free artifacts. Keep caches, manuscripts, reviews, raw model responses, and credentials out of the public repository. Report benchmark issues using venue-year and affected note IDs without copying review text or reviewer signatures.
