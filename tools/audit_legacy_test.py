"""Compare the historical experiment cohort to the imported supervision. Never creates a split."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rebuttalthreads.io import index, read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-root", type=Path, required=True)
    parser.add_argument("--threads", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.legacy_root.resolve() / "scripts"))
    from aggregate_main_table_1467 import build_combined_1467

    golds, _, _ = build_combined_1467()
    rows = index(read_jsonl(args.threads), "thread_id")
    provenance, comparisons = Counter(), Counter()
    for tid, historical in golds.items():
        row = rows.get(tid)
        if not row:
            provenance["absent_from_corpus"] += 1
            continue
        cohort = "ICLR-2023" if (row["venue"], row["venue_year"]) == ("ICLR", 2023) else "other_venues"
        provenance[cohort] += 1
        extracted = row.get("silver_status") or row["delta_s_eval"] or "missing"
        comparisons[f"{cohort}/{historical}/{extracted}"] += 1
    print(json.dumps({"legacy_threads": len(golds), "legacy_classes": dict(Counter(golds.values())),
                      "legacy_cohorts": dict(provenance), "legacy_vs_archive": dict(comparisons)},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
