"""Import generated artifacts from the AC-copilot research workspace."""

from pathlib import Path

from .io import index, read_jsonl
from .labels import attach, on_scale
from .threads import metadata, normalized_decision


def archived_rows(source):
    for row in read_jsonl(source):
        if not (row.get("initial_review_text") or "").strip() or not (row.get("rebuttal_text") or "").strip():
            raise ValueError(f"{row['thread_id']}: historical row lacks review or rebuttal text")
        engaged = row["engagement_label"] == "engaged"
        if row["engagement_label"] not in ("engaged", "silent") or engaged != bool((row.get("followup_discussion_text") or "").strip()):
            raise ValueError(f"{row['thread_id']}: historical engagement does not match the text")
        result = metadata(row["paper_id"], row["review_id"], row["venue"], row["year"], engaged,
                          normalized_decision(row.get("paper_decision")), followups=None if engaged else [])
        if result["thread_id"] != row["thread_id"]:
            raise ValueError(f"{row['thread_id']}: noncanonical historical thread ID")
        yield result


def archived_snapshots(source):
    for row in read_jsonl(source):
        s0, s1 = (on_scale(row[k], 1, 10) for k in ("pre_rebuttal_score", "post_rebuttal_score"))
        q0 = on_scale(row.get("reviewer_confidence"), 1, 10)
        if s0 is not None and s1 is not None:
            yield {"thread_id": row["thread_id"], "s0": s0, "s1": s1,
                   "q0": q0 if q0 is not None and q0 <= 5 else None}


def archived_silver(source):
    for row in read_jsonl(source):
        yield {"thread_id": row["instance_id"], "label": row.get("silver_label"), "model": row.get("model")}


def import_archive(root):
    root = Path(root) / "data"
    processed = root / "processed"
    rows = archived_rows(processed / "rebuttal_threads_v3/continuation_instances.jsonl")
    snapshots = index(archived_snapshots(processed / "iclr2023_public_v1/review_threads.jsonl"), "thread_id")
    silver = index(archived_silver(root / "silver_labels/tier_b_full_v1.jsonl"), "thread_id")
    # The snapshot file covers more ICLR-2023 reviews than the rebuttal-filtered corpus.
    return attach(rows, snapshots, silver, allow_unmatched=True)
