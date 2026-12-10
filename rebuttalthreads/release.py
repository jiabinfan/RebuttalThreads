"""Validate, freeze, and audit text-free corpus releases."""

import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from .io import index, read_json, read_jsonl, sha256, valid_id, write_json, write_jsonl
from .threads import CLASSES, direction, metadata

FILES = {"threads.jsonl", "splits.json", "stats.json"}
FIELDS = set(metadata("paper", "review", "ICLR", 2023, False))
SILVER_FIELDS = {"silver_status", "silver_model"}
PAPER_COUNTS = dict(threads=123043, papers=29116, engaged=64725, silent=58318,
                    snapshot_labelled=4966, silver_attempted=58077, silver_valid=57222,
                    llm_labelled=46703, test=1467, test_snapshot=788, test_llm=679)
PAPER_TEST_CLASSES = {"raise": 508, "keep": 926, "lower": 33}


def validate_row(row):
    tid = row.get("thread_id")

    def require(condition, message):
        if not condition:
            raise ValueError(f"{tid}: {message}")

    require(FIELDS <= row.keys() <= FIELDS | SILVER_FIELDS, "missing or unexpected metadata fields")
    pid, rid = row["paper_id"], row["review_note_id"]
    require(valid_id(pid) and valid_id(rid) and tid == f"{pid}:{rid}", "invalid stable thread ID")
    require(isinstance(row["venue"], str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,31}", row["venue"])
            and type(row["venue_year"]) is int and 1900 <= row["venue_year"] <= 2200, "invalid venue/year")
    require(type(row["engaged"]) is bool and type(row["retracted"]) is bool, "flags must be boolean")
    used = {pid, rid}
    for key in ("rebuttal_note_ids", "followup_note_ids"):
        ids = row[key]
        require(ids is None or (isinstance(ids, list) and all(valid_id(i) for i in ids)), f"invalid {key}")
        if ids is not None:
            require(len(ids) == len(set(ids)) and used.isdisjoint(ids), f"repeated note in {key}")
            used.update(ids)
            require(bool(ids) == (key == "rebuttal_note_ids" or row["engaged"]), f"invalid {key} presence")
    require(row["paper_decision"] in (None, "accept", "reject", "withdraw", "desk_reject"), "invalid decision")
    track = row["paper_acceptance_track"]
    require(track is None or (row["paper_decision"] == "accept" and track in ("poster", "oral", "spotlight")),
            "invalid acceptance track")
    for key, top in (("s0", 10), ("s1", 10), ("q0", 5)):
        value = row[key]
        require(value is None or (type(value) in (int, float) and 1 <= value <= top), f"invalid {key} range")
    source, label = row["delta_s_source"], row["delta_s_eval"]
    status = row.get("silver_status")
    require(source in ("snapshot", "llm", "missing"), "invalid label source")
    require(status in (None, "skip", "invalid", *CLASSES), "invalid silver status")
    model = row.get("silver_model")
    require(model is None or (status is not None and isinstance(model, str)
                              and re.fullmatch(r"[A-Za-z0-9._:-]{1,120}", model)), "invalid model ID")
    is_snapshot_venue = (row["venue"], row["venue_year"]) == ("ICLR", 2023)
    if not row["engaged"]:
        require(source == "missing" and status is None, "silent thread has supervision")
    if status is not None:
        require(not is_snapshot_venue and row["engaged"], "silver status out of scope")
    if source == "snapshot":
        s0, s1 = row["s0"], row["s1"]
        require(is_snapshot_venue and s0 is not None and s1 is not None and
                label == row["delta_s_snapshot"] == direction(s0, s1), "invalid snapshot label")
    else:
        require(row["s1"] is None and row["delta_s_snapshot"] is None, "unproven snapshot fields")
    if source == "missing":
        require(label is None and status not in CLASSES, "missing source has directional label")
    elif source == "llm":
        require(label in CLASSES and status == label and not is_snapshot_venue, "inconsistent silver label")


def split_rows(records, frozen):
    if (not isinstance(frozen, list) or any(not isinstance(tid, str) or tid not in records for tid in frozen)
            or len(frozen) != len(set(frozen))):
        raise ValueError("frozen test IDs must be a unique list of known thread IDs")
    for tid in frozen:
        if not records[tid]["engaged"] or records[tid]["delta_s_eval"] not in CLASSES:
            raise ValueError(f"frozen test ID is not directionally labelled: {tid}")
    blocked_papers = {records[tid]["paper_id"] for tid in frozen}
    active = sorted(tid for tid in records if not records[tid]["retracted"])
    test = [tid for tid in frozen if not records[tid]["retracted"]]
    labelled = [tid for tid in active if records[tid]["delta_s_eval"] in CLASSES]
    return {
        "test_frozen": frozen, "test": test,
        "test_snapshot": [tid for tid in test if records[tid]["delta_s_source"] == "snapshot"],
        "test_llm": [tid for tid in test if records[tid]["delta_s_source"] == "llm"],
        "engaged": [tid for tid in active if records[tid]["engaged"]],
        "silent": [tid for tid in active if not records[tid]["engaged"]],
        "snapshot_labelled": [tid for tid in labelled if records[tid]["delta_s_source"] == "snapshot"],
        "llm_labelled": [tid for tid in labelled if records[tid]["delta_s_source"] == "llm"],
        "development_pool": [tid for tid in labelled if records[tid]["paper_id"] not in blocked_papers],
    }


def statistics(records, splits):
    counts = {name: len(ids) for name, ids in splits.items()}
    counts.update(threads=len(records), papers=len({r["paper_id"] for r in records.values()}),
                  retracted=sum(r["retracted"] for r in records.values()))
    by_venue = defaultdict(Counter)
    statuses, models = Counter(), Counter()
    for row in records.values():
        label = row.get("silver_status")
        if label:
            statuses[label] += 1
            models[row.get("silver_model") or "unknown"] += 1
        venue = by_venue[f"{row['venue']}-{row['venue_year']}"]
        venue["threads"] += 1
        venue["engaged" if row["engaged"] else "silent"] += 1
        venue[row["delta_s_source"]] += 1
        if label:
            venue["silver_attempted"] += 1
            venue["silver_" + label] += 1
    counts.update(silver_attempted=sum(statuses.values()), silver_valid=sum(statuses.values()) - statuses["invalid"])
    return {"counts": counts, "test_classes": dict(Counter(records[t]["delta_s_eval"] for t in splits["test"])),
            "silver_status": dict(statuses), "silver_models": dict(models), "venues": dict(by_venue)}


def checked_records(rows):
    records = index(rows, "thread_id")
    if not records:
        raise ValueError("empty thread metadata")
    venues, retracted = {}, {}
    for row in records.values():
        validate_row(row)
        paper = row["paper_id"]
        venue = (row["venue"], row["venue_year"])
        if venues.setdefault(paper, venue) != venue or retracted.setdefault(paper, row["retracted"]) != row["retracted"]:
            raise ValueError(f"{paper}: inconsistent venue or retraction across threads")
    return records


def version_tuple(version):
    if not isinstance(version, str) or not re.fullmatch(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)", version):
        raise ValueError("version must be MAJOR.MINOR.PATCH")
    return tuple(map(int, version.split(".")))


def paper_profile(stats, records):
    mismatches = {k: (stats["counts"][k], v) for k, v in PAPER_COUNTS.items() if stats["counts"][k] != v}
    expected_model = all(re.fullmatch(r"gpt-5\.4-mini(?:-\d{4}-\d{2}-\d{2})?", m) for m in stats["silver_models"])
    unresolved = sum(r["rebuttal_note_ids"] is None or r["followup_note_ids"] is None for r in records.values())
    if mismatches or stats["test_classes"] != PAPER_TEST_CLASSES or not expected_model or unresolved:
        raise ValueError(f"paper profile mismatch (actual, expected): {mismatches}; "
                         f"test classes={stats['test_classes']}; silver models={stats['silver_models']}; "
                         f"unresolved note references={unresolved}")


def validate_release(path):
    path = Path(path)
    if {p.name for p in path.iterdir()} != FILES | {"manifest.json"}:
        raise ValueError("release directory has missing or unexpected files")
    manifest = read_json(path / "manifest.json")
    version_tuple(manifest["version"])
    if manifest["schema_version"] != 1 or manifest["profile"] not in ("candidate", "paper-counts-checked"):
        raise ValueError("unknown release schema/profile")
    if manifest["sha256"] != {name: sha256(path / name) for name in FILES}:
        raise ValueError("release checksum mismatch")
    records = checked_records(read_jsonl(path / "threads.jsonl"))
    splits = read_json(path / "splits.json")
    if split_rows(records, splits["test_frozen"]) != splits:
        raise ValueError("stored splits differ from recomputed membership")
    stats = statistics(records, splits)
    if stats != read_json(path / "stats.json"):
        raise ValueError("stored statistics differ from recomputed statistics")
    if manifest["profile"] == "paper-counts-checked":
        paper_profile(stats, records)
    return manifest, records, splits, stats


def freeze(path, rows, frozen, version, *, previous=None, retractions=(), check_paper=False):
    path = Path(path)
    new_version = version_tuple(version)
    if path.exists():
        raise ValueError(f"release path already exists: {path}")
    records = checked_records(rows)
    if previous:
        old, old_rows, old_splits, _ = validate_release(previous)
        old_version = version_tuple(old["version"])
        if new_version <= old_version:
            raise ValueError("new version must be higher than previous version")
        if old_version[0] == new_version[0]:
            if old_rows.keys() - records.keys():
                raise ValueError("non-major releases must retain previously released thread IDs")
            if frozen is not None and frozen != old_splits["test_frozen"]:
                raise ValueError("non-major releases cannot change frozen test membership or order")
            frozen = old_splits["test_frozen"]
            for tid in frozen:
                previous_label = (old_rows[tid]["delta_s_source"], old_rows[tid]["delta_s_eval"])
                next_label = (records[tid]["delta_s_source"], records[tid]["delta_s_eval"])
                if next_label != previous_label:
                    raise ValueError(f"non-major releases cannot change frozen test supervision: {tid}")
    else:
        old_rows = {}
    retracted_papers = {r["paper_id"] for r in old_rows.values() if r["retracted"]} | set(retractions)
    retracted_papers |= {r["paper_id"] for r in records.values() if r["retracted"]}
    if set(retractions) - {r["paper_id"] for r in records.values()}:
        raise ValueError("unknown paper ID in retraction list")
    for tid, row in records.items():
        if row["paper_id"] in retracted_papers:
            records[tid] = dict(row, retracted=True)
    splits = split_rows(records, [] if frozen is None else frozen)
    stats = statistics(records, splits)
    if check_paper:
        if frozen is None:
            raise ValueError("paper profile requires a curated, frozen test ID list")
        paper_profile(stats, records)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".release-") as staging:
        stage = Path(staging) / "release"
        stage.mkdir()
        write_jsonl(stage / "threads.jsonl", (records[tid] for tid in sorted(records)))
        write_json(stage / "splits.json", splits)
        write_json(stage / "stats.json", stats)
        manifest = {"version": version, "schema_version": 1,
                    "profile": "paper-counts-checked" if check_paper else "candidate",
                    "previous_version": old["version"] if previous else None,
                    "sha256": {name: sha256(stage / name) for name in sorted(FILES)}}
        write_json(stage / "manifest.json", manifest)
        stage.rename(path)
    return stats
