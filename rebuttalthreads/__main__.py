"""Build, label, hydrate, and validate the RebuttalThreads benchmark."""

import argparse
import json
import sys
from pathlib import Path
from urllib.error import URLError

from . import archive, labels, openreview, release, threads
from .io import index, read_json, read_jsonl, write_jsonl

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/venues.json"


def cli():
    parser = argparse.ArgumentParser(prog="python -m rebuttalthreads", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name, help_, *options):
        p = sub.add_parser(name, help=help_)
        for option in options:
            p.add_argument("--" + option, type=Path, required=True)
        return p

    def source_config(p):
        p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        p.add_argument("--delay", type=float, default=0.5, help="minimum seconds between public requests")

    p = command("crawl", "Cache one venue's anonymous public OpenReview forums", "out")
    p.add_argument("--venue", required=True, help="venue-year, e.g. ICLR-2025")
    p.add_argument("--limit", type=int, help="cap submissions for a smoke test")
    source_config(p)

    p = command("build", "Build text-free threads from a raw forum cache", "raw", "out")
    p.add_argument("--venue", required=True)

    p = command("hydrate", "Recover text locally from note IDs", "threads", "out")
    p.add_argument("--raw", type=Path, help="read notes from a frozen cache instead of the live API")
    p.add_argument("--pre-raw", type=Path, help="recover the submission and initial review from a pre-rebuttal cache")
    p.add_argument("--ids", type=Path, help="JSON list of thread IDs; defaults to all active rows")
    p.add_argument("--pdf", action="store_true", help="try public PDFs via pdftotext; otherwise use title/abstract")
    source_config(p)

    p = command("snapshot-index", "Join two frozen score snapshots by paper and review note IDs", "pre", "post", "out")
    p.add_argument("--pre-date", required=True)
    p.add_argument("--post-date", required=True)
    p.add_argument("--scale", nargs=2, type=float, default=(1, 10), metavar=("MIN", "MAX"))

    p = command("silver-requests", "Prepare offline OpenAI Batch requests for eligible follow-ups", "threads", "local-text", "out")
    p.add_argument("--model", default="gpt-5.4-mini")

    p = command("silver-results", "Convert Batch responses to text-free labels, retaining skips and failures", "requests", "out")
    p.add_argument("--responses", nargs="+", type=Path, required=True)

    p = command("label", "Attach snapshot and/or directional silver labels", "threads", "out")
    p.add_argument("--snapshots", type=Path)
    p.add_argument("--silver", type=Path)
    p.add_argument("--allow-unmatched", action="store_true", help="join a subset of a larger label index")

    command("import-archive", "Import metadata from the local AC-copilot experiment artifacts", "legacy-root", "out")

    p = command("release", "Write a versioned checksum-verified corpus and split bundle", "out")
    p.add_argument("--threads", type=Path, nargs="+", required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--test-ids", type=Path, help="curated, frozen list of evaluation thread IDs")
    p.add_argument("--previous", type=Path, help="compare to a prior release and carry its frozen split forward")
    p.add_argument("--retractions", type=Path, help="JSON list of retracted paper IDs")
    p.add_argument("--check-paper", action="store_true", help="require the published counts and extractor model")

    command("validate", "Verify a release's schema, split invariants, counts, and checksums", "release")

    p = command("prepare", "Separate local inference inputs from evaluation references", "release", "local-text", "out")
    p.add_argument("--split", default="test")
    return parser


def id_list(path):
    result = read_json(path)
    if (not isinstance(result, list) or any(not isinstance(i, str) or not i for i in result)
            or len(result) != len(set(result))):
        raise ValueError(f"{path}: expected a JSON list of unique IDs")
    return result


def prepare(args):
    _, rows, splits, _ = release.validate_release(args.release)
    if args.split == "test_frozen" or args.split not in splits or not splits[args.split]:
        raise ValueError("prepare requires a nonempty active split")
    selected = set(splits[args.split])
    local = index((r for r in read_jsonl(args.local_text) if r["thread_id"] in selected), "thread_id")
    keys = ("paper_text", "review_text", "rebuttal_text")
    inputs, refs = [], []
    for tid in splits[args.split]:
        text = local.get(tid, {})
        if any(not isinstance(text.get(k), str) or not text[k].strip() for k in keys):
            raise ValueError(f"{tid}: missing paper, review or rebuttal text")
        followup = text.get("continuation_text")
        if not isinstance(followup, str) or bool(followup.strip()) != rows[tid]["engaged"]:
            raise ValueError(f"{tid}: local continuation does not match engagement")
        inputs.append({"thread_id": tid, **{k: text[k] for k in keys}})
        refs.append({"thread_id": tid, "continuation_text": followup or None,
                     "delta_s_eval": rows[tid]["delta_s_eval"], "delta_s_source": rows[tid]["delta_s_source"]})
    args.out.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.out / "inputs.jsonl", inputs)
    write_jsonl(args.out / "references.jsonl", refs)


def main():
    parser = cli()
    args = parser.parse_args()
    cmd = args.command
    try:
        if hasattr(args, "delay") and not (0 <= args.delay < float("inf")):
            raise ValueError("delay must be finite and nonnegative")
        if cmd == "crawl":
            if args.limit is not None and args.limit < 1:
                raise ValueError("limit must be positive")
            api, invitation = read_json(args.config)[args.venue]
            openreview.crawl(args.out, api, invitation, args.delay, args.limit)
        elif cmd == "build":
            venue, year = args.venue.rsplit("-", 1)
            write_jsonl(args.out, (row for row, _ in threads.build(args.raw, venue, int(year))))
        elif cmd == "hydrate":
            if args.pdf:
                import shutil
                if not shutil.which("pdftotext"):
                    raise ValueError("--pdf requires pdftotext (Poppler) on PATH")
            rows = release.checked_records(read_jsonl(args.threads))
            selected = [rows[i] for i in id_list(args.ids)] if args.ids else list(rows.values())
            write_jsonl(args.out, openreview.hydrate(selected, read_json(args.config), args.delay,
                                                     args.raw, args.pdf, args.pre_raw))
        elif cmd == "snapshot-index":
            if args.pre.resolve() == args.post.resolve():
                raise ValueError("pre and post snapshot paths must differ")
            write_jsonl(args.out, labels.snapshot_index(args.pre, args.post, args.pre_date, args.post_date, *args.scale))
        elif cmd == "silver-requests":
            local = index(({k: r[k] for k in ("thread_id", "continuation_text")} for r in read_jsonl(args.local_text)),
                          "thread_id")
            write_jsonl(args.out, labels.batch_requests(read_jsonl(args.threads), local, args.model))
        elif cmd == "silver-results":
            write_jsonl(args.out, labels.batch_labels(args.responses, index(read_jsonl(args.requests), "custom_id")))
        elif cmd == "label":
            snapshots = index(read_jsonl(args.snapshots), "thread_id") if args.snapshots else {}
            silver = index(read_jsonl(args.silver), "thread_id") if args.silver else {}
            if not args.snapshots and not args.silver:
                raise ValueError("label requires --snapshots or --silver")
            write_jsonl(args.out, labels.attach(read_jsonl(args.threads), snapshots, silver, allow_unmatched=args.allow_unmatched))
        elif cmd == "import-archive":
            write_jsonl(args.out, archive.import_archive(args.legacy_root))
        elif cmd == "release":
            stats = release.freeze(args.out, (r for p in args.threads for r in read_jsonl(p)),
                                   id_list(args.test_ids) if args.test_ids else None, args.version,
                                   previous=args.previous, retractions=id_list(args.retractions) if args.retractions else (),
                                   check_paper=args.check_paper)
            print(json.dumps(stats, indent=2, sort_keys=True))
        elif cmd == "validate":
            manifest, _, _, stats = release.validate_release(args.release)
            print(json.dumps({"manifest": manifest, "counts": stats["counts"]}, indent=2, sort_keys=True))
        else:
            prepare(args)
    except (OSError, URLError, ValueError, KeyError) as exc:
        print(f"{cmd}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
