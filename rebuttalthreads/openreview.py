"""Anonymous OpenReview access. Fail closed when a page or note is missing."""

import json
import subprocess
import time
from functools import lru_cache
from tempfile import TemporaryDirectory
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .io import index, read_jsonl, valid_id, write_jsonl
from .threads import public, record_parts, text_record

API = {"v1": "https://api.openreview.net", "v2": "https://api2.openreview.net"}


def request(url, delay, max_bytes=30_000_000):
    for attempt in range(4):
        time.sleep(delay if attempt == 0 else max(delay, 2**attempt))
        try:
            req = Request(url, headers={"User-Agent": "RebuttalThreads-benchmark/0.1"})
            with urlopen(req, timeout=45) as response:
                data = response.read(max_bytes + 1)
                if len(data) > max_bytes:
                    raise ValueError("OpenReview response exceeds configured size limit")
                return data
        except HTTPError as exc:
            if attempt == 3 or exc.code not in {429, 500, 502, 503, 504}:
                raise
        except (URLError, TimeoutError):
            if attempt == 3:
                raise


def notes(api, delay, **filters):
    seen = set()
    after = None
    while True:
        params = dict(filters, limit=1000)
        if api == "v2" and after:
            params["after"] = after
        elif api == "v1":
            params["offset"] = len(seen)
        payload = json.loads(request(API[api] + "/notes?" + urlencode(params), delay))
        page = payload["notes"]
        if not isinstance(page, list):
            raise ValueError("unexpected OpenReview response: notes is not a list")
        if not page:
            return
        for note in page:
            nid = note["id"]
            if nid in seen:
                raise ValueError(f"OpenReview pagination repeated note {nid}; retry the crawl")
            seen.add(nid)
            if public(note):
                yield note
        after = page[-1]["id"]


def crawl(path, api, invitation, delay, limit):
    if Path(path).exists():
        raise ValueError(f"raw snapshot already exists: {path}; choose a new path")

    def forums():
        from itertools import islice

        submissions = notes(api, delay, invitation=invitation)
        if limit is not None:
            submissions = islice(submissions, limit)
        count = 0
        for submission in submissions:
            paper = submission.get("forum") or submission["id"]
            replies = [n for n in notes(api, delay, forum=paper) if n["id"] != paper]
            count += 1
            yield {"submission": submission, "notes": replies}
        if not count:
            raise ValueError("no public submissions returned; verify venue invitation and API version")

    write_jsonl(path, forums())


def pdf_text(api, paper, delay):
    data = request(API[api] + "/pdf?" + urlencode({"id": paper}), delay)
    if not data.startswith(b"%PDF-"):
        raise ValueError(f"OpenReview did not return a PDF for {paper}")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "paper.pdf"
        path.write_bytes(data)
        extracted = subprocess.run(["pdftotext", "-enc", "UTF-8", str(path), "-"], check=True,
                                   capture_output=True, text=True, encoding="utf-8", timeout=120)
    return extracted.stdout.strip()[:12000]


def hydrate(rows, configs, delay=0.5, raw_path=None, include_pdf=False, pre_raw_path=None):
    wanted = {}
    for row in rows:
        if row["retracted"]:
            continue
        wanted.setdefault(row["paper_id"], set()).update([
            row["review_note_id"], *(row["rebuttal_note_ids"] or []), *(row["followup_note_ids"] or []),
        ])

    def cached_forums(path):
        found = {}
        for record in read_jsonl(path):
            submission, replies = record_parts(record)
            paper = submission.get("forum") or submission["id"]
            if paper in wanted:
                if paper in found:
                    raise ValueError(f"repeated forum in raw cache: {paper}")
                found[paper] = (submission, [n for n in replies if n.get("id") in wanted[paper]])
        return found

    raw = cached_forums(raw_path) if raw_path else None
    pre = cached_forums(pre_raw_path) if pre_raw_path else None
    if include_pdf and pre is not None:
        raise ValueError("live PDFs cannot be combined with frozen pre-rebuttal inputs")

    @lru_cache(maxsize=32)
    def forum(api, paper):
        if raw is not None:
            return raw[paper]
        found = index(notes(api, delay, forum=paper), "id")
        if paper not in found:
            found.update(index(notes(api, delay, id=paper), "id"))
        return found.pop(paper), list(found.values())

    @lru_cache(maxsize=32)
    def body(api, paper):
        try:
            return pdf_text(api, paper, delay)
        except HTTPError as exc:
            if exc.code not in {403, 404}:
                raise
            return ""

    for row in sorted(rows, key=lambda r: (r["paper_id"], r["thread_id"])):
        if row["retracted"]:
            continue
        paper, rid = row["paper_id"], row["review_note_id"]
        api = configs[f"{row['venue']}-{row['venue_year']}"][0] if include_pdf or not raw_path else None
        if row["rebuttal_note_ids"] is None or row["followup_note_ids"] is None:
            raise ValueError(f"{row['thread_id']}: historical note references incomplete; use frozen local text")
        if not valid_id(paper):
            raise ValueError(f"invalid OpenReview paper ID: {paper!r}")
        try:
            submission, replies = forum(api, paper)
            if not public(submission):
                raise ValueError(f"non-public or deleted submission: {paper}")
            found = index((n for n in replies if public(n) and n.get("forum", paper) == paper), "id")
            review = found[rid]
            if pre is not None:
                submission, before = pre[paper]
                if not public(submission):
                    raise ValueError(f"non-public or deleted pre-rebuttal submission: {paper}")
                review = index((n for n in before if public(n) and n.get("forum", paper) == paper), "id")[rid]
            result = text_record(row, submission, review, [found[i] for i in row["rebuttal_note_ids"]],
                                 [found[i] for i in row["followup_note_ids"]])
        except KeyError as exc:
            raise ValueError(f"{row['thread_id']}: missing public note/forum {exc}; do not substitute text") from exc
        if not result["review_text"] or not result["rebuttal_text"] or bool(result["continuation_text"]) != row["engaged"]:
            raise ValueError(f"{row['thread_id']}: hydrated text no longer matches metadata")
        full = body(api, paper) if include_pdf else ""
        result["paper_text_source"] = "pdf" if full else "title_abstract" if result["paper_text"] else "missing"
        result["input_note_source"] = "frozen_pre" if pre is not None else "cached" if raw is not None else "live"
        if full:
            result["paper_text"] = full
        yield result
