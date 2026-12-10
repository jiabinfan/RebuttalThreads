"""Reconstruct reviewer threads and keep text separate from release metadata."""

import html
import re
from collections import defaultdict

from .io import read_jsonl, valid_id

REVIEW_FIELDS = (
    "review", "main_review", "summary", "summary_of_the_review", "summary_and_strengths",
    "strengths_and_weaknesses", "strengths", "weaknesses", "questions", "limitations",
    "comments", "comment", "issues", "detailed_comments", "questions_to_authors",
    "questions_to_address_in_the_rebuttal", "reasons_to_accept", "reasons_to_reject",
)
REPLY_FIELDS = ("comment", "rebuttal", "response", "author_response", "author_rebuttal", "text", "review")
SCORE_FIELDS = ("rating", "recommendation", "score", "overall_rating", "overall_assessment")
CLASSES = ("raise", "keep", "lower")
REVIEWER = re.compile(r"(?:^|/)(?:anon_?)?reviewer(?:\d+|[_-][a-z0-9]+)$", re.I)
AUTHOR = re.compile(r"(?:^|/)authors?$", re.I)


def content(note):
    return {k: v.get("value") if isinstance(v, dict) and "value" in v else v
            for k, v in (note.get("content") or {}).items()}


def clean(value):
    if not isinstance(value, str):
        return ""
    value = html.unescape(value)
    value = re.sub(r"</?(?:p|br|div|li|ul|ol|h[1-6])\b[^>]*>", "\n", value, flags=re.I)
    value = re.sub(r"</?(?:a|b|strong|em|i|span|code|pre|img|table|tr|td|blockquote)\b[^>]*>", "", value, flags=re.I)
    return re.sub(r"\n{3,}", "\n\n", value).strip()


def note_text(note, review=False):
    fields = REVIEW_FIELDS if review else REPLY_FIELDS
    values = content(note)
    parts = [(key, text) for key in fields if (text := clean(values.get(key)))]
    return "\n\n".join(f"{key}: {text}" if len(parts) > 1 else text for key, text in parts)


def paper_text(note):
    values = content(note)
    return "\n\n".join(text for key in ("title", "abstract") if (text := clean(values.get(key))))


def invitations(note):
    names = list(note.get("invitations") or []) + [note.get("invitation") or ""]
    return {re.sub(r"[ -]", "_", inv.rsplit("/", 1)[-1].lower()) for inv in names if inv}


def signatures(note, role):
    return {value for value in (note.get("signatures") or []) if role.search(value)}


def timestamp(note):
    return note.get("cdate") or note.get("tcdate") or 0


def public(note):
    return not note.get("ddate") and "everyone" in (note.get("readers") or [])


def direction(s0, s1):
    return "raise" if s1 > s0 else "lower" if s1 < s0 else "keep"


def normalized_decision(value):
    text = clean(value).lower()
    for label, pattern in (("desk_reject", r"\bdesk[- _]reject"), ("withdraw", r"\bwithdraw"),
                           ("reject", r"\breject"), ("accept", r"\baccept")):
        if re.search(pattern, text):
            return label
    return None


def record_parts(record):
    if "submission" in record:
        return record["submission"], record["notes"]
    return record["submission_note"], record["forum_notes"]


def metadata(paper_id, review_id, venue, year, engaged, decision=None, *, rebuttals=None, followups=None):
    if not valid_id(paper_id) or not valid_id(review_id):
        raise ValueError("expected public OpenReview paper and review note IDs")
    return {
        "thread_id": f"{paper_id}:{review_id}", "paper_id": paper_id,
        "review_note_id": review_id, "venue": venue, "venue_year": year,
        "rebuttal_note_ids": rebuttals, "followup_note_ids": followups,
        "engaged": engaged, "s0": None, "s1": None, "q0": None,
        "delta_s_snapshot": None, "delta_s_eval": None, "delta_s_source": "missing",
        "paper_decision": decision, "paper_acceptance_track": None, "retracted": False,
    }


def assemble(record, venue, year):
    submission, forum = record_parts(record)
    if not public(submission):
        return
    paper = submission.get("forum") or submission["id"]
    notes = {note["id"]: note for note in forum
             if note.get("forum", paper) == paper and public(note) and note.get("id") != paper}
    children = defaultdict(list)
    for note in notes.values():
        children[note.get("replyto")].append(note)
    chronological = lambda note: (timestamp(note), note["id"])
    review_types = {"official_review", "review"}
    decision_notes = sorted((n for n in notes.values()
                             if invitations(n) & {"decision", "acceptance_decision"}), key=chronological)
    value = content(decision_notes[-1]).get("decision") if decision_notes else None
    decision = normalized_decision(value or content(submission).get("decision"))
    decision_text = clean(value).lower()
    track = next((t for t in ("oral", "spotlight", "poster") if re.search(rf"\b{t}\b", decision_text)), None)
    global_rebuttals = [n for n in children[paper] if signatures(n, AUTHOR) and note_text(n)
                        and invitations(n) & {"rebuttal", "author_rebuttal", "author_response", "response"}]
    for review in sorted(children[paper], key=chronological):
        rid = review["id"]
        if not (invitations(review) & review_types and timestamp(review) and note_text(review, review=True)):
            continue
        reviewers = signatures(review, REVIEWER)
        if len(reviewers) != 1:
            continue
        visited = {rid}

        def branch_walk(root):
            pending = list(children[root])
            while pending:
                note = pending.pop()
                nid = note["id"]
                if nid in visited or invitations(note) & review_types:
                    continue
                visited.add(nid)
                yield note
                pending.extend(children[nid])

        branch = list(branch_walk(rid))
        linked = [n for n in branch if signatures(n, AUTHOR) and note_text(n) and timestamp(n) > timestamp(review)]
        shared = [n for n in global_rebuttals if timestamp(n) > timestamp(review)] if not linked else []
        rebuttals = sorted(linked or shared, key=chronological)
        if not rebuttals:
            continue
        # A shared response may have same-reviewer replies under its own branch.
        candidates = branch + [n for r in shared for n in branch_walk(r["id"])]
        followups = sorted((n for n in candidates if signatures(n, REVIEWER) == reviewers
                            and timestamp(n) > timestamp(rebuttals[0]) and note_text(n)), key=chronological)
        if followups:
            rebuttals = [n for n in rebuttals if timestamp(n) < timestamp(followups[0])]
        row = metadata(paper, rid, venue, year, bool(followups), decision,
                       rebuttals=[n["id"] for n in rebuttals], followups=[n["id"] for n in followups])
        row["paper_acceptance_track"] = track if decision == "accept" else None
        yield row, text_record(row, submission, review, rebuttals, followups)


def text_record(row, submission, review, rebuttals, followups):
    return {
        "thread_id": row["thread_id"], "paper_text": paper_text(submission),
        "review_text": note_text(review, review=True),
        "rebuttal_text": "\n\n".join(filter(None, map(note_text, rebuttals))),
        "continuation_text": "\n\n".join(filter(None, map(note_text, followups))),
    }


def build(path, venue, year):
    seen = set()
    for record in read_jsonl(path):
        for row, text in assemble(record, venue, year):
            tid = row["thread_id"]
            if tid in seen:
                raise ValueError(f"duplicate thread {tid}")
            seen.add(tid)
            yield row, text
