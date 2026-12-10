import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rebuttalthreads import labels, openreview, release, threads
from rebuttalthreads.io import index, read_jsonl, write_jsonl

SAMPLE = Path(__file__).resolve().parents[1] / "data/sample"


def fixture():
    return list(threads.build(SAMPLE / "forums.jsonl", "ICLR", 2023))


def labelled_fixture():
    return list(labels.attach((r for r, _ in fixture()), index(read_jsonl(SAMPLE / "snapshots.jsonl"), "thread_id"), {}))


class BenchmarkTests(unittest.TestCase):
    def test_no_cross_reviewer_or_post_outcome_text_in_rebuttal(self):
        forum = next(read_jsonl(SAMPLE / "forums.jsonl"))
        forum["notes"] += [
            dict(id="otherReviewer", replyto="replyA", cdate=27, signatures=["Demo/Reviewer_other"],
                 readers=["everyone"], content={"comment": "Different reviewer."}),
            dict(id="earlyReviewer", replyto="reviewB", cdate=13, signatures=["Demo/AnonReviewer2"],
                 readers=["everyone"], content={"comment": "Before the rebuttal."}),
            dict(id="privateNote", replyto="replyB", cdate=28, signatures=["Demo/AnonReviewer2"],
                 readers=["Demo/Reviewers"], content={"comment": "Not public."}),
            dict(id="laterAuthor", replyto="followA", cdate=31, signatures=["Demo/Authors"],
                 readers=["everyone"], content={"comment": "Later author message."}),
            dict(id="noRebuttalReview", replyto="demoA", cdate=13, signatures=["Demo/AnonReviewer3"],
                 readers=["everyone"], invitation="Demo/-/Official_Review", content={"review": "No reply."}),
        ]
        built = list(threads.assemble(forum, "ICLR", 2023))
        self.assertEqual(len(built), 2)
        (engaged, text), (silent, _) = built
        self.assertEqual(engaged["rebuttal_note_ids"], ["replyA"])
        self.assertEqual(engaged["followup_note_ids"], ["followA"])
        self.assertEqual(text["rebuttal_text"], "The ablation is now reported.")
        self.assertEqual(silent["followup_note_ids"], [])

    def test_snapshot_matching_does_not_label_silence(self):
        rows = index(labelled_fixture(), "thread_id")
        self.assertEqual(rows["demoA:reviewA"]["delta_s_eval"], "keep")
        self.assertIsNone(rows["demoA:reviewB"]["delta_s_eval"])
        self.assertIsNone(rows["demoA:reviewB"]["s1"])
        self.assertEqual(rows["demoB:reviewC"]["delta_s_eval"], "lower")

    def test_snapshot_pair_has_no_single_state_fallback(self):
        raw = next(read_jsonl(SAMPLE / "forums.jsonl"))
        pre = json.loads(json.dumps(raw))
        pre["notes"][0]["content"]["rating"] = "2: low"
        raw["notes"][0]["content"]["rating"] = "4: high"
        raw["notes"][3]["content"]["rating"] = 4  # no pre snapshot for this review
        with tempfile.TemporaryDirectory() as temp:
            before, after = Path(temp) / "pre.jsonl", Path(temp) / "post.jsonl"
            write_jsonl(before, [pre])
            write_jsonl(after, [raw])
            rows = list(labels.snapshot_index(before, after, "2022-11-05", "2023-02-01", 1, 4))
        self.assertEqual([(r["thread_id"], r["s0"], r["s1"]) for r in rows], [("demoA:reviewA", 4, 10)])

    def test_silver_skip_is_not_keep_and_only_uses_followup(self):
        row, text = fixture()[0]
        row = dict(row, venue_year=2024)
        tid = row["thread_id"]
        req = list(labels.batch_requests([row], {tid: text}, "gpt-5.4-mini"))[0]
        self.assertEqual(req["body"]["messages"][1]["content"], text["continuation_text"])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "response.jsonl"
            value = json.dumps(dict(label="skip", confidence=0.95, rationale="No commitment."))
            write_jsonl(path, [dict(custom_id=tid, response=dict(status_code=200, body={"choices": [
                dict(finish_reason="stop", message={"content": value})]}))])
            results = index(labels.batch_labels([path], {tid: req}), "thread_id")
        labelled = list(labels.attach([row], {}, results))[0]
        self.assertEqual(labelled["silver_status"], "skip")
        self.assertIsNone(labelled["delta_s_eval"])
        with self.assertRaisesRegex(ValueError, "engaged"):
            list(labels.attach([dict(row, engaged=False)], {}, results))

    def test_release_retraction_preserves_frozen_ids_and_excludes_whole_paper(self):
        rows = labelled_fixture()
        sibling = dict(rows[0], thread_id="demoA:reviewD", review_note_id="reviewD",
                       rebuttal_note_ids=["replyD"], followup_note_ids=["followD"])
        rows.append(sibling)
        with tempfile.TemporaryDirectory() as temp:
            path, update = Path(temp) / "old", Path(temp) / "new"
            release.freeze(path, rows, ["demoA:reviewA"], "1.0.0")
            _, _, splits, _ = release.validate_release(path)
            self.assertEqual(splits["development_pool"], ["demoB:reviewC"])
            with self.assertRaisesRegex(ValueError, "frozen test membership"):
                release.freeze(update, rows, ["demoB:reviewC"], "1.1.0", previous=path)
            release.freeze(update, rows, None, "1.1.0", previous=path, retractions=["demoA"])
            _, _, splits, _ = release.validate_release(update)
            self.assertEqual(splits["test_frozen"], ["demoA:reviewA"])
            self.assertEqual(splits["test"], [])
            self.assertEqual(splits["silent"], [])
            self.assertEqual(release.validate_release(path)[2]["test"], ["demoA:reviewA"])
            with (update / "threads.jsonl").open("a") as f:
                f.write("\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                release.validate_release(update)

    def test_release_rejects_raw_text_and_paper_count_mismatch(self):
        rows = labelled_fixture()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "release"
            with self.assertRaisesRegex(ValueError, "unexpected metadata fields"):
                release.freeze(path, [dict(rows[0], review_text="private")], [], "1.0.0")
            with self.assertRaisesRegex(ValueError, "paper profile mismatch"):
                release.freeze(path, rows, ["demoA:reviewA"], "1.0.0", check_paper=True)
            self.assertFalse(path.exists())

    def test_offline_hydration_missing_note_fails(self):
        rows = labelled_fixture()
        hydrated = list(openreview.hydrate(rows, {}, raw_path=SAMPLE / "forums.jsonl"))
        self.assertEqual(hydrated[0]["paper_text_source"], "title_abstract")
        self.assertEqual(hydrated[0]["continuation_text"], "I will keep my score.")
        with self.assertRaisesRegex(ValueError, "missing public note"):
            list(openreview.hydrate([dict(rows[0], rebuttal_note_ids=["notFound"])], {}, raw_path=SAMPLE / "forums.jsonl"))

    def test_frozen_pre_inputs_override_live_edits(self):
        forum = next(read_jsonl(SAMPLE / "forums.jsonl"))
        forum["notes"][0]["content"]["summary"] = {"value": "Original review"}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pre.jsonl"
            write_jsonl(path, [forum])
            result, = openreview.hydrate(labelled_fixture()[:1], {}, raw_path=SAMPLE / "forums.jsonl", pre_raw_path=path)
        self.assertEqual(result["review_text"], "Original review")
        self.assertEqual(result["continuation_text"], "I will keep my score.")

    def test_pagination_does_not_trust_page_size_or_partial_duplicates(self):
        a = {"id": "abc", "readers": ["everyone"]}
        with patch.object(openreview, "request", side_effect=[json.dumps({"notes": [a]}), '{"notes":[]}']) as get:
            self.assertEqual(list(openreview.notes("v2", 0, forum="p")), [a])
            self.assertIn("after=abc", get.call_args.args[0])
        with patch.object(openreview, "request", return_value=json.dumps({"notes": [a]})):
            with self.assertRaisesRegex(ValueError, "repeated"):
                list(openreview.notes("v1", 0, forum="p"))


if __name__ == "__main__":
    unittest.main()
