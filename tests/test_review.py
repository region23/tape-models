"""Tests for the proposal, deduplication and the published evidence."""
import json
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

from scripts import review

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from scripts import compat


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.pins = json.loads((ROOT / "sources.json").read_text())
        self.row = next(r for r in self.pins["sources"] if r["id"] == "tinyasr-ru-it")
        self.item = dict(self.row, kind="weights", pinned_sha256=self.row["sha256"],
                         revision="1"*40, sha256="2"*64, source_sha256="3"*64,
                         license_changed=False)
        self.report = {"errors": [], "candidates": [self.item]}

    def test_only_three_pin_fields_change(self):
        other = review.proposal(self.pins, self.report)
        diff = [k for a, b in zip(self.pins["sources"], other["sources"]) for k in a if a[k] != b[k]]
        self.assertCountEqual(diff, ["revision", "sha256", "source_sha256"])

    def test_license_change_blocks_proposal(self):
        self.item["license_changed"] = True
        self.assertIsNone(review.proposal(self.pins, self.report))

    def test_pinned_origin(self):
        self.item["repo"] = "other/repo"
        with self.assertRaises(ValueError):
            review.proposal(self.pins, self.report)

    def test_invalid_revision(self):
        self.item["revision"] = "main"
        with self.assertRaises(ValueError):
            review.proposal(self.pins, self.report)

    def test_no_proposal_for_checkpoint(self):
        self.item.update(kind="checkpoint", id="redimnet2")
        self.assertIsNone(review.proposal(self.pins, self.report))

    @patch.dict("os.environ", {"GITHUB_REPOSITORY": "owner/repo", "GITHUB_RUN_ID": "42"})
    @patch.object(review, "gh")
    def test_notification_is_not_repeated(self, gh):
        gh.return_value = ""
        review.notify(self.report)
        self.assertEqual(gh.call_count, 2)
        args = gh.call_args.args
        self.assertEqual(args[:2], ("issue", "create"))
        gh.reset_mock()
        gh.return_value = args[3]
        review.notify(self.report)
        gh.assert_called_once()

    def test_reject_bad_word_timestamps_or_missing_speech(self):
        for body in (b"", b'[{"start":2,"end":1,"text":"x"}]', b'[{"start":0,"end":9,"text":"x"}]'):
            with self.assertRaises(ValueError):
                compat.validate(body, "x", 3)
        self.assertEqual(compat.validate(b"", None, 3), 0)

    def test_pair_metrics_are_reproducible(self):
        report = ROOT / "reports" / "tinyasr-ru-it-v2"
        analyze = runpy.run_path(str(report / "score_mixed.py"))["analyze"]
        self.assertEqual(json.loads((report / "summary.json").read_text(encoding="utf-8")),
                         {"standard": analyze(report / "mixed.csv"),
                          "additional": analyze(report / "unseen.csv", extra=True)})
