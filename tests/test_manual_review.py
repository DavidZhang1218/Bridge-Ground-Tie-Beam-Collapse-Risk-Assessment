"""Check release rules independently of the Gradio button state."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.review.manual_review import Review
from modules.review.evidence import outliers, validate_edits
from modules.report import generate_report


class ManualReviewTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        image = self.root / "profile.png"
        Image.new("RGB", (100, 100), "white").save(image)
        self.row = dict(pier_id=3, direction="right", section="I", h1_m=112.3, h2_m=112.647,
                        h_cm=120, excavation_depth_m=1.547, excavation_type="full",
                        p_value=39.0625, likelihood_level=3)
        self.review = Review(self.root, {"records": [self.row]}, [self.row], image, [image], image, {})

    def decide(self, module, action="approve", note=""):
        self.review.module = module
        self.review.decide(action, note)

    def test_draft_and_direct_approval_cannot_bypass_review(self):
        self.review.prepare_draft(generate_report)
        self.assertTrue(self.review.pages[0].is_file())
        for module in "ABC":
            with self.assertRaisesRegex(ValueError, "on hold"):
                self.decide("D")
            self.assertFalse(self.review.report.exists())
            self.decide(module)
        self.assertFalse(self.review.report.exists())
        self.decide("D")
        self.assertEqual(self.review.report.read_bytes(), self.review.draft)
        self.decide("B", "flag", "Check decimal point.")
        self.assertFalse(self.review.report.exists())
        self.assertEqual(self.review.approved, {"A"})
        self.assertEqual(self.review.status("D"), "On hold")
        with self.assertRaisesRegex(ValueError, "resolved"):
            self.decide("B")
        self.decide("B", "approve", "Confirmed on the source drawing.")
        with self.assertRaisesRegex(ValueError, "on hold"):
            self.decide("D")
        self.decide("C")
        self.decide("D")
        self.decide("A", "reopen")
        audit = json.loads((self.root / "review.json").read_text())
        self.assertEqual(audit["modules"]["D"], "On hold")
        self.assertEqual(audit["history"][4]["note"], "Check decimal point.")
        self.assertEqual(self.review.approved, set())

    def test_no_pdf_without_inspecting_draft(self):
        for module in "ABC":
            self.decide(module)
        with self.assertRaisesRegex(ValueError, "preview"):
            self.decide("D")
        self.assertFalse(self.review.report.exists())

    def test_missing_values_cannot_be_approved_by_adding_a_note(self):
        for module, key in (("A", "section"), ("A", "direction"), ("B", "h1_m"), ("B", "h2_m"),
                            ("C", "h_cm"), ("C", "excavation_depth_m"), ("D", "p_value"),
                            ("D", "likelihood_level")):
            with self.subTest(key=key):
                self.review.approved = set("ABC") - {module}
                original = self.row[key]
                self.row[key] = None
                with self.assertRaises(ValueError):
                    self.decide(module, "approve", "Checked")
                self.assertTrue(self.review.blocker("D"))
                self.row[key] = original

    def test_ocr_and_issue_handling(self):
        rows = [dict(self.row, candidate_id=i, h1_m=h) for i, h in enumerate([1123, 101, 105, 110])]
        self.review.candidates = rows
        self.review.original = {"B": {f"H1_{i}": row["h1_m"] for i, row in enumerate(rows)}}
        self.assertEqual(self.review.alerts, {0: 105})
        self.assertEqual(self.review.status("B"), "Check H₁")
        table = self.review.table("B")
        self.assertIn("1123", table)
        self.assertNotIn("112.3", table)
        with self.assertRaisesRegex(ValueError, "highlighted"):
            self.decide("B")
        rows[0]["h1_m"] = 112.3
        self.assertFalse(self.review.alerts)
        self.assertIn("1123 → 112.3", self.review.table("B"))
        with self.assertRaisesRegex(ValueError, "Describe"):
            self.decide("B", "flag", "  ")
        self.decide("B", "flag", "Check B")
        self.decide("A", "flag", "Check A")
        self.assertEqual(self.review.issues, {"A": "Check A", "B": "Check B"})

    def test_magnitude_check_uses_other_readings_and_needs_three_peers(self):
        rows = [dict(candidate_id=i, h1_m=val) for i, val in enumerate([-100, 100, 110, 5])]
        self.assertEqual(outliers(rows, "h1_m"), {3: 100})
        self.assertFalse(outliers(rows[1:], "h1_m"))
        rows[-1]["h1_m"] = -100
        self.assertFalse(outliers(rows, "h1_m"))

    def test_box_validation(self):
        original = {"pier3": [50, 100, 150, 315]}
        validate_edits(original, {"pier3": [49, 90, 152, 300]}, (4965, 3511))
        for coords in [[100, 30, 99, 34], [-1, 20, 30, 40], [5, 6, 8000, 200]]:
            with self.assertRaises(ValueError):
                validate_edits(original, {"pier3": coords}, (4965, 3511))

    def test_no_candidates_never_releases_a_report(self):
        self.review.candidates.clear()
        self.assertTrue(self.review.blocker("B"))
        self.assertTrue(self.review.blocker("D"))


if __name__ == "__main__":
    unittest.main()
