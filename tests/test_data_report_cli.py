"""Tests for CSV I/O, synthetic data, report rendering and the CLI."""
import io
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from casting_dashboard import (generate_sample, load_predictions,
                               predictions_to_csv, render_report, summarize)
import main as cli


class TestCsv(unittest.TestCase):
    def test_round_trip(self):
        records = generate_sample(25, seed=7)
        loaded = load_predictions(io.StringIO(predictions_to_csv(records)))
        self.assertEqual(len(loaded), 25)
        self.assertEqual(loaded[0].part_id, records[0].part_id)
        self.assertAlmostEqual(loaded[0].defect_probability,
                               records[0].defect_probability, places=4)

    def test_optional_columns_and_blank_label(self):
        csv_text = ("part_id,timestamp,machine,shift,defect_probability\n"
                    "A1,2026-12-01T08:00:00,M1,morning,0.42\n")
        (row,) = load_predictions(io.StringIO(csv_text))
        self.assertIsNone(row.true_label)

    def test_missing_column_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing required"):
            load_predictions(io.StringIO("part_id,machine\nA1,M1\n"))

    def test_bad_row_reports_line_number(self):
        csv_text = ("part_id,timestamp,machine,shift,defect_probability\n"
                    "A1,2026-12-01T08:00:00,M1,morning,not-a-number\n")
        with self.assertRaisesRegex(ValueError, "row 2"):
            load_predictions(io.StringIO(csv_text))

    def test_duplicate_part_id_rejected(self):
        csv_text = ("part_id,timestamp,machine,shift,defect_probability\n"
                    "A1,2026-12-01T08:00:00,M1,morning,0.1\n"
                    "A1,2026-12-01T09:00:00,M1,morning,0.2\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_predictions(io.StringIO(csv_text))


class TestSyntheticAndReport(unittest.TestCase):
    def test_deterministic_and_plausible(self):
        a, b = generate_sample(600, seed=42), generate_sample(600, seed=42)
        self.assertEqual(a, b)                     # same seed, same data
        m = summarize(a)["metrics"]
        self.assertTrue(0.05 < m["defect_prevalence"] < 0.40)
        self.assertGreater(m["accuracy"], 0.70)    # informative, not perfect
        self.assertLess(m["accuracy"], 0.99)
        machines = {r["group"] for r in summarize(a)["by_machine"]}
        self.assertEqual(machines, {"M1", "M2", "M3", "M4"})

    def test_report_contains_key_sections_and_caveats(self):
        report = render_report(generate_sample(120, seed=3))
        for needle in ("Headline metrics", "Confusion matrix", "By machine",
                       "Calibration", "synthetic demo data",
                       "Streamlit, Apache-2.0"):
            self.assertIn(needle, report)


class TestCli(unittest.TestCase):
    def test_cli_demo_and_report_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "report.md"
            self.assertEqual(cli.main(["--n", "60",
                                       "--report", str(report)]), 0)
            self.assertIn("Casting Defect Dashboard",
                          report.read_text(encoding="utf-8"))

    def test_cli_rejects_bad_threshold_and_missing_csv(self):
        self.assertEqual(cli.main(["--threshold", "1.5"]), 2)
        self.assertEqual(cli.main(["--csv", "/nonexistent/nope.csv"]), 1)

    def test_cli_write_sample_then_analyse_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "sample.csv"
            self.assertEqual(cli.main(["--n", "40",
                                       "--write-sample", str(sample)]), 0)
            self.assertEqual(cli.main(["--csv", str(sample)]), 0)


if __name__ == "__main__":
    unittest.main()
