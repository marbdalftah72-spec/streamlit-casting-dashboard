"""Unit tests for the analytics core. Run: python3 -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from casting_dashboard.core import (Prediction, best_threshold_by_f1,
                                    calibration_bins, classify,
                                    confusion_matrix, filter_records,
                                    group_summary, metrics, threshold_sweep)


def rec(pid, prob, label, machine="M1", shift="morning"):
    return Prediction(pid, "2026-12-01T08:00:00", machine, shift, prob, label)


# Hand-checkable fixture at threshold 0.5: TP=2, FP=1, TN=2, FN=1
FIXTURE = [
    rec("P1", 0.9, 1), rec("P2", 0.8, 1), rec("P3", 0.7, 0),
    rec("P4", 0.2, 0), rec("P5", 0.1, 0), rec("P6", 0.3, 1),
]


class TestValidation(unittest.TestCase):
    def test_probability_out_of_range(self):
        with self.assertRaises(ValueError):
            rec("X", 1.5, 1)

    def test_bad_label(self):
        with self.assertRaises(ValueError):
            rec("X", 0.5, 2)

    def test_empty_part_id(self):
        with self.assertRaises(ValueError):
            rec("  ", 0.5, 1)

    def test_classify_boundary_and_threshold_validation(self):
        self.assertEqual(classify(0.5, 0.5), 1)   # >= threshold flags
        self.assertEqual(classify(0.49, 0.5), 0)
        with self.assertRaises(ValueError):
            classify(0.5, 1.0)


class TestMetrics(unittest.TestCase):
    def test_confusion_matrix(self):
        self.assertEqual(confusion_matrix(FIXTURE),
                         {"tp": 2, "fp": 1, "tn": 2, "fn": 1})

    def test_metric_values(self):
        m = metrics(FIXTURE)
        self.assertAlmostEqual(m["accuracy"], 4 / 6)
        self.assertAlmostEqual(m["precision"], 2 / 3)
        self.assertAlmostEqual(m["recall"], 2 / 3)
        self.assertAlmostEqual(m["specificity"], 2 / 3)
        self.assertAlmostEqual(m["f1"], 2 / 3)
        self.assertAlmostEqual(m["defect_prevalence"], 0.5)
        self.assertEqual(m["n_labelled"], 6)

    def test_unlabelled_excluded_from_label_metrics(self):
        rows = FIXTURE + [rec("P7", 0.95, None)]
        m = metrics(rows)
        self.assertEqual((m["n"], m["n_labelled"]), (7, 6))
        self.assertAlmostEqual(m["accuracy"], 4 / 6)

    def test_empty_and_degenerate_inputs_do_not_crash(self):
        m = metrics([])
        self.assertEqual(m["accuracy"], 0.0)
        m = metrics([rec("A", 0.1, 0)])           # no positives at all
        self.assertEqual((m["precision"], m["recall"], m["f1"]), (0.0, 0.0, 0.0))
        self.assertEqual(m["specificity"], 1.0)


class TestSweepCalibrationGroups(unittest.TestCase):
    def test_sweep_shape_and_recall_monotonic(self):
        rows = threshold_sweep(FIXTURE)
        self.assertEqual(len(rows), 19)
        recalls = [r["recall"] for r in rows]
        self.assertEqual(recalls, sorted(recalls, reverse=True))

    def test_best_threshold_is_a_sweep_row(self):
        best = best_threshold_by_f1(FIXTURE)
        self.assertIn(best["threshold"],
                      [r["threshold"] for r in threshold_sweep(FIXTURE)])
        self.assertGreaterEqual(best["f1"], metrics(FIXTURE)["f1"] - 1e-9)

    def test_calibration_bins_cover_labelled_rows(self):
        bins = calibration_bins(FIXTURE, n_bins=10)
        self.assertEqual(len(bins), 10)
        self.assertEqual(sum(b["count"] for b in bins), 6)
        top = bins[9]                              # 0.9 probability, defective
        self.assertEqual((top["count"], top["observed_rate"]), (1, 1.0))
        with self.assertRaises(ValueError):
            calibration_bins(FIXTURE, n_bins=0)

    def test_group_summary_and_filter(self):
        rows = FIXTURE + [rec("P7", 0.9, 1, machine="M2", shift="night")]
        by_machine = {r["group"]: r for r in group_summary(rows, "machine")}
        self.assertEqual(by_machine["M2"]["defect_rate"], 1.0)
        self.assertEqual(by_machine["M1"]["n"], 6)
        with self.assertRaises(ValueError):
            group_summary(rows, "operator")
        only_m2 = filter_records(rows, machines=["M2"])
        self.assertEqual([r.part_id for r in only_m2], ["P7"])
        high = filter_records(rows, min_probability=0.8)
        self.assertEqual({r.part_id for r in high}, {"P1", "P2", "P7"})


if __name__ == "__main__":
    unittest.main()
