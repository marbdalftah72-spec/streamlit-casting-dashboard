"""Core analytics for the Casting Defect Dashboard.

Original code by Ammar. Pure standard library: every function here is
testable without Streamlit, pandas, or a running server.

A record is one inspected casting part with a model-estimated probability
that the part is defective, plus (when inspection ground truth exists) the
true label: 1 = defective, 0 = sound.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence


@dataclass(frozen=True)
class Prediction:
    part_id: str
    timestamp: str          # ISO-8601 text, e.g. 2026-12-01T08:15:00
    machine: str
    shift: str
    defect_probability: float
    true_label: Optional[int] = None   # 1 defective, 0 sound, None unknown
    defect_type: str = ""              # e.g. porosity, crack, shrinkage

    def __post_init__(self) -> None:
        if not self.part_id.strip():
            raise ValueError("part_id must not be empty")
        if not self.machine.strip() or not self.shift.strip():
            raise ValueError("machine and shift must not be empty")
        if not 0.0 <= self.defect_probability <= 1.0:
            raise ValueError(
                f"defect_probability must be in [0, 1], got {self.defect_probability}")
        if self.true_label not in (0, 1, None):
            raise ValueError(f"true_label must be 0, 1 or None, got {self.true_label!r}")


def validate_unique(records: Sequence[Prediction]) -> None:
    seen: set[str] = set()
    for r in records:
        if r.part_id in seen:
            raise ValueError(f"duplicate part_id: {r.part_id}")
        seen.add(r.part_id)


def classify(probability: float, threshold: float = 0.5) -> int:
    """1 (flag as defective) when probability >= threshold, else 0."""
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be in [0, 1]")
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be strictly between 0 and 1")
    return 1 if probability >= threshold else 0


def _labelled(records: Iterable[Prediction]) -> list[Prediction]:
    return [r for r in records if r.true_label is not None]


def confusion_matrix(records: Sequence[Prediction], threshold: float = 0.5) -> dict:
    """TP/FP/TN/FN over labelled records only."""
    cm = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for r in _labelled(records):
        pred = classify(r.defect_probability, threshold)
        if pred == 1 and r.true_label == 1:
            cm["tp"] += 1
        elif pred == 1:
            cm["fp"] += 1
        elif r.true_label == 1:
            cm["fn"] += 1
        else:
            cm["tn"] += 1
    return cm


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def metrics(records: Sequence[Prediction], threshold: float = 0.5) -> dict:
    """Classification metrics at one threshold. Unlabelled rows are excluded
    from label-based metrics but counted in n / n_labelled."""
    cm = confusion_matrix(records, threshold)
    tp, fp, tn, fn = cm["tp"], cm["fp"], cm["tn"], cm["fn"]
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    labelled = tp + fp + tn + fn
    return {
        "threshold": threshold,
        "n": len(records),
        "n_labelled": labelled,
        "confusion": cm,
        "accuracy": _safe_div(tp + tn, labelled),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "balanced_accuracy": (recall + specificity) / 2,
        "defect_prevalence": _safe_div(tp + fn, labelled),
        "flagged_rate": _safe_div(tp + fp, labelled),
        "mean_probability": _safe_div(
            sum(r.defect_probability for r in records), len(records)),
    }


def threshold_sweep(records: Sequence[Prediction],
                    thresholds: Optional[Sequence[float]] = None) -> list[dict]:
    """Metrics at each threshold (default 0.05..0.95 step 0.05)."""
    if thresholds is None:
        thresholds = [round(0.05 * i, 2) for i in range(1, 20)]
    rows = []
    for t in thresholds:
        m = metrics(records, t)
        rows.append({k: m[k] for k in
                     ("threshold", "accuracy", "precision", "recall", "f1",
                      "flagged_rate")})
    return rows


def best_threshold_by_f1(records: Sequence[Prediction]) -> dict:
    """Sweep row with the highest F1 (lowest threshold wins ties).

    Caveat kept in the UI/report: F1-optimal is not automatically
    cost-optimal -- a missed defect and a scrapped sound part rarely
    cost the same.
    """
    rows = threshold_sweep(records)
    return max(rows, key=lambda r: (r["f1"], -r["threshold"]))


def calibration_bins(records: Sequence[Prediction], n_bins: int = 10) -> list[dict]:
    """Mean predicted probability vs observed defect rate per bin.

    A well-calibrated model has observed_rate close to mean_probability
    in every populated bin.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    bins = [{"bin_low": i / n_bins, "bin_high": (i + 1) / n_bins,
             "count": 0, "_prob": 0.0, "_pos": 0} for i in range(n_bins)]
    for r in _labelled(records):
        idx = min(int(r.defect_probability * n_bins), n_bins - 1)
        b = bins[idx]
        b["count"] += 1
        b["_prob"] += r.defect_probability
        b["_pos"] += int(r.true_label)
    out = []
    for b in bins:
        out.append({
            "bin_low": b["bin_low"], "bin_high": b["bin_high"],
            "count": b["count"],
            "mean_probability": _safe_div(b["_prob"], b["count"]),
            "observed_rate": _safe_div(b["_pos"], b["count"]),
        })
    return out


def group_summary(records: Sequence[Prediction], key: str,
                  threshold: float = 0.5) -> list[dict]:
    """Per-group (machine / shift / defect_type) volume and defect rates."""
    if key not in ("machine", "shift", "defect_type"):
        raise ValueError(f"unsupported group key: {key}")
    groups: dict[str, list[Prediction]] = {}
    for r in records:
        groups.setdefault(getattr(r, key) or "(none)", []).append(r)
    rows = []
    for name in sorted(groups):
        g = groups[name]
        labelled = _labelled(g)
        rows.append({
            "group": name,
            "n": len(g),
            "n_labelled": len(labelled),
            "defect_rate": _safe_div(sum(int(r.true_label) for r in labelled),
                                     len(labelled)),
            "mean_probability": _safe_div(
                sum(r.defect_probability for r in g), len(g)),
            "flagged_rate": _safe_div(
                sum(classify(r.defect_probability, threshold) for r in g), len(g)),
        })
    return rows


def filter_records(records: Sequence[Prediction],
                   machines: Optional[Iterable[str]] = None,
                   shifts: Optional[Iterable[str]] = None,
                   min_probability: float = 0.0,
                   max_probability: float = 1.0) -> list[Prediction]:
    m = set(machines) if machines is not None else None
    s = set(shifts) if shifts is not None else None
    return [r for r in records
            if (m is None or r.machine in m)
            and (s is None or r.shift in s)
            and min_probability <= r.defect_probability <= max_probability]


def summarize(records: Sequence[Prediction], threshold: float = 0.5) -> dict:
    """One-call summary used by the CLI, the dashboard and the report."""
    validate_unique(records)
    return {
        "metrics": metrics(records, threshold),
        "best_threshold": best_threshold_by_f1(records) if _labelled(records) else None,
        "by_machine": group_summary(records, "machine", threshold),
        "by_shift": group_summary(records, "shift", threshold),
        "calibration": calibration_bins(records),
    }
