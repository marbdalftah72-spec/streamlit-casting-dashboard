"""Casting Defect Dashboard — original application code by Ammar.

Built using Streamlit (Apache-2.0, https://github.com/streamlit/streamlit).
No upstream Streamlit code is copied in this project; see NOTICE.txt.
"""
from .core import (Prediction, best_threshold_by_f1, calibration_bins,
                   classify, confusion_matrix, filter_records, group_summary,
                   metrics, summarize, threshold_sweep)
from .data import generate_sample, load_predictions, predictions_to_csv
from .report import render_report

__all__ = [
    "Prediction", "best_threshold_by_f1", "calibration_bins", "classify",
    "confusion_matrix", "filter_records", "generate_sample", "group_summary",
    "load_predictions", "metrics", "predictions_to_csv", "render_report",
    "summarize", "threshold_sweep",
]
__version__ = "1.0.0"
