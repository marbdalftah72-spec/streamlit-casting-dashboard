"""Streamlit web UI for the Casting Defect Dashboard.

Original application code by Ammar, built using Streamlit (Apache-2.0,
https://github.com/streamlit/streamlit). No upstream code is copied here.

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""
from __future__ import annotations

import io

from casting_dashboard import (calibration_bins, filter_records,
                               generate_sample, group_summary,
                               load_predictions, metrics, predictions_to_csv,
                               render_report, threshold_sweep)

try:
    import streamlit as st
except ModuleNotFoundError:  # friendly message when run as plain python
    raise SystemExit(
        "Streamlit is not installed. Run:\n"
        "  pip install -r requirements.txt\n"
        "  streamlit run app.py\n"
        "Or use the dependency-free CLI:  python3 main.py")


def main() -> None:
    st.set_page_config(page_title="Casting Defect Dashboard",
                       page_icon="🏭", layout="wide")
    st.title("🏭 Casting Defect Dashboard")
    st.caption(
        "Explore casting-defect predictions: choose a flagging threshold, "
        "compare machines and shifts, and check whether the model's "
        "probabilities are calibrated. Original code by Ammar, built with "
        "Streamlit (Apache-2.0).")

    with st.sidebar:
        st.header("Data")
        uploaded = st.file_uploader(
            "Upload predictions CSV", type="csv",
            help="Columns: part_id, timestamp, machine, shift, "
                 "defect_probability, optional true_label / defect_type.")
        if uploaded is not None:
            try:
                records = load_predictions(
                    io.StringIO(uploaded.getvalue().decode("utf-8")))
                source = f"uploaded file {uploaded.name}"
            except (UnicodeDecodeError, ValueError) as exc:
                st.error(f"Could not read that CSV: {exc}")
                return
        else:
            records = generate_sample()
            source = "synthetic demo data"
            st.info("Showing synthetic demo data — not real production "
                    "measurements. Upload a CSV to analyse your own.")
        threshold = st.slider("Flag as defective at probability ≥",
                              0.05, 0.95, 0.50, 0.05)
        machines = st.multiselect(
            "Machines", sorted({r.machine for r in records}),
            default=sorted({r.machine for r in records}))
        shifts = st.multiselect(
            "Shifts", sorted({r.shift for r in records}),
            default=sorted({r.shift for r in records}))

    view = filter_records(records, machines=machines, shifts=shifts)
    if not view:
        st.warning("No records match the current filters.")
        return
    m = metrics(view, threshold)
    cm = m["confusion"]

    cols = st.columns(5)
    cols[0].metric("Parts", m["n"], f"{m['n_labelled']} labelled")
    cols[1].metric("Accuracy", f"{m['accuracy']:.1%}")
    cols[2].metric("Precision", f"{m['precision']:.1%}",
                   help="Flagged parts that are truly defective")
    cols[3].metric("Recall", f"{m['recall']:.1%}",
                   help="True defects that get flagged")
    cols[4].metric("F1", f"{m['f1']:.3f}")

    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix")
        st.table({
            "": ["Flagged", "Passed"],
            "Truly defective": [cm["tp"], cm["fn"]],
            "Truly sound": [cm["fp"], cm["tn"]],
        })
        st.subheader("Defect rate by machine")
        st.bar_chart({r["group"]: round(r["defect_rate"], 4)
                      for r in group_summary(view, "machine", threshold)})
        st.subheader("Defect rate by shift")
        st.bar_chart({r["group"]: round(r["defect_rate"], 4)
                      for r in group_summary(view, "shift", threshold)})
    with right:
        st.subheader("Threshold sweep")
        sweep = threshold_sweep(view)
        st.line_chart({
            "precision": [r["precision"] for r in sweep],
            "recall": [r["recall"] for r in sweep],
            "f1": [r["f1"] for r in sweep],
        })
        st.caption("x-axis: threshold 0.05 → 0.95. Pick the operating point "
                   "from the cost of a missed defect vs scrapping a sound "
                   "part — not from F1 alone.")
        st.subheader("Calibration")
        st.table([{
            "bin": f"{b['bin_low']:.1f}–{b['bin_high']:.1f}",
            "parts": b["count"],
            "mean predicted": round(b["mean_probability"], 3),
            "observed defect rate": round(b["observed_rate"], 3),
        } for b in calibration_bins(view) if b["count"]])

    st.subheader("Flagged parts (highest probability first)")
    flagged = sorted((r for r in view
                      if r.defect_probability >= threshold),
                     key=lambda r: -r.defect_probability)
    st.dataframe([{
        "part_id": r.part_id, "timestamp": r.timestamp,
        "machine": r.machine, "shift": r.shift,
        "defect_probability": r.defect_probability,
        "true_label": r.true_label, "defect_type": r.defect_type,
    } for r in flagged[:200]], use_container_width=True)

    dl1, dl2 = st.columns(2)
    dl1.download_button("Download filtered CSV", predictions_to_csv(view),
                        "filtered_predictions.csv", "text/csv")
    dl2.download_button("Download Markdown report",
                        render_report(view, threshold, source),
                        "casting_report.md", "text/markdown")


if __name__ == "__main__":
    main()
