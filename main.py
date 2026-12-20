"""Command-line entry point for the Casting Defect Dashboard.

Original code by Ammar, built using Streamlit (Apache-2.0) for the web UI
in app.py. This CLI needs only the Python standard library.

Examples:
    python3 main.py                      # analyse the synthetic demo data
    python3 main.py --threshold 0.35     # analyse at another threshold
    python3 main.py --csv data/sample_predictions.csv --report report.md
    python3 main.py --write-sample data/sample_predictions.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from casting_dashboard import (generate_sample, load_predictions,
                               render_report, summarize)
from casting_dashboard.data import write_predictions


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--csv", help="predictions CSV to analyse "
                                  "(default: synthetic demo data)")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="defect-flagging threshold in (0, 1), default 0.5")
    p.add_argument("--n", type=int, default=600,
                   help="synthetic demo rows to generate, default 600")
    p.add_argument("--seed", type=int, default=42, help="synthetic data seed")
    p.add_argument("--report", help="also write a Markdown report to this path")
    p.add_argument("--write-sample", metavar="PATH",
                   help="write the synthetic demo CSV to PATH and exit")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if not 0.0 < args.threshold < 1.0:
        print("error: --threshold must be strictly between 0 and 1",
              file=sys.stderr)
        return 2
    try:
        if args.write_sample:
            path = write_predictions(generate_sample(args.n, args.seed),
                                     args.write_sample)
            print(f"Wrote {args.n} synthetic demo rows to {path}")
            return 0
        if args.csv:
            records = load_predictions(args.csv)
            source = f"CSV file {args.csv}"
        else:
            records = generate_sample(args.n, args.seed)
            source = "synthetic demo data (not real production measurements)"
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    s = summarize(records, args.threshold)
    m, cm = s["metrics"], s["metrics"]["confusion"]
    print(f"Casting Defect Dashboard — {source}")
    print(f"Records: {m['n']} ({m['n_labelled']} labelled)  "
          f"threshold: {args.threshold:.2f}")
    print(f"Accuracy {m['accuracy']:.1%} | Precision {m['precision']:.1%} | "
          f"Recall {m['recall']:.1%} | F1 {m['f1']:.3f}")
    print(f"Confusion: TP={cm['tp']} FP={cm['fp']} TN={cm['tn']} FN={cm['fn']}")
    if s["best_threshold"]:
        b = s["best_threshold"]
        print(f"Best F1 {b['f1']:.3f} at threshold {b['threshold']:.2f} "
              f"(precision {b['precision']:.1%}, recall {b['recall']:.1%}) — "
              "choose the operating point by defect/scrap costs, not F1 alone.")
    print("By machine (defect rate): " + ", ".join(
        f"{r['group']} {r['defect_rate']:.1%} (n={r['n']})"
        for r in s["by_machine"]))
    if args.report:
        Path(args.report).write_text(
            render_report(records, args.threshold, source), encoding="utf-8")
        print(f"Report written to {args.report}")
    print("Web UI: streamlit run app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
