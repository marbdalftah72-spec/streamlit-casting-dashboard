"""Example 3 — analyse your own predictions CSV and write a report.

Uses the small hand-written file examples/sample_small.csv (12 parts,
including 2 not yet inspected, i.e. blank true_label). Swap in your own
file with the same columns; invalid rows are rejected with line numbers.

Run from the repository root:
    python3 examples/03_your_own_csv.py
    python3 examples/03_your_own_csv.py path/to/your.csv 0.35
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from casting_dashboard import load_predictions, metrics, render_report  # noqa: E402


def main() -> None:
    here = Path(__file__).resolve().parent
    csv_path = sys.argv[1] if len(sys.argv) > 1 else str(here / "sample_small.csv")
    threshold = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5

    records = load_predictions(csv_path)
    m = metrics(records, threshold)
    print(f"{csv_path}: {m['n']} parts ({m['n_labelled']} labelled), "
          f"threshold {threshold:.2f}")
    print(f"Accuracy {m['accuracy']:.1%} | Precision {m['precision']:.1%} | "
          f"Recall {m['recall']:.1%} | F1 {m['f1']:.3f}")
    flagged = sorted((r for r in records
                      if r.defect_probability >= threshold),
                     key=lambda r: -r.defect_probability)
    print("Flagged for re-inspection/scrap, highest probability first:")
    for r in flagged:
        print(f"  {r.part_id}  p={r.defect_probability:.2f}  "
              f"{r.machine}/{r.shift}  {r.defect_type or '-'}")

    out = here / "sample_report.md"
    out.write_text(render_report(records, threshold, f"CSV file {csv_path}"),
                   encoding="utf-8")
    print(f"\nMarkdown report written to {out}")


if __name__ == "__main__":
    main()
