"""Example 1 — the threshold trade-off, in numbers.

A defect model outputs a probability; a human (or a policy) still has to
pick the threshold that flags a part. This script prints what each choice
costs on the bundled synthetic demo data: defects caught vs sound parts
wrongly flagged.

Run from the repository root:
    python3 examples/01_threshold_tradeoff.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from casting_dashboard import generate_sample, metrics  # noqa: E402


def main() -> None:
    records = generate_sample()  # 600 synthetic parts, seed 42
    print(f"{'thr':>5} {'prec':>7} {'recall':>7} {'F1':>6} "
          f"{'TP':>4} {'FP':>4} {'FN':>4}  reading")
    for thr in (0.20, 0.35, 0.50, 0.65, 0.80):
        m = metrics(records, thr)
        cm = m["confusion"]
        note = {0.35: "catches almost every defect, flags many sound parts",
                0.50: "best F1 on this demo data",
                0.80: "few false alarms, many defects slip through"}.get(thr, "")
        print(f"{thr:5.2f} {m['precision']:7.1%} {m['recall']:7.1%} "
              f"{m['f1']:6.3f} {cm['tp']:4d} {cm['fp']:4d} {cm['fn']:4d}  {note}")
    print("\nPick the operating point from the relative cost of a missed "
          "defect vs scrapping a sound part — not from F1 alone.")


if __name__ == "__main__":
    main()
