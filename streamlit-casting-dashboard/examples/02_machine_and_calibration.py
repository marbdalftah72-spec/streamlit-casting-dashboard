"""Example 2 — where are the defects, and can you trust the probabilities?

Two questions a single accuracy number cannot answer:
1. Is one machine (or shift) producing most of the defects?
2. When the model says "0.8", is the part defective ~80% of the time
   (calibration), or only half the time?

Run from the repository root:
    python3 examples/02_machine_and_calibration.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from casting_dashboard import (calibration_bins, generate_sample,  # noqa: E402
                               group_summary)


def main() -> None:
    records = generate_sample()
    print("Defect rate by machine (synthetic demo data):")
    for row in group_summary(records, "machine", threshold=0.5):
        bar = "#" * round(row["defect_rate"] * 50)
        print(f"  {row['group']}  n={row['n']:3d}  "
              f"defect rate {row['defect_rate']:5.1%}  {bar}")
    print("\nDefect rate by shift:")
    for row in group_summary(records, "shift", threshold=0.5):
        print(f"  {row['group']:<10} n={row['n']:3d}  "
              f"defect rate {row['defect_rate']:5.1%}")

    print("\nCalibration (mean predicted vs observed defect rate):")
    for b in calibration_bins(records):
        if b["count"]:
            print(f"  bin {b['bin_low']:.1f}-{b['bin_high']:.1f}  "
                  f"parts={b['count']:3d}  predicted {b['mean_probability']:.3f}"
                  f"  observed {b['observed_rate']:.3f}")


if __name__ == "__main__":
    main()
