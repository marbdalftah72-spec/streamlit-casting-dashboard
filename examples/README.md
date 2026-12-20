# Examples

All examples are standard-library only — no Streamlit needed. Run them
from the repository root:

```bash
python3 examples/01_threshold_tradeoff.py
python3 examples/02_machine_and_calibration.py
python3 examples/03_your_own_csv.py
python3 examples/03_your_own_csv.py path/to/your.csv 0.35
```

| File | What it shows |
|---|---|
| `01_threshold_tradeoff.py` | Precision / recall / F1 and FP/FN counts at thresholds 0.20–0.80 on the synthetic demo data — why the operating point is a cost decision |
| `02_machine_and_calibration.py` | Defect rate by machine and shift, plus calibration bins (mean predicted vs observed defect rate) |
| `03_your_own_csv.py` | Load a predictions CSV, print headline metrics, list flagged parts highest-probability-first, and write `examples/sample_report.md` |
| `sample_small.csv` | Hand-written 12-part sample (2 rows unlabelled = not yet inspected) used by example 3 |

The demo data is synthetic (see the main README) — the numbers illustrate
the workflow, they are not measurements of a real production line.
