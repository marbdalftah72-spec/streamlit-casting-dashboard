"""CSV I/O and the deterministic synthetic demo dataset.

Original code by Ammar, standard library only.

The synthetic data is clearly-labelled demo data: it imitates the shape of
casting-inspection predictions (four machines, three shifts, a defect rate
that varies by machine) so the dashboard can be explored without any real
factory data. It must never be presented as measured production results.
"""
from __future__ import annotations

import csv
import io
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Sequence, Union

from .core import Prediction, validate_unique

FIELDS = ["part_id", "timestamp", "machine", "shift",
          "defect_probability", "true_label", "defect_type"]
REQUIRED = ["part_id", "timestamp", "machine", "shift", "defect_probability"]


def load_predictions(source: Union[str, Path, io.TextIOBase]) -> list[Prediction]:
    """Load predictions from a CSV path or text stream.

    true_label and defect_type are optional columns; a blank true_label
    means the part has not been inspected yet.
    """
    if isinstance(source, (str, Path)):
        handle = open(source, newline="", encoding="utf-8")
        close = True
    else:
        handle, close = source, False
    try:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("CSV is empty (no header row)")
        missing = [c for c in REQUIRED if c not in reader.fieldnames]
        if missing:
            raise ValueError(f"CSV is missing required column(s): {', '.join(missing)}")
        records = []
        for lineno, row in enumerate(reader, start=2):
            try:
                raw_label = (row.get("true_label") or "").strip()
                records.append(Prediction(
                    part_id=(row["part_id"] or "").strip(),
                    timestamp=(row["timestamp"] or "").strip(),
                    machine=(row["machine"] or "").strip(),
                    shift=(row["shift"] or "").strip(),
                    defect_probability=float(row["defect_probability"]),
                    true_label=int(raw_label) if raw_label else None,
                    defect_type=(row.get("defect_type") or "").strip(),
                ))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid CSV row {lineno}: {exc}") from exc
    finally:
        if close:
            handle.close()
    validate_unique(records)
    return records


def predictions_to_csv(records: Sequence[Prediction]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=FIELDS)
    writer.writeheader()
    for r in records:
        writer.writerow({
            "part_id": r.part_id, "timestamp": r.timestamp,
            "machine": r.machine, "shift": r.shift,
            "defect_probability": f"{r.defect_probability:.4f}",
            "true_label": "" if r.true_label is None else r.true_label,
            "defect_type": r.defect_type,
        })
    return buf.getvalue()


def write_predictions(records: Sequence[Prediction], path: Union[str, Path]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(predictions_to_csv(records), encoding="utf-8")
    return path


# --- Synthetic demo data -------------------------------------------------
# Each machine has a different latent defect propensity, so the dashboard's
# by-machine view shows a real (simulated) signal instead of flat noise.
_MACHINE_RISK = {"M1": 0.10, "M2": 0.16, "M3": 0.24, "M4": 0.13}
_SHIFTS = ["morning", "afternoon", "night"]
_DEFECT_TYPES = ["porosity", "crack", "shrinkage", "inclusion", "misrun"]


def generate_sample(n: int = 600, seed: int = 42) -> list[Prediction]:
    """Deterministic synthetic predictions (same seed -> same dataset).

    The model probability is drawn around the part's latent risk, so it is
    informative but imperfect -- exactly what threshold/calibration views
    need in order to be interesting.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    rng = random.Random(seed)
    start = datetime(2026, 12, 1, 6, 0, 0)
    records = []
    for i in range(n):
        machine = rng.choice(sorted(_MACHINE_RISK))
        shift = _SHIFTS[(i // 8) % len(_SHIFTS)]
        night_penalty = 0.04 if shift == "night" else 0.0
        latent = min(0.95, _MACHINE_RISK[machine] + night_penalty
                     + rng.gauss(0, 0.05))
        true_label = 1 if rng.random() < latent else 0
        # Model score: centred higher for truly defective parts, with noise.
        centre = 0.72 if true_label else 0.22
        prob = min(0.99, max(0.01, rng.gauss(centre, 0.18)))
        records.append(Prediction(
            part_id=f"CAST-{i + 1:04d}",
            timestamp=(start + timedelta(minutes=17 * i)).isoformat(),
            machine=machine, shift=shift,
            defect_probability=round(prob, 4),
            true_label=true_label,
            defect_type=rng.choice(_DEFECT_TYPES) if true_label else "",
        ))
    return records
