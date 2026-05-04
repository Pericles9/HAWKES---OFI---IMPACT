"""
Phase 0.5 — Train/Validation/Test Split (BLOCKING)

Per spec:
  1. Sort the Phase 0 filtered event catalog chronologically by event date
  2. Split by event count: Train (60%), Validation (20%), Test (20%)
  3. Write holdout_boundary.json with the test split boundary date
  4. Confirm no calibration touches the test split

Usage:
    cd d:\\Mom_db\\hawkes-ofi-impact
    python -m calibration.phase_0_5_split
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.schemas.mom_db import CONFIG_DIR

# ── Logging ─────────────────────────────────────────────────────────────

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "phase_0_5.log", mode="w"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)


def main():
    log.info("=" * 70)
    log.info("Phase 0.5 — Train/Validation/Test Split")
    log.info("=" * 70)

    # Load Phase 0 results
    phase0_csv = Path(__file__).resolve().parent.parent / "results" / "phase_0" / "phase_0_events.csv"
    if not phase0_csv.exists():
        log.error(f"Phase 0 results not found at {phase0_csv}")
        log.error("Run Phase 0 first: python -m calibration.phase_0_gate_rates")
        sys.exit(1)

    import csv
    rows = []
    with open(phase0_csv, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["gate1"] = row["gate1"] == "True"
            row["triple_and"] = row["triple_and"] == "True"
            row["mom_pct"] = float(row["mom_pct"])
            rows.append(row)

    log.info(f"Loaded {len(rows)} events from Phase 0")

    # Filter to triple-AND passing events for the split
    # The spec says "Sort the Phase 0 filtered event catalog"
    # The filtered catalog = events passing the setup filter (Gate 1)
    # Triple-AND events are the full gate pass set
    # We split ALL Gate-1-passing events (the calibration universe)
    # because calibration phases need access to events beyond triple-AND
    gate1_events = [r for r in rows if r["gate1"]]
    log.info(f"Gate 1 passing events: {len(gate1_events)}")

    if len(gate1_events) < 10:
        log.error("Too few Gate 1 events for splitting. Aborting.")
        sys.exit(1)

    # Sort chronologically by event date
    gate1_events.sort(key=lambda r: r["date"])

    # Split boundaries: Train 60%, Validation 20%, Test 20%
    n = len(gate1_events)
    n_train = int(n * 0.60)
    n_val = int(n * 0.20)
    n_test = n - n_train - n_val

    train_events = gate1_events[:n_train]
    val_events = gate1_events[n_train:n_train + n_val]
    test_events = gate1_events[n_train + n_val:]

    # Boundary dates
    train_end_date = train_events[-1]["date"]
    val_end_date = val_events[-1]["date"]
    test_start_date = test_events[0]["date"]
    test_end_date = test_events[-1]["date"]

    # Triple-AND counts per split
    train_triple = sum(1 for r in train_events if r["triple_and"])
    val_triple = sum(1 for r in val_events if r["triple_and"])
    test_triple = sum(1 for r in test_events if r["triple_and"])

    log.info("")
    log.info("Split summary:")
    log.info(f"  Train:      {n_train} events ({n_train/n*100:.1f}%), "
             f"dates: {train_events[0]['date']} to {train_end_date}, "
             f"triple-AND: {train_triple}")
    log.info(f"  Validation: {n_val} events ({n_val/n*100:.1f}%), "
             f"dates: {val_events[0]['date']} to {val_end_date}, "
             f"triple-AND: {val_triple}")
    log.info(f"  Test:       {n_test} events ({n_test/n*100:.1f}%), "
             f"dates: {test_start_date} to {test_end_date}, "
             f"triple-AND: {test_triple}")

    # Write holdout boundary
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    holdout = {
        "created": datetime.now(timezone.utc).isoformat(),
        "description": "Test split boundary — LOCKED. Do not modify until Phase E.",
        "test_split_start_date": test_start_date,
        "val_split_start_date": val_events[0]["date"],
        "train_end_date": train_end_date,
        "splits": {
            "train": {"n_events": n_train, "n_triple_and": train_triple,
                      "start_date": train_events[0]["date"], "end_date": train_end_date},
            "validation": {"n_events": n_val, "n_triple_and": val_triple,
                           "start_date": val_events[0]["date"], "end_date": val_end_date},
            "test": {"n_events": n_test, "n_triple_and": test_triple,
                     "start_date": test_start_date, "end_date": test_end_date},
        },
    }

    holdout_path = CONFIG_DIR / "holdout_boundary.json"
    with open(holdout_path, "w") as f:
        json.dump(holdout, f, indent=2)
    log.info(f"Wrote holdout boundary to {holdout_path}")

    # Write per-split event lists for other calibration scripts
    splits = {
        "train": [{"ticker": r["ticker"], "date": r["date"], "mom_pct": r["mom_pct"]}
                  for r in train_events],
        "validation": [{"ticker": r["ticker"], "date": r["date"], "mom_pct": r["mom_pct"]}
                       for r in val_events],
        "test": [{"ticker": r["ticker"], "date": r["date"], "mom_pct": r["mom_pct"]}
                 for r in test_events],
    }

    splits_path = CONFIG_DIR / "splits.json"
    with open(splits_path, "w") as f:
        json.dump(splits, f, indent=2)
    log.info(f"Wrote split event lists to {splits_path}")

    log.info("")
    log.info("=" * 70)
    log.info("Phase 0.5 complete. Test split is LOCKED.")
    log.info("=" * 70)

    return holdout


if __name__ == "__main__":
    main()
