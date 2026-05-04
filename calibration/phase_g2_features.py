"""
Phase G2 — Feature Post-Processing

Loads the G2 runner output, computes derived features, verifies null rates,
saves phase_g_trades.parquet and feature_null_report.json.

Derived features:
  E_margin        = (E_at_entry - 1.2) / E_at_entry
  sell_ratio      = lambda_sell_at_entry / lambda_total_at_entry
  e_peak_ratio    = E_at_entry / e_peak_since_tevent_at_entry

Raw G2 features (already in runner output):
  T_event_t_sec, burst_age_sec, e_peak_since_tevent_at_entry, burst_count

Usage:
    python calibration/phase_g2_features.py
"""
import json
import math
import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
G2_DIR = ROOT / "results" / "phase_g" / "features"
OUT_DIR = ROOT / "results" / "phase_g" / "features"

REQUIRED_NEW_COLS = [
    "T_event_t_sec",
    "burst_age_sec",
    "e_peak_since_tevent_at_entry",
    "burst_count",
]

DERIVED_COLS = ["E_margin", "sell_ratio", "e_peak_ratio"]

ALL_NEW_COLS = REQUIRED_NEW_COLS + DERIVED_COLS

EXIT2_THRESHOLD = 1.2
NAN_RATE_LIMIT = 0.05  # 5% max NaN rate


def main():
    trades_path = G2_DIR / "backtest_val_trades.json"
    print(f"Loading {trades_path}...")
    with open(trades_path) as f:
        raw = json.load(f)
    trades = [r for r in raw if r.get("status") == "trade"]
    print(f"  {len(trades):,} trades")

    df = pd.DataFrame(trades)

    # Verify raw G2 columns exist
    missing = [c for c in REQUIRED_NEW_COLS if c not in df.columns]
    if missing:
        raise RuntimeError(
            f"ESCALATE: Missing G2 columns from runner output: {missing}. "
            "G2 runner changes may not have been applied or run did not complete."
        )

    # ── Compute derived features ─────────────────────────────────────────

    # E_margin = (E_at_entry - 1.2) / E_at_entry
    df["E_margin"] = (df["E_at_entry"] - EXIT2_THRESHOLD) / df["E_at_entry"].replace(0, np.nan)

    # sell_ratio = lambda_sell_at_entry / lambda_total_at_entry
    lam_total = df["lambda_total_at_entry"].replace(0, np.nan)
    df["sell_ratio"] = df["lambda_sell_at_entry"] / lam_total

    # e_peak_ratio = E_at_entry / e_peak_since_tevent_at_entry
    e_peak = df["e_peak_since_tevent_at_entry"].replace(0, np.nan)
    df["e_peak_ratio"] = df["E_at_entry"] / e_peak

    # ── Null rate verification ──────────────────────────────────────────

    print("\nNull rate report:")
    null_report = {}
    escalate = False
    for col in ALL_NEW_COLS:
        if col not in df.columns:
            null_report[col] = {"null_count": None, "null_rate": None, "note": "MISSING"}
            escalate = True
            continue
        n_null = int(df[col].isna().sum())
        rate = n_null / len(df)
        status = "OK" if rate <= NAN_RATE_LIMIT else "FAIL"
        null_report[col] = {
            "null_count": n_null,
            "null_rate": round(rate, 6),
            "status": status,
        }
        print(f"  {col}: {n_null} nulls ({rate*100:.2f}%) — {status}")
        if rate > NAN_RATE_LIMIT:
            escalate = True

    # ── E_peak_since_tevent monotonicity check ──
    # e_peak_since_tevent_at_entry should always be >= E_at_entry (it's a running max)
    bad_peak = (df["e_peak_since_tevent_at_entry"].notna() &
                (df["e_peak_since_tevent_at_entry"] < df["E_at_entry"] - 1e-6))
    n_bad = int(bad_peak.sum())
    if n_bad > 0:
        print(f"\n  WARNING: {n_bad} trades where e_peak < E_at_entry (should be 0)")
    null_report["e_peak_monotonicity_violations"] = n_bad

    # ── burst_age_sec negative check ──
    n_neg_age = int((df["burst_age_sec"].notna() & (df["burst_age_sec"] < 0)).sum())
    null_report["burst_age_sec_negative_count"] = n_neg_age
    if n_neg_age > 0:
        print(f"\n  ESCALATE: {n_neg_age} trades with negative burst_age_sec — data ordering issue")
        escalate = True

    # ── E_peak constant check ──
    # If e_peak_since_tevent always equals E_at_entry, the peak tracker isn't persisting
    peak_eq_entry = (
        df["e_peak_since_tevent_at_entry"].notna() &
        (abs(df["e_peak_since_tevent_at_entry"] - df["E_at_entry"]) < 1e-6)
    ).mean()
    null_report["e_peak_equals_entry_rate"] = round(float(peak_eq_entry), 4)
    if peak_eq_entry > 0.99:
        print(f"\n  ESCALATE: e_peak_since_tevent = E_at_entry in {peak_eq_entry*100:.1f}% of trades. "
              "Peak tracker is not persisting across ticks.")
        escalate = True

    # Save null report
    report_path = OUT_DIR / "feature_null_report.json"
    with open(report_path, "w") as f:
        json.dump(null_report, f, indent=2)
    print(f"\nSaved null report: {report_path}")

    if escalate:
        raise RuntimeError("ESCALATION required — see null report above.")

    # ── Save parquet ────────────────────────────────────────────────────
    out_path = OUT_DIR / "phase_g_trades.parquet"
    df.to_parquet(str(out_path), index=False)
    print(f"Saved parquet: {out_path} ({out_path.stat().st_size // 1024} KB, {len(df):,} rows)")

    # Print summary stats on new features
    print("\nNew feature summary:")
    for col in ALL_NEW_COLS:
        if col in df.columns and df[col].notna().any():
            vals = df[col].dropna()
            print(f"  {col}: min={vals.min():.4f}, median={vals.median():.4f}, "
                  f"max={vals.max():.4f}, std={vals.std():.4f}")


if __name__ == "__main__":
    main()
