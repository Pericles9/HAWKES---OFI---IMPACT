#!/usr/bin/env python3
"""
Phase F — MFE/MAE Excursion Analysis
=====================================
Loads trade records from the Phase F instrumented backtest run,
computes excursion metrics (Steps 3A-3E), and writes results.

Reads: results/phase_f/backtest_val_trades.json
Writes: results/phase_f/phase_f_trades.parquet
        results/phase_f/phase_f_scatter_sample.parquet
        results/phase_f/phase_f_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results" / "phase_f"
BASELINE_SUMMARY = PROJECT_ROOT / "results" / "phase_e_ofi_gate" / "backtest_val_summary.json"


def _pctiles(arr, keys=None):
    """Return percentile dict for an array."""
    if keys is None:
        keys = [10, 25, 50, 75, 90, 95]
    return {f"p{k}": round(float(np.percentile(arr, k)), 4) for k in keys}


def main():
    # ── Load trades ──
    trades_path = RESULTS_DIR / "backtest_val_trades.json"
    if not trades_path.exists():
        print(f"ERROR: {trades_path} not found. Run the backtest first.")
        sys.exit(1)

    with open(trades_path) as f:
        trades = json.load(f)

    print(f"Loaded {len(trades)} trades")

    # ── Reproducibility check ──
    with open(BASELINE_SUMMARY) as f:
        baseline = json.load(f)

    baseline_n = baseline["metrics"]["n_trades"]
    baseline_pf = baseline["metrics"]["profit_factor"]
    baseline_exit1 = baseline["metrics"]["exit_type_breakdown"].get("EXIT_1", 0)

    n_trades = len(trades)
    pnl_arr = np.array([t["pnl_pct"] for t in trades])
    wins = pnl_arr[pnl_arr > 0]
    losses = pnl_arr[pnl_arr < 0]
    pf = float(np.sum(wins)) / max(float(np.abs(np.sum(losses))), 1e-10)
    exit1_count = sum(1 for t in trades if t["exit_type"] == "EXIT_1")

    print(f"\n=== Reproducibility Check ===")
    print(f"  Trade count: {n_trades} (baseline {baseline_n}, "
          f"diff {abs(n_trades-baseline_n)/baseline_n*100:.1f}%)")
    print(f"  PF: {pf:.4f} (baseline {baseline_pf:.4f}, "
          f"diff {abs(pf-baseline_pf):.4f})")
    print(f"  EXIT_1: {exit1_count} (baseline {baseline_exit1}, "
          f"diff {abs(exit1_count-baseline_exit1)/baseline_exit1*100:.1f}%)")

    fail = False
    if abs(n_trades - baseline_n) / baseline_n > 0.01:
        print("  FAIL: Trade count outside +/-1%")
        fail = True
    if abs(pf - baseline_pf) > 0.02:
        print("  FAIL: PF outside +/-0.02")
        fail = True
    if abs(exit1_count - baseline_exit1) / baseline_exit1 > 0.01:
        print("  FAIL: EXIT_1 count outside +/-1%")
        fail = True

    if fail:
        print("\nESCALATION: Reproducibility check failed. Stopping.")
        sys.exit(1)
    print("  PASS: All checks within tolerance")

    # ── NaN check ──
    mfe_arr = np.array([t["mfe_pct"] for t in trades])
    mae_arr = np.array([t["mae_pct"] for t in trades])
    nan_mfe = int(np.sum(np.isnan(mfe_arr)))
    nan_mae = int(np.sum(np.isnan(mae_arr)))
    nan_pct = (nan_mfe + nan_mae) / (2 * n_trades) * 100
    print(f"\n  NaN check: MFE={nan_mfe}, MAE={nan_mae} ({nan_pct:.2f}%)")
    if nan_pct > 0.1:
        print("  ESCALATION: NaN rate > 0.1%. Stopping.")
        sys.exit(1)

    # ── Logical check: MFE >= MAE for long ──
    violations = int(np.sum(mfe_arr < mae_arr))
    if violations > 0:
        print(f"  ESCALATION: {violations} trades have mfe_pct < mae_pct. Stopping.")
        sys.exit(1)
    print(f"  Logical check: all MFE >= MAE (PASS)")

    # ── Save trades as parquet ──
    trade_table = pa.table({
        "ticker": [t["ticker"] for t in trades],
        "date": [t["date"] for t in trades],
        "event_idx": [t["event_idx"] for t in trades],
        "trade_seq": [t["trade_seq"] for t in trades],
        "exit_type": [t["exit_type"] for t in trades],
        "pnl_pct": [t["pnl_pct"] for t in trades],
        "hold_time_sec": [t["hold_time_sec"] for t in trades],
        "entry_mid": [t["entry_mid"] for t in trades],
        "exit_mid": [t["exit_mid"] for t in trades],
        "entry_spread": [t["entry_spread"] for t in trades],
        "exit_spread": [t["exit_spread"] for t in trades],
        "mfe_pct": [t["mfe_pct"] for t in trades],
        "mae_pct": [t["mae_pct"] for t in trades],
        "ofi_norm_at_entry": [t.get("ofi_norm_at_entry", 0.0) for t in trades],
        "E_at_entry": [t.get("E_at_entry", 0.0) for t in trades],
        "delta_mid_5s_entry": [t.get("delta_mid_5s_entry", 0.0) for t in trades],
    })
    pq.write_table(trade_table, RESULTS_DIR / "phase_f_trades.parquet")
    print(f"\nSaved: phase_f_trades.parquet ({n_trades} rows)")

    # ══════════════════════════════════════════════════════════════════
    #  Step 3A — MAE/MFE Distribution by Exit Type
    # ══════════════════════════════════════════════════════════════════
    print("\n=== Step 3A: MAE/MFE by Exit Type ===")
    exit_types = ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]
    step_3a = {}

    for et in exit_types:
        et_trades = [t for t in trades if t["exit_type"] == et]
        if not et_trades:
            step_3a[et] = {"count": 0}
            continue

        et_mae = np.array([t["mae_pct"] for t in et_trades])
        et_mfe = np.array([t["mfe_pct"] for t in et_trades])
        n = len(et_trades)

        result = {
            "count": n,
            "mae_percentiles": _pctiles(et_mae),
            "mfe_percentiles": _pctiles(et_mfe),
            "frac_mae_gt_neg010": round(float(np.mean(et_mae > -0.10)), 4),
            "frac_mae_lt_neg050": round(float(np.mean(et_mae < -0.50)), 4),
            "frac_mae_lt_neg075": round(float(np.mean(et_mae < -0.75)), 4),
        }
        step_3a[et] = result

        print(f"\n  {et} (n={n}):")
        print(f"    MAE pctiles: {result['mae_percentiles']}")
        print(f"    MFE pctiles: {result['mfe_percentiles']}")
        print(f"    Never >10bps adverse: {result['frac_mae_gt_neg010']*100:.1f}%")
        print(f"    Went >50bps adverse:  {result['frac_mae_lt_neg050']*100:.1f}%")
        print(f"    Hit full 75bps stop:  {result['frac_mae_lt_neg075']*100:.1f}%")

    # ══════════════════════════════════════════════════════════════════
    #  Step 3B — MFE/MAE Scatter Sample
    # ══════════════════════════════════════════════════════════════════
    print("\n=== Step 3B: Scatter Sample ===")
    rng = np.random.default_rng(42)
    scatter_trades = []
    target_n = 5000

    for et in exit_types:
        et_trades = [t for t in trades if t["exit_type"] == et]
        et_frac = len(et_trades) / n_trades
        et_sample_n = max(1, int(round(target_n * et_frac)))
        et_sample_n = min(et_sample_n, len(et_trades))
        indices = rng.choice(len(et_trades), size=et_sample_n, replace=False)
        for idx in indices:
            t = et_trades[idx]
            scatter_trades.append({
                "mae_pct": t["mae_pct"],
                "mfe_pct": t["mfe_pct"],
                "pnl_pct": t["pnl_pct"],
                "exit_type": t["exit_type"],
                "outcome": "win" if t["pnl_pct"] > 0 else "loss",
            })

    scatter_table = pa.table({
        "mae_pct": [t["mae_pct"] for t in scatter_trades],
        "mfe_pct": [t["mfe_pct"] for t in scatter_trades],
        "pnl_pct": [t["pnl_pct"] for t in scatter_trades],
        "exit_type": [t["exit_type"] for t in scatter_trades],
        "outcome": [t["outcome"] for t in scatter_trades],
    })
    pq.write_table(scatter_table, RESULTS_DIR / "phase_f_scatter_sample.parquet")
    print(f"  Saved scatter sample: {len(scatter_trades)} rows")

    # ══════════════════════════════════════════════════════════════════
    #  Step 3C — EXIT_1 Loss Deep Dive
    # ══════════════════════════════════════════════════════════════════
    print("\n=== Step 3C: EXIT_1 Loss Deep Dive ===")
    e1_losses = [t for t in trades if t["exit_type"] == "EXIT_1" and t["pnl_pct"] < 0]
    n_e1l = len(e1_losses)

    e1l_pnl = np.array([t["pnl_pct"] for t in e1_losses])
    e1l_mae = np.array([t["mae_pct"] for t in e1_losses])
    e1l_mfe = np.array([t["mfe_pct"] for t in e1_losses])

    step_3c = {
        "count": n_e1l,
        "pnl_percentiles": _pctiles(e1l_pnl),
        "mae_percentiles": _pctiles(e1l_mae),
        "mfe_percentiles": _pctiles(e1l_mfe),
        "frac_mfe_lt_005": round(float(np.mean(e1l_mfe < 0.05)), 4),
        "frac_mfe_gt_020": round(float(np.mean(e1l_mfe > 0.20)), 4),
        "frac_exit_near_worst": round(float(np.mean(
            np.abs(e1l_pnl - e1l_mae) < 0.05)), 4),
    }

    print(f"  EXIT_1 losses: {n_e1l}")
    print(f"  PnL pctiles:  {step_3c['pnl_percentiles']}")
    print(f"  MAE pctiles:  {step_3c['mae_percentiles']}")
    print(f"  MFE pctiles:  {step_3c['mfe_percentiles']}")
    print(f"  Never favorable (MFE<0.05%): {step_3c['frac_mfe_lt_005']*100:.1f}%")
    print(f"  Saw 20+bps green (MFE>0.20%): {step_3c['frac_mfe_gt_020']*100:.1f}%")
    print(f"  Exited near worst (|pnl-mae|<0.05): {step_3c['frac_exit_near_worst']*100:.1f}%")

    # ══════════════════════════════════════════════════════════════════
    #  Step 3D — Conditional Stop by OFI Quartile
    # ══════════════════════════════════════════════════════════════════
    print("\n=== Step 3D: EXIT_1 Loss by OFI Quartile ===")
    step_3d = {}
    has_ofi = all("ofi_norm_at_entry" in t for t in e1_losses)

    if has_ofi and n_e1l > 20:
        ofi_vals = np.array([t["ofi_norm_at_entry"] for t in e1_losses])
        quartiles = np.percentile(ofi_vals, [25, 50, 75])
        q_labels = ["Q1", "Q2", "Q3", "Q4"]
        q_bounds = [(-np.inf, quartiles[0]),
                    (quartiles[0], quartiles[1]),
                    (quartiles[1], quartiles[2]),
                    (quartiles[2], np.inf)]

        max_mae_range = 0.0
        all_medians = []

        for ql, (lo, hi) in zip(q_labels, q_bounds):
            q_trades = [t for t, o in zip(e1_losses, ofi_vals)
                        if lo <= o < hi or (ql == "Q4" and o >= lo)]
            if not q_trades:
                step_3d[ql] = {"count": 0}
                continue

            q_mae = np.array([t["mae_pct"] for t in q_trades])
            q_pnl = np.array([t["pnl_pct"] for t in q_trades])
            med_mae = float(np.median(q_mae))
            med_pnl = float(np.median(q_pnl))
            all_medians.append(med_mae)

            step_3d[ql] = {
                "count": len(q_trades),
                "ofi_range": f"[{lo:.1f}, {hi:.1f})",
                "median_mae_pct": round(med_mae, 4),
                "median_pnl_pct": round(med_pnl, 4),
                "median_mfe_pct": round(float(np.median(
                    [t["mfe_pct"] for t in q_trades])), 4),
            }
            print(f"  {ql}: n={len(q_trades)}, "
                  f"median MAE={med_mae:.4f}%, median PnL={med_pnl:.4f}%")

        if len(all_medians) >= 2:
            mae_range = max(all_medians) - min(all_medians)
            step_3d["mae_range_across_quartiles_bps"] = round(mae_range * 100, 2)
            print(f"  MAE range across quartiles: {mae_range*100:.2f} bps")
            if mae_range > 0.30:
                print("  ESCALATION: MAE varies >30 bps across OFI quartiles")
    else:
        step_3d["note"] = "ofi_norm_at_entry not available or too few trades"
        print("  Skipped (insufficient data or missing field)")

    # ══════════════════════════════════════════════════════════════════
    #  Step 3E — Winner Drawdown
    # ══════════════════════════════════════════════════════════════════
    print("\n=== Step 3E: Winner Drawdown ===")
    winners = [t for t in trades if t["pnl_pct"] > 0]
    n_win = len(winners)
    win_mae = np.array([t["mae_pct"] for t in winners])

    step_3e = {
        "count": n_win,
        "mae_percentiles": _pctiles(win_mae),
        "frac_mae_lt_neg020": round(float(np.mean(win_mae < -0.20)), 4),
        "frac_mae_lt_neg040": round(float(np.mean(win_mae < -0.40)), 4),
    }

    print(f"  Winners: {n_win}")
    print(f"  MAE pctiles: {step_3e['mae_percentiles']}")
    print(f"  Dipped >20bps: {step_3e['frac_mae_lt_neg020']*100:.1f}%")
    print(f"  Dipped >40bps: {step_3e['frac_mae_lt_neg040']*100:.1f}%")

    # ══════════════════════════════════════════════════════════════════
    #  Save summary
    # ══════════════════════════════════════════════════════════════════
    summary = {
        "run_config": {
            "split": "val",
            "random_sample": 100,
            "seed": 42,
            "ofi_gate_threshold": 0.0,
        },
        "reproducibility": {
            "n_trades": n_trades,
            "baseline_n_trades": baseline_n,
            "pf": round(pf, 4),
            "baseline_pf": baseline_pf,
            "exit1_count": exit1_count,
            "baseline_exit1": baseline_exit1,
            "pass": True,
        },
        "step_3a_mae_mfe_by_exit": step_3a,
        "step_3c_exit1_loss_deep_dive": step_3c,
        "step_3d_exit1_by_ofi_quartile": step_3d,
        "step_3e_winner_drawdown": step_3e,
    }

    summary_path = RESULTS_DIR / "phase_f_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: None if isinstance(o, float) and np.isnan(o) else o)

    print(f"\nSaved: {summary_path}")
    print("Phase F excursion analysis complete.")


if __name__ == "__main__":
    main()
