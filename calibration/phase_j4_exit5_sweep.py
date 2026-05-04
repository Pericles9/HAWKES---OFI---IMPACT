#!/usr/bin/env python3
"""
Phase J4 -- EXIT_5 Threshold Sweep (single-pass)
=================================================
Single pass over training split: compute post_entry_ofi_norm once per trade,
then evaluate all 7 thresholds simultaneously in post-processing.

For each trade the runner returns exit5_snapshots: [(ofi, next_price, hold_sec), ...]
covering every tick in [2s, 5s] where OFI was valid. For threshold T, EXIT_5 fires
on the first snapshot with ofi < -T.

Thresholds: [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
Fixed:       exit5_min_hold_sec=2.0, exit5_max_hold_sec=5.0

Selection: maximize PF subject to
  - EXIT_5% of total exits <= 20%
  - mean EXIT_5 PnL > mean EXIT_1 PnL
  - trade count within 5% of baseline (EXIT_5 disabled)

Output:
  results/phase_j/j4_exit5/exit5_sweep_results.json
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "phase_j" / "j4_exit5"
CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"

THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
EXIT5_MIN_HOLD = 2.0
EXIT5_MAX_HOLD = 5.0
MAX_WORKERS = 6

# Selection constraints
EXIT5_PCT_MAX = 20.0
TRADE_COUNT_TOLERANCE = 0.05  # within 5% of baseline


def write_json_atomic(data, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, suffix=".tmp", delete=False) as f:
        json.dump(data, f, indent=2, default=_json_default)
        tmp = Path(f.name)
    os.replace(str(tmp), str(path))
    print(f"Written: {path}")


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    raise TypeError(f"Not serializable: {type(obj)}")


def pf(pnl_arr):
    wins = pnl_arr[pnl_arr > 0]
    losses = pnl_arr[pnl_arr < 0]
    loss_sum = float(np.abs(np.sum(losses))) if len(losses) > 0 else 1e-10
    return float(np.sum(wins)) / loss_sum if len(wins) > 0 else 0.0


def apply_threshold(baseline_trades: list, threshold: float) -> list:
    """
    Retroactively label trades as EXIT_5 where the first snapshot with
    ofi < -threshold exists. Relabeled trades use the snapshot's next_price
    for pnl_pct; all other fields retain baseline values.

    Approximation: ignores cascading effect of early exits on subsequent entries.
    Bounded by EXIT_5% <= 20% selection constraint.
    """
    result = []
    for trade in baseline_trades:
        snapshots = trade.get("exit5_snapshots") or []
        relabeled = False
        for ofi, next_price, hold_sec in snapshots:
            if ofi < -threshold:
                entry_price = trade["entry_price"]
                new_pnl_pct = (next_price - entry_price) / entry_price * 100.0
                new_trade = dict(trade)
                new_trade["exit_type"] = "EXIT_5"
                new_trade["pnl_pct"] = round(new_pnl_pct, 2)
                new_trade["hold_time_sec"] = hold_sec
                new_trade["post_entry_ofi_norm"] = round(ofi, 6)
                # Remove snapshot data from output (not needed downstream)
                new_trade["exit5_snapshots"] = None
                result.append(new_trade)
                relabeled = True
                break
        if not relabeled:
            t = dict(trade)
            t["exit5_snapshots"] = None
            result.append(t)
    return result


def compute_metrics(trades: list, threshold) -> dict:
    if not trades:
        return {"threshold": threshold, "n_trades": 0}

    pnl_arr = np.array([t["pnl_pct"] for t in trades])
    exits = [t.get("exit_type") for t in trades]
    exit_counts = defaultdict(int)
    for e in exits:
        exit_counts[e] += 1

    n = len(trades)
    e5_trades = [t for t in trades if t.get("exit_type") == "EXIT_5"]
    e1_trades = [t for t in trades if t.get("exit_type") == "EXIT_1"]
    e5_pct = 100.0 * len(e5_trades) / n if n > 0 else 0.0
    mean_e5_pnl = float(np.mean([t["pnl_pct"] for t in e5_trades])) if e5_trades else float("nan")
    mean_e1_pnl = float(np.mean([t["pnl_pct"] for t in e1_trades])) if e1_trades else float("nan")

    return {
        "threshold": threshold,
        "n_trades": n,
        "profit_factor": round(pf(pnl_arr), 4),
        "win_rate": round(100.0 * float(np.mean(pnl_arr > 0)), 2),
        "exit_breakdown": dict(exit_counts),
        "exit5_count": len(e5_trades),
        "exit5_pct": round(e5_pct, 2),
        "exit1_count": len(e1_trades),
        "exit1_pct": round(100.0 * len(e1_trades) / n, 2) if n > 0 else 0.0,
        "mean_exit5_pnl": round(mean_e5_pnl, 4) if not math.isnan(mean_e5_pnl) else None,
        "mean_exit1_pnl": round(mean_e1_pnl, 4) if not math.isnan(mean_e1_pnl) else None,
        "mean_pnl": round(float(np.mean(pnl_arr)), 4),
        "total_pnl": round(float(np.sum(pnl_arr)), 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--max-events", type=int, default=None)
    args_cli = parser.parse_args()

    LOG_DIR.mkdir(exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(
        level=logging.WARNING,
        handlers=[
            logging.FileHandler(LOG_DIR / f"phase_j4_sweep_{ts}.log"),
        ],
    )

    print("Phase J4 -- EXIT_5 Threshold Sweep (single-pass)")
    print(f"Thresholds: {THRESHOLDS}")

    from data.loaders.trades import list_events
    from data.schemas.mom_db import CONFIG_DIR as CFG_DIR

    with open(CFG_DIR / "holdout_boundary.json") as f:
        boundary = json.load(f)
    train_end = boundary["val_split_start_date"]

    all_events = list_events(min_mom=50.0, require_date=True)
    train_events = [e for e in all_events if e["date"] < train_end]
    print(f"Training events: {len(train_events)}")

    if args_cli.max_events:
        train_events = train_events[:args_cli.max_events]
        print(f"Capped at {args_cli.max_events}")

    with open(CFG_DIR / "hawkes_params.json") as f:
        hp = json.load(f)
    with open(CFG_DIR / "q_bar_tiers.json") as f:
        qbar = json.load(f)

    phase_a_path = (
        Path(__file__).resolve().parent.parent
        / "results" / "phase_a" / "production_fit_results.json"
    )
    per_event_params = {}
    if phase_a_path.exists():
        with open(phase_a_path) as f:
            par = json.load(f)
        for r in par:
            if r.get("status") == "success" and "final_params" in r:
                per_event_params[(r["ticker"], r["date"])] = r["final_params"]

    with open(CFG_DIR / "stop_params.json") as f:
        stop_cfg = json.load(f)
    stop_gamma = stop_cfg.get("gamma") if stop_cfg.get("stop_type") == "spread_scaled_pct" else None
    stop_min_pct = stop_cfg.get("min_stop_pct", 0.0075)

    sell_ratio_path = CFG_DIR / "sell_ratio_params.json"
    sell_ratio_threshold = None
    if sell_ratio_path.exists():
        with open(sell_ratio_path) as f:
            sell_ratio_threshold = json.load(f).get("sell_ratio_threshold")

    with open(CFG_DIR / "exit_params.json") as f:
        exit_cfg = json.load(f)
    exit2_floor_sec = exit_cfg.get("exit2_floor_sec", 5.0)

    with open(CFG_DIR / "ofi_gate_params.json") as f:
        ofi_cfg = json.load(f)
    ofi_threshold = ofi_cfg.get("ofi_norm_threshold", 0.0)

    with open(CFG_DIR / "sizing_params.json") as f:
        sz = json.load(f)

    with open(CFG_DIR / "price_impact_bridge_params.json") as f:
        gate3_cfg = json.load(f)
    exit2_threshold = gate3_cfg.get("exit2_threshold", 1.2)

    # Build work items: capture mode enabled, EXIT_5 disabled
    work_items = []
    for i, ev in enumerate(train_events):
        key = (ev["ticker"], ev["date"])
        fp = per_event_params.get(key, hp)
        work_items.append({
            "ticker": ev["ticker"], "date": ev["date"], "mom_pct": ev["mom_pct"],
            "event_idx": i, "hawkes_params": fp, "rho_E": hp.get("rho", 0.99),
            "rho": hp.get("rho", 0.99), "q_bar_cfg": qbar, "gate3_k": 0.25,
            "exit1_stop_bps": 75.0, "max_hold_sec": 90.0, "p_exit3": 0.70,
            "exit2_threshold": exit2_threshold, "ofi_norm_threshold": ofi_threshold,
            "min_price": 0.0, "use_setup_filter": True, "session_filter": "none",
            "stop_gamma": stop_gamma, "stop_min_pct": stop_min_pct,
            "exit2_floor_sec": exit2_floor_sec,
            "sizer_equity": sz.get("account_equity", 10000.0),
            "sizer_cap": sz.get("max_pos_cap", 3000.0),
            "sizer_half_kelly": sz.get("half_kelly", 0.079),
            "sizer_quarter_kelly": sz.get("quarter_kelly", 0.040),
            "sell_ratio_threshold": sell_ratio_threshold,
            # EXIT_5 disabled; capture mode records snapshots for all thresholds
            "exit5_enabled": False,
            "exit5_capture_mode": True,
            "exit5_min_hold_sec": EXIT5_MIN_HOLD,
            "exit5_max_hold_sec": EXIT5_MAX_HOLD,
            "exit5_ofi_threshold": 0.0,  # not used in capture mode
        })

    # --- Single pass ---
    print(f"\nRunning single pass ({len(work_items)} events, {args_cli.workers} workers)...")
    t0 = time.time()

    from backtest.runner import _process_event

    baseline_trades = []
    errors = 0
    completed = 0
    with ProcessPoolExecutor(max_workers=args_cli.workers) as executor:
        futures = {executor.submit(_process_event, item): item for item in work_items}
        for future in as_completed(futures):
            completed += 1
            try:
                results = future.result()
                for r in results:
                    if r.get("status") == "trade":
                        baseline_trades.append(r)
            except Exception as e:
                errors += 1
            if completed % 200 == 0:
                elapsed = time.time() - t0
                rate = completed / elapsed
                eta = (len(work_items) - completed) / rate if rate > 0 else 0
                print(f"  {completed}/{len(work_items)} events  "
                      f"{len(baseline_trades)} trades  "
                      f"[{elapsed:.0f}s elapsed, ~{eta:.0f}s remaining]")

    elapsed = time.time() - t0
    print(f"\nSingle pass complete: {len(baseline_trades)} trades from "
          f"{len(work_items)} events in {elapsed:.0f}s ({errors} errors)")

    if not baseline_trades:
        print("ERROR: No trades produced. Aborting.")
        sys.exit(1)

    # --- Baseline (EXIT_5 disabled) ---
    baseline = compute_metrics(baseline_trades, "disabled")
    baseline["exit5_enabled"] = False
    baseline_n = baseline["n_trades"]
    print(f"\nBaseline (EXIT_5 disabled): n={baseline_n}, PF={baseline['profit_factor']:.4f}, "
          f"EXIT_1={baseline['exit1_pct']:.1f}%")

    # --- Evaluate all thresholds ---
    sweep_results = [baseline]

    print(f"\nEvaluating {len(THRESHOLDS)} thresholds...")
    header = f"{'Thresh':>8} {'n':>8} {'PF':>8} {'WIN%':>7} {'E5%':>7} {'E1%':>7} "
    header += f"{'E5_PNL':>9} {'E1_PNL':>9} {'PASS?':>6}"
    print(header)
    print("-" * len(header))

    for thresh in THRESHOLDS:
        relabeled = apply_threshold(baseline_trades, thresh)
        r = compute_metrics(relabeled, thresh)

        n_ok = abs(r["n_trades"] - baseline_n) / max(baseline_n, 1) <= TRADE_COUNT_TOLERANCE
        e5_ok = r["exit5_pct"] <= EXIT5_PCT_MAX
        e5_better = (r["mean_exit5_pnl"] is not None and r["mean_exit1_pnl"] is not None
                     and r["mean_exit5_pnl"] > r["mean_exit1_pnl"])
        passes = n_ok and e5_ok and e5_better
        r["selection_pass"] = passes
        r["criteria"] = {"n_ok": n_ok, "e5_pct_ok": e5_ok, "e5_better_than_e1": e5_better}

        sweep_results.append(r)
        print(f"{thresh:>8.2f} {r['n_trades']:>8d} {r['profit_factor']:>8.4f} "
              f"{r['win_rate']:>6.1f}% {r['exit5_pct']:>6.1f}% {r['exit1_pct']:>6.1f}% "
              f"{(r['mean_exit5_pnl'] or 0):>9.4f} {(r['mean_exit1_pnl'] or 0):>9.4f} "
              f"{'YES' if passes else 'no':>6}")

    # --- Select best ---
    passing = [r for r in sweep_results if r.get("selection_pass")]
    if not passing:
        print("\nESCALATION: No threshold satisfies all selection criteria.")
        print("  Review sweep results. Do not select a threshold.")
        write_json_atomic({
            "status": "ESCALATION",
            "baseline": baseline,
            "sweep": sweep_results,
        }, RESULTS_DIR / "exit5_sweep_results.json")
        sys.exit(1)

    best = max(passing, key=lambda r: r["profit_factor"])
    print(f"\nSelected threshold: {best['threshold']:.2f}")
    print(f"  PF={best['profit_factor']:.4f} (baseline={baseline['profit_factor']:.4f})")
    print(f"  EXIT_5%={best['exit5_pct']:.1f}%, EXIT_1%={best['exit1_pct']:.1f}%")
    print(f"  mean_exit5_pnl={best['mean_exit5_pnl']:.4f}, mean_exit1_pnl={best['mean_exit1_pnl']:.4f}")

    write_json_atomic({
        "status": "ok",
        "selected_threshold": best["threshold"],
        "baseline": baseline,
        "sweep": sweep_results,
    }, RESULTS_DIR / "exit5_sweep_results.json")

    # Update config
    with open(CONFIG_DIR / "exit_params.json") as f:
        exit_params = json.load(f)
    exit_params["exit5_ofi_threshold"] = best["threshold"]
    with open(CONFIG_DIR / "exit_params.json", "w") as f:
        json.dump(exit_params, f, indent=2)
    print(f"Updated exit_params.json: exit5_ofi_threshold={best['threshold']:.2f}")

    return best["threshold"]


if __name__ == "__main__":
    main()
