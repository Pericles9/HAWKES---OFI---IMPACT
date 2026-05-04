#!/usr/bin/env python3
"""Phase U EXIT_D Sensitivity Sweep (T10)
==========================================
7-theta x 7-tau = 49 combos.

Approach:
  1. Load per_trade.parquet from the base Phase U run (natural_exit_* fields).
  2. For each event, generate or load a replay cache via
     tools.exit_d_tuning.replay.replay_event_with_intensity (same Hawkes
     replay as the runner — disk-cached so re-runs are fast).
  3. For each (theta, tau_min) combo, re-simulate EXIT_D using
     simulate_exit_d with natural_exit_idx as the exit bound.
  4. Compute PF/win rate/n_trades per combo and write a grid table.

Output:
  results/phase_u/sensitivity/grid_summary.json
  results/phase_u/sensitivity/{theta}_{tau_min}/run_summary.json  (49 files)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.exit_d_tuning.replay import replay_event_with_intensity
from tools.exit_d_tuning.simulate import simulate_exit_d


# ── Sweep grid ────────────────────────────────────────────────────────

THETA_GRID = [0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
TAU_GRID   = [4.0,  6.0,  8.0, 10.0, 12.0, 16.0, 20.0]   # seconds


# ── Per-event replay cache generation ─────────────────────────────────

def _build_event_replay(args: tuple) -> dict:
    """Worker: generate replay cache for one event. Returns status dict."""
    ticker, date, cache_dir_str = args
    cache_dir = Path(cache_dir_str)
    try:
        r = replay_event_with_intensity(
            ticker=ticker, date=date, cache_dir=cache_dir
        )
        return {"ticker": ticker, "date": date, "status": "ok",
                "n_ticks": len(r.timestamps_ns)}
    except Exception as e:
        return {"ticker": ticker, "date": date, "status": "error", "error": str(e)}


# ── Aggregate PnL into profit factor ─────────────────────────────────

def _pf(pnl_arr: np.ndarray) -> float:
    wins = pnl_arr[pnl_arr > 0]
    losses = pnl_arr[pnl_arr < 0]
    w = float(np.sum(wins)) if len(wins) > 0 else 0.0
    l = float(np.abs(np.sum(losses))) if len(losses) > 0 else 1e-10
    return w / l


# ── Simulate one combo across all events ──────────────────────────────

def _simulate_combo(
    theta: float,
    tau_min: float,
    events: list[tuple[str, str]],
    per_trade_df: pd.DataFrame,
    cache_dir: Path,
) -> dict:
    """Run EXIT_D simulation for one (theta, tau_min) pair across all events.

    For each trade: if EXIT_D fires before natural_exit_idx, use EXIT_D price;
    otherwise use natural_exit price.
    """
    pnl_list = []
    n_exit_d = 0
    n_natural = 0
    n_disabled = 0

    for ticker, date in events:
        try:
            replay = replay_event_with_intensity(
                ticker=ticker, date=date, cache_dir=cache_dir
            )
        except Exception:
            continue

        ev_trades = per_trade_df[
            (per_trade_df["ticker"] == ticker) & (per_trade_df["date"] == date)
        ].copy()
        if ev_trades.empty:
            continue

        # Use natural_exit as the bound for EXIT_D re-simulation
        trades_for_sim = ev_trades[[
            "trade_seq", "entry_idx", "entry_ts", "entry_price",
        ]].copy()
        trades_for_sim["exit_idx"]    = ev_trades["natural_exit_idx"]
        trades_for_sim["exit_ts"]     = ev_trades["natural_exit_ts"]
        trades_for_sim["exit_price"]  = ev_trades["natural_exit_price"]
        trades_for_sim["pnl_pct"]     = ev_trades["natural_exit_pnl_pct"]

        sim = simulate_exit_d(replay, trades_for_sim, theta=theta,
                              tau_min_sec=tau_min)

        for k in range(len(sim.trade_seq)):
            ep = float(sim.entry_price[k])
            if sim.exit_d_would_fire[k]:
                pnl_list.append(float(sim.exit_d_pnl_pct[k]))
                n_exit_d += 1
            elif sim.exit_d_reason[k] == "disabled_high_i_at_entry":
                nat_price = float(trades_for_sim["exit_price"].iloc[k])
                pnl_list.append((nat_price - ep) / ep * 100.0 if ep > 0 else 0.0)
                n_disabled += 1
            else:
                nat_price = float(sim.original_exit_price[k])
                pnl_list.append((nat_price - ep) / ep * 100.0 if ep > 0 else 0.0)
                n_natural += 1

    pnl = np.array(pnl_list)
    n_trades = len(pnl)
    if n_trades == 0:
        return {
            "theta": theta, "tau_min_sec": tau_min,
            "n_trades": 0, "profit_factor": None,
        }

    return {
        "theta": theta,
        "tau_min_sec": tau_min,
        "n_trades": int(n_trades),
        "profit_factor": round(_pf(pnl), 4),
        "win_rate": round(float(np.mean(pnl > 0)) * 100, 2),
        "mean_pnl_pct": round(float(np.mean(pnl)), 4),
        "total_pnl_pct": round(float(np.sum(pnl)), 4),
        "n_exit_d_fired": int(n_exit_d),
        "n_natural_exit": int(n_natural),
        "n_disabled": int(n_disabled),
    }


# ── Main ─────────────────────────────────────────────────────────────


def parse_args():
    p = argparse.ArgumentParser(
        description="Phase U EXIT_D sensitivity sweep (7 theta x 7 tau = 49 combos)"
    )
    p.add_argument("--base-results-dir", type=str,
                   default="results/phase_u/100_val_seed42",
                   help="Directory with per_trade.parquet from T7 run")
    p.add_argument("--cache-dir", type=str,
                   default="results/phase_u/replay_caches",
                   help="Replay cache directory (generated first pass)")
    p.add_argument("--output-dir", type=str,
                   default="results/phase_u/sensitivity",
                   help="Output directory for sweep results")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--force-recompute", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent

    base_dir  = repo_root / args.base_results_dir
    cache_dir = repo_root / args.cache_dir
    out_dir   = repo_root / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # ── Load base run data ──
    per_trade_path = base_dir / "per_trade.parquet"
    if not per_trade_path.exists():
        print(f"ERROR: {per_trade_path} not found. Run T7 first.")
        sys.exit(1)

    per_ev_path = base_dir / "per_event_summary.json"
    if not per_ev_path.exists():
        print(f"ERROR: {per_ev_path} not found. Run T7 first.")
        sys.exit(1)

    per_trade_df = pd.read_parquet(per_trade_path)
    with open(per_ev_path) as f:
        per_ev_summary = json.load(f)

    events = [(ev["ticker"], ev["date"])
              for ev in per_ev_summary if ev.get("status") == "event"]
    print(f"Events from T7: {len(events)}")
    print(f"Trades from T7: {len(per_trade_df)}")

    # ── Phase 1: generate replay caches ──
    print("\n--- Generating replay caches ---")
    t0 = time.time()
    cache_args = [(t, d, str(cache_dir)) for t, d in events]
    n_ok = 0; n_err = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_build_event_replay, a): a for a in cache_args}
        for fut in as_completed(futs):
            res = fut.result()
            if res["status"] == "ok":
                n_ok += 1
            else:
                n_err += 1
                print(f"  CACHE ERROR {res['ticker']} {res['date']}: {res.get('error')}")
    print(f"Caches ready: {n_ok} ok, {n_err} errors in {time.time()-t0:.1f}s")

    # Reload events list (only those with successful caches)
    events_ok = []
    for ticker, date in events:
        pq = cache_dir / f"{ticker}_{date}_replay.parquet"
        if pq.exists():
            events_ok.append((ticker, date))
    print(f"Events with valid cache: {len(events_ok)}")

    # ── Phase 2: sweep 49 combos ──
    print(f"\n--- EXIT_D sensitivity sweep: {len(THETA_GRID)}x{len(TAU_GRID)} = "
          f"{len(THETA_GRID)*len(TAU_GRID)} combos ---")
    combos = [(th, tm) for th in THETA_GRID for tm in TAU_GRID]
    t0 = time.time()

    results = []
    for theta, tau_min in combos:
        r = _simulate_combo(theta, tau_min, events_ok, per_trade_df, cache_dir)
        results.append(r)
        pf = r.get("profit_factor")
        pf_str = f"{pf:.4f}" if pf is not None else "N/A"
        print(f"  theta={theta:.2f} tau={tau_min:5.1f}s  "
              f"PF={pf_str}  n_trades={r['n_trades']}  "
              f"n_exit_d={r.get('n_exit_d_fired', 0)}")

        # Escalation check
        if pf is not None and pf > 3.0:
            print(f"  ESCALATION: PF={pf:.4f} > 3.0 at "
                  f"theta={theta} tau={tau_min} — potential data leak. "
                  f"Hard stop.")
            sys.exit(1)
        if r["n_trades"] < 50:
            print(f"  ESCALATION: n_trades={r['n_trades']} < 50 at "
                  f"theta={theta} tau={tau_min}. Hard stop.")
            sys.exit(1)

    print(f"\nSweep complete in {time.time()-t0:.1f}s")

    # ── Write per-combo summaries ──
    for r in results:
        key = f"{r['theta']:.2f}_{r['tau_min_sec']:.1f}"
        combo_dir = out_dir / key
        combo_dir.mkdir(parents=True, exist_ok=True)
        out_path = combo_dir / "run_summary.json"
        with open(out_path, "w") as f:
            json.dump(r, f, indent=2)

    # ── Assemble grid table ──
    grid_summary = {
        "theta_grid": THETA_GRID,
        "tau_grid": TAU_GRID,
        "combos": results,
    }
    grid_path = out_dir / "grid_summary.json"
    with open(grid_path, "w") as f:
        json.dump(grid_summary, f, indent=2)
    print(f"\nGrid summary written to {grid_path}")

    # ── Print top-10 by PF ──
    valid = [r for r in results if r.get("profit_factor") is not None]
    top10 = sorted(valid, key=lambda r: r["profit_factor"], reverse=True)[:10]
    print("\n=== Top 10 combos by PF ===")
    print(f"{'theta':>7} {'tau_min':>8} {'PF':>8} {'n_trades':>9} "
          f"{'win%':>7} {'n_exit_d':>9}")
    print("-" * 58)
    for r in top10:
        print(f"{r['theta']:>7.2f} {r['tau_min_sec']:>8.1f} "
              f"{r['profit_factor']:>8.4f} {r['n_trades']:>9d} "
              f"{r['win_rate']:>7.2f} {r.get('n_exit_d_fired',0):>9d}")


if __name__ == "__main__":
    main()
