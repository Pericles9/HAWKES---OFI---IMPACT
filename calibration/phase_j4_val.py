#!/usr/bin/env python3
"""
Phase J4 -- Val Comparison: EXIT_5 disabled vs enabled
=======================================================
Runs 100-event val sample (seed=42) twice:
  1. EXIT_5 disabled (baseline)
  2. EXIT_5 enabled (calibrated threshold from sweep results)

Checks success criteria:
  - PF with EXIT_5 > 1.5297 (Phase H4 val baseline)
  - EXIT_1% with EXIT_5 < 34.6% (Phase H4 val baseline)
  - mean EXIT_5 PnL > mean EXIT_1 PnL
  - WF 5th pct > 1.0 on all windows
  - Trade count within 10% of no-EXIT_5 baseline

Produces 4 Plotly charts:
  01_pnl_distribution.html   -- PnL % CDF, disabled vs enabled
  02_exit_breakdown.html     -- Exit type breakdown bar chart
  03_exit5_vs_exit1.html     -- EXIT_5 vs EXIT_1 PnL distribution
  04_ofi_at_fire.html        -- post_entry_ofi_norm histogram at EXIT_5 fires

Output: results/phase_j/j4_exit5/
"""
from __future__ import annotations

import json
import logging
import math
import os
import random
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

# Phase H4 val baseline benchmarks
PF_BENCHMARK = 1.5297
EXIT1_PCT_BENCHMARK = 34.6
TRADE_COUNT_TOLERANCE = 0.10
MAX_WORKERS = 6
VAL_SAMPLE = 100
SEED = 42

# Phase H4 WF benchmark
WF_5TH_PCT_FLOOR = 1.0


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


def walk_forward_pf(pnl_arr, windows=(20, 30, 50)):
    """5th percentile of per-window PF across rolling windows."""
    result = {}
    for w in windows:
        if len(pnl_arr) < w:
            result[str(w)] = None
            continue
        pfs = []
        for i in range(len(pnl_arr) - w + 1):
            pfs.append(pf(pnl_arr[i:i + w]))
        arr = np.array(pfs)
        result[str(w)] = round(float(np.percentile(arr, 5)), 4)
    return result


def run_events(work_items: list, workers: int) -> list:
    from backtest.runner import _process_event
    all_trades = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_process_event, item): item for item in work_items}
        for future in as_completed(futures):
            try:
                results = future.result()
                for r in results:
                    if r.get("status") == "trade":
                        all_trades.append(r)
            except Exception:
                pass
    return all_trades


def compute_run_metrics(trades: list) -> dict:
    if not trades:
        return {"n_trades": 0}
    pnl_arr = np.array([t["pnl_pct"] for t in trades])
    exits = [t.get("exit_type") for t in trades]
    exit_counts = defaultdict(int)
    for e in exits:
        exit_counts[e] += 1
    n = len(trades)
    e5 = [t for t in trades if t.get("exit_type") == "EXIT_5"]
    e1 = [t for t in trades if t.get("exit_type") == "EXIT_1"]
    e5_pct = 100.0 * len(e5) / n if n > 0 else 0.0
    e1_pct = 100.0 * len(e1) / n if n > 0 else 0.0
    mean_e5 = float(np.mean([t["pnl_pct"] for t in e5])) if e5 else float("nan")
    mean_e1 = float(np.mean([t["pnl_pct"] for t in e1])) if e1 else float("nan")
    wf = walk_forward_pf(pnl_arr)
    return {
        "n_trades": n,
        "profit_factor": round(pf(pnl_arr), 4),
        "win_rate": round(100.0 * float(np.mean(pnl_arr > 0)), 2),
        "mean_pnl": round(float(np.mean(pnl_arr)), 4),
        "median_pnl": round(float(np.median(pnl_arr)), 4),
        "total_pnl": round(float(np.sum(pnl_arr)), 2),
        "exit_breakdown": dict(exit_counts),
        "exit5_count": len(e5),
        "exit5_pct": round(e5_pct, 2),
        "exit1_count": len(e1),
        "exit1_pct": round(e1_pct, 2),
        "mean_exit5_pnl": round(mean_e5, 4) if not math.isnan(mean_e5) else None,
        "mean_exit1_pnl": round(mean_e1, 4) if not math.isnan(mean_e1) else None,
        "walk_forward_5th_pct": wf,
    }


def make_charts(disabled_trades, enabled_trades, threshold, out_dir: Path) -> None:
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("plotly not available -- skipping charts")
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    # Chart 1: PnL distribution CDF comparison
    d_pnl = sorted([t["pnl_pct"] for t in disabled_trades])
    e_pnl = sorted([t["pnl_pct"] for t in enabled_trades])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d_pnl, y=np.linspace(0, 1, len(d_pnl)),
                             name="EXIT_5 disabled", mode="lines"))
    fig.add_trace(go.Scatter(x=e_pnl, y=np.linspace(0, 1, len(e_pnl)),
                             name=f"EXIT_5 enabled (thr={threshold:.2f})", mode="lines"))
    fig.update_layout(title="PnL % CDF: EXIT_5 disabled vs enabled (100-event val)",
                      xaxis_title="PnL %", yaxis_title="CDF")
    fig.write_html(str(out_dir / "01_pnl_distribution.html"))
    print(f"  Chart 1: {out_dir / '01_pnl_distribution.html'}")

    # Chart 2: Exit breakdown bar
    all_types = ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4", "EXIT_5"]
    def _counts(trades):
        c = defaultdict(int)
        for t in trades:
            c[t.get("exit_type", "UNKNOWN")] += 1
        return c
    dc = _counts(disabled_trades)
    ec = _counts(enabled_trades)
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(name="EXIT_5 disabled",
                          x=all_types, y=[dc.get(k, 0) for k in all_types]))
    fig2.add_trace(go.Bar(name=f"EXIT_5 enabled (thr={threshold:.2f})",
                          x=all_types, y=[ec.get(k, 0) for k in all_types]))
    fig2.update_layout(title="Exit Type Breakdown: 100-event val",
                       yaxis_title="Count", barmode="group")
    fig2.write_html(str(out_dir / "02_exit_breakdown.html"))
    print(f"  Chart 2: {out_dir / '02_exit_breakdown.html'}")

    # Chart 3: EXIT_5 vs EXIT_1 PnL distributions (enabled run only)
    e5_pnl = [t["pnl_pct"] for t in enabled_trades if t.get("exit_type") == "EXIT_5"]
    e1_pnl = [t["pnl_pct"] for t in enabled_trades if t.get("exit_type") == "EXIT_1"]
    fig3 = go.Figure()
    if e5_pnl:
        fig3.add_trace(go.Histogram(x=e5_pnl, name="EXIT_5", opacity=0.7, nbinsx=50))
    if e1_pnl:
        fig3.add_trace(go.Histogram(x=e1_pnl, name="EXIT_1", opacity=0.7, nbinsx=50))
    fig3.update_layout(title=f"EXIT_5 vs EXIT_1 PnL (enabled, thr={threshold:.2f}, 100-event val)",
                       xaxis_title="PnL %", yaxis_title="Count", barmode="overlay")
    fig3.write_html(str(out_dir / "03_exit5_vs_exit1.html"))
    print(f"  Chart 3: {out_dir / '03_exit5_vs_exit1.html'}")

    # Chart 4: post_entry_ofi_norm histogram at EXIT_5 fires
    ofi_vals = [t["post_entry_ofi_norm"] for t in enabled_trades
                if t.get("exit_type") == "EXIT_5" and t.get("post_entry_ofi_norm") is not None]
    fig4 = go.Figure()
    if ofi_vals:
        fig4.add_trace(go.Histogram(x=ofi_vals, nbinsx=50, name="EXIT_5 OFI at fire"))
    fig4.update_layout(title=f"post_entry_ofi_norm at EXIT_5 fires (thr={threshold:.2f}, 100-event val)",
                       xaxis_title="post_entry_ofi_norm", yaxis_title="Count")
    fig4.write_html(str(out_dir / "04_ofi_at_fire.html"))
    print(f"  Chart 4: {out_dir / '04_ofi_at_fire.html'}")


def build_work_items(events, hp, qbar, per_event_params, stop_gamma, stop_min_pct,
                     sell_ratio_threshold, exit2_floor_sec, ofi_threshold, sz,
                     exit2_threshold, exit5_enabled, exit5_ofi_threshold) -> list:
    work = []
    for i, ev in enumerate(events):
        key = (ev["ticker"], ev["date"])
        fp = per_event_params.get(key, hp)
        work.append({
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
            "exit5_enabled": exit5_enabled,
            "exit5_min_hold_sec": 2.0,
            "exit5_max_hold_sec": 5.0,
            "exit5_ofi_threshold": exit5_ofi_threshold,
        })
    return work


def year_stratified_sample(events, n, seed):
    """Proportional allocation by year, same logic as runner.py."""
    by_year = defaultdict(list)
    for ev in events:
        by_year[ev["date"][:4]].append(ev)
    total = len(events)
    alloc = {}
    for yr, evs in by_year.items():
        alloc[yr] = max(1, round(n * len(evs) / total))
    # Fix rounding
    diff = n - sum(alloc.values())
    if diff != 0:
        year_sizes = sorted(alloc.keys(), key=lambda y: len(by_year[y]), reverse=True)
        for yr in year_sizes:
            if diff == 0:
                break
            alloc[yr] += 1 if diff > 0 else -1
            diff -= 1 if diff > 0 else -1
    rng = random.Random(seed)
    sampled = []
    for yr in sorted(alloc.keys()):
        k = alloc[yr]
        pool = by_year[yr]
        sampled.extend(rng.sample(pool, min(k, len(pool))))
    return sampled


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    args = parser.parse_args()

    LOG_DIR.mkdir(exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(
        level=logging.WARNING,
        handlers=[logging.FileHandler(LOG_DIR / f"phase_j4_val_{ts}.log")],
    )

    print("Phase J4 -- Val Comparison (100-event, seed=42)")

    # Load sweep results to get selected threshold
    sweep_path = RESULTS_DIR / "exit5_sweep_results.json"
    if not sweep_path.exists():
        print(f"ERROR: Sweep results not found at {sweep_path}")
        print("  Run phase_j4_exit5_sweep.py first.")
        sys.exit(1)
    with open(sweep_path) as f:
        sweep = json.load(f)
    if sweep.get("status") != "ok":
        print(f"ERROR: Sweep status is '{sweep.get('status')}' — not 'ok'. Cannot proceed.")
        sys.exit(1)
    threshold = sweep["selected_threshold"]
    print(f"Selected threshold from sweep: {threshold:.2f}")

    # Load configs
    from data.loaders.trades import list_events
    from data.schemas.mom_db import CONFIG_DIR as CFG_DIR

    with open(CFG_DIR / "holdout_boundary.json") as f:
        boundary = json.load(f)
    val_start = boundary["val_split_start_date"]
    test_start = boundary["test_split_start_date"]

    all_events = list_events(min_mom=50.0, require_date=True)
    val_events = [e for e in all_events if val_start <= e["date"] < test_start]
    sample_events = year_stratified_sample(val_events, VAL_SAMPLE, SEED)
    print(f"Val events: {len(val_events)}, sample: {len(sample_events)}")

    with open(CFG_DIR / "hawkes_params.json") as f:
        hp = json.load(f)
    with open(CFG_DIR / "q_bar_tiers.json") as f:
        qbar = json.load(f)
    with open(CFG_DIR / "stop_params.json") as f:
        stop_cfg = json.load(f)
    stop_gamma = stop_cfg.get("gamma") if stop_cfg.get("stop_type") == "spread_scaled_pct" else None
    stop_min_pct = stop_cfg.get("min_stop_pct", 0.0075)
    with open(CFG_DIR / "sizing_params.json") as f:
        sz = json.load(f)
    with open(CFG_DIR / "exit_params.json") as f:
        exit_cfg = json.load(f)
    exit2_floor_sec = exit_cfg.get("exit2_floor_sec", 5.0)
    with open(CFG_DIR / "ofi_gate_params.json") as f:
        ofi_cfg = json.load(f)
    ofi_threshold = ofi_cfg.get("ofi_norm_threshold", 0.0)
    with open(CFG_DIR / "price_impact_bridge_params.json") as f:
        gate3_cfg = json.load(f)
    exit2_threshold = gate3_cfg.get("exit2_threshold", 1.2)
    sell_ratio_path = CFG_DIR / "sell_ratio_params.json"
    sell_ratio_threshold = None
    if sell_ratio_path.exists():
        with open(sell_ratio_path) as f:
            sell_ratio_threshold = json.load(f).get("sell_ratio_threshold")

    phase_a_path = (Path(__file__).resolve().parent.parent
                    / "results" / "phase_a" / "production_fit_results.json")
    per_event_params = {}
    if phase_a_path.exists():
        with open(phase_a_path) as f:
            par = json.load(f)
        for r in par:
            if r.get("status") == "success" and "final_params" in r:
                per_event_params[(r["ticker"], r["date"])] = r["final_params"]

    # ── Run 1: EXIT_5 disabled ──
    print(f"\n[1/2] Running EXIT_5 disabled...")
    t0 = time.time()
    work_disabled = build_work_items(
        sample_events, hp, qbar, per_event_params, stop_gamma, stop_min_pct,
        sell_ratio_threshold, exit2_floor_sec, ofi_threshold, sz,
        exit2_threshold, exit5_enabled=False, exit5_ofi_threshold=threshold,
    )
    disabled_trades = run_events(work_disabled, args.workers)
    disabled_metrics = compute_run_metrics(disabled_trades)
    print(f"  Disabled: n={disabled_metrics['n_trades']}, "
          f"PF={disabled_metrics['profit_factor']:.4f}, "
          f"EXIT_1%={disabled_metrics['exit1_pct']:.1f}%  [{time.time()-t0:.0f}s]")

    # ── Run 2: EXIT_5 enabled ──
    print(f"\n[2/2] Running EXIT_5 enabled (threshold={threshold:.2f})...")
    t0 = time.time()
    work_enabled = build_work_items(
        sample_events, hp, qbar, per_event_params, stop_gamma, stop_min_pct,
        sell_ratio_threshold, exit2_floor_sec, ofi_threshold, sz,
        exit2_threshold, exit5_enabled=True, exit5_ofi_threshold=threshold,
    )
    enabled_trades = run_events(work_enabled, args.workers)
    enabled_metrics = compute_run_metrics(enabled_trades)
    print(f"  Enabled:  n={enabled_metrics['n_trades']}, "
          f"PF={enabled_metrics['profit_factor']:.4f}, "
          f"EXIT_1%={enabled_metrics['exit1_pct']:.1f}%, "
          f"EXIT_5%={enabled_metrics['exit5_pct']:.1f}%  [{time.time()-t0:.0f}s]")

    # ── Success criteria ──
    print("\nSuccess Criteria Check:")
    dm = disabled_metrics
    em = enabled_metrics

    c1_pf = em["profit_factor"] > PF_BENCHMARK
    c2_e1 = em["exit1_pct"] < EXIT1_PCT_BENCHMARK
    c3_e5_vs_e1 = (em["mean_exit5_pnl"] is not None and em["mean_exit1_pnl"] is not None
                   and em["mean_exit5_pnl"] > em["mean_exit1_pnl"])
    c4_wf = all(
        v is not None and v >= WF_5TH_PCT_FLOOR
        for v in em["walk_forward_5th_pct"].values()
    )
    c5_count = abs(em["n_trades"] - dm["n_trades"]) / max(dm["n_trades"], 1) <= TRADE_COUNT_TOLERANCE

    print(f"  C1 PF>{PF_BENCHMARK}: {em['profit_factor']:.4f}  {'PASS' if c1_pf else 'FAIL'}")
    print(f"  C2 EXIT_1%<{EXIT1_PCT_BENCHMARK}: {em['exit1_pct']:.1f}%  {'PASS' if c2_e1 else 'FAIL'}")
    e5_pnl_str = f"{em['mean_exit5_pnl']:.4f}" if em['mean_exit5_pnl'] is not None else "N/A"
    e1_pnl_str = f"{em['mean_exit1_pnl']:.4f}" if em['mean_exit1_pnl'] is not None else "N/A"
    print(f"  C3 mean_EXIT5_pnl>mean_EXIT1_pnl: {e5_pnl_str} vs {e1_pnl_str}  "
          f"{'PASS' if c3_e5_vs_e1 else 'FAIL'}")
    wf_str = ", ".join(f"w{k}={v:.3f}" if v else f"w{k}=N/A"
                       for k, v in em["walk_forward_5th_pct"].items())
    print(f"  C4 WF 5th pct>1.0: {wf_str}  {'PASS' if c4_wf else 'FAIL'}")
    print(f"  C5 Trade count within 10%: {em['n_trades']} vs {dm['n_trades']}  "
          f"{'PASS' if c5_count else 'FAIL'}")

    all_pass = c1_pf and c2_e1 and c3_e5_vs_e1 and c4_wf and c5_count
    print(f"\nOverall: {'PASS' if all_pass else 'FAIL -- REVIEW REQUIRED'}")

    if not all_pass:
        failed = []
        if not c1_pf: failed.append("PF below benchmark")
        if not c2_e1: failed.append("EXIT_1% above benchmark")
        if not c3_e5_vs_e1: failed.append("mean EXIT_5 PnL not > mean EXIT_1 PnL")
        if not c4_wf: failed.append("WF 5th pct below 1.0")
        if not c5_count: failed.append("trade count outside 10% tolerance")
        print(f"  Failed criteria: {', '.join(failed)}")

    # ── Save results ──
    comparison = {
        "status": "pass" if all_pass else "fail",
        "threshold": threshold,
        "val_sample": VAL_SAMPLE,
        "seed": SEED,
        "criteria": {
            "c1_pf_gt_benchmark": c1_pf,
            "c2_exit1_pct_lt_benchmark": c2_e1,
            "c3_exit5_pnl_gt_exit1_pnl": c3_e5_vs_e1,
            "c4_wf_5th_pct_gt_1": c4_wf,
            "c5_trade_count_within_10pct": c5_count,
        },
        "benchmarks": {
            "pf_benchmark": PF_BENCHMARK,
            "exit1_pct_benchmark": EXIT1_PCT_BENCHMARK,
            "wf_5th_pct_floor": WF_5TH_PCT_FLOOR,
        },
        "disabled": disabled_metrics,
        "enabled": enabled_metrics,
    }
    write_json_atomic(comparison, RESULTS_DIR / "val_comparison.json")

    # ── Charts ──
    print("\nProducing charts...")
    make_charts(disabled_trades, enabled_trades, threshold, RESULTS_DIR / "charts_val")

    print("\nDone.")
    return all_pass


if __name__ == "__main__":
    main()
