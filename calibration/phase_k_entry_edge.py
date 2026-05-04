#!/usr/bin/env python3
"""
Phase K -- Entry Edge Validation
=================================
Measures fixed-horizon forward returns at each entry to validate entry edge
independent of the exit system.

Source trades: results/phase_e_v6/backtest_val_trades.json (161,193 records)
Forward prices: quotes.parquet per (ticker, date) event folder.
Horizons: 5s, 10s, 30s, 60s, 90s. Primary: t+10s.
Success metric: mean cost-adjusted forward return > 0 at t+10s.

Outputs:
  results/phase_k/forward_returns.parquet
  results/phase_k/horizon_summary.json
  results/phase_k/stratification_summary.json
  results/phase_k/charts/01..07_*.html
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

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "phase_k"
CHARTS_DIR = RESULTS_DIR / "charts"
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
TRADES_PATH = (
    Path(__file__).resolve().parent.parent
    / "results" / "phase_e_v6" / "backtest_val_trades.json"
)

HORIZONS = [5, 10, 30, 60, 90]
GAP_TOLERANCE_SEC = 5.0  # null if no quote within 5s of target
MAX_WORKERS = 6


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


def _process_batch(args: dict) -> list[dict]:
    """Worker: resolve forward prices for all entries in one (ticker, date) batch."""
    import numpy as np
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    from data.loaders.quotes import load_quotes
    from data.loaders.trades import list_events
    from data.schemas.mom_db import NS_PER_SECOND, FILTERED_DIR
    from data.loaders.trades import load_trades

    ticker = args["ticker"]
    date = args["date"]
    entries = args["entries"]  # list of dicts with entry_id, entry_t_sec, entry_price, spread_pct, etc.
    horizons = args["horizons"]
    gap_tol_ns = int(args["gap_tolerance_sec"] * NS_PER_SECOND)

    results = []

    try:
        # Find mom_pct for this event
        candidates = list(FILTERED_DIR.glob(f"{ticker}_{date}_*"))
        if not candidates:
            for e in entries:
                results.append({
                    "entry_id": e["entry_id"],
                    "error": "no_event_dir",
                    "horizons": {h: None for h in horizons},
                })
            return results

        event_dir = candidates[0]

        # Load quotes
        qd = load_quotes(ticker, date, float(event_dir.name.split("_")[-1]))
        # Load trades (to reconstruct absolute entry timestamps)
        td = load_trades(ticker, date, float(event_dir.name.split("_")[-1]))

        if len(qd.timestamps) == 0 or len(td.timestamps) == 0:
            for e in entries:
                results.append({
                    "entry_id": e["entry_id"],
                    "error": "empty_data",
                    "horizons": {h: None for h in horizons},
                })
            return results

        # Reconstruct absolute entry timestamp: ts[0] + entry_t_sec * NS
        for e in entries:
            abs_entry_ns = td.timestamps[0] + int(e["entry_t_sec"] * NS_PER_SECOND)

            horizon_results = {}
            for h in horizons:
                target_ns = abs_entry_ns + int(h * NS_PER_SECOND)
                # First quote at or after target_ns
                idx = int(np.searchsorted(qd.timestamps, target_ns, side="left"))
                if idx >= len(qd.timestamps):
                    # No quote after target — use last quote if within gap tolerance
                    idx = len(qd.timestamps) - 1
                    if abs(qd.timestamps[idx] - target_ns) > gap_tol_ns:
                        horizon_results[h] = None
                        continue
                else:
                    if qd.timestamps[idx] - target_ns > gap_tol_ns:
                        horizon_results[h] = None
                        continue

                bid = float(qd.bid_prices[idx])
                ask = float(qd.ask_prices[idx])
                if bid <= 0 or ask <= 0 or bid >= ask * 2:
                    horizon_results[h] = None
                    continue
                fwd_mid = (bid + ask) / 2.0
                horizon_results[h] = fwd_mid

            results.append({
                "entry_id": e["entry_id"],
                "error": None,
                "entry_price": e["entry_price"],
                "spread_pct": e["spread_pct"],
                "sell_ratio": e["sell_ratio"],
                "E_margin": e["E_margin"],
                "e_peak_ratio": e["e_peak_ratio"],
                "horizons": horizon_results,
            })

    except Exception as ex:
        for e in entries:
            results.append({
                "entry_id": e["entry_id"],
                "error": str(ex),
                "horizons": {h: None for h in horizons},
            })

    return results


def run_k1(trades: list) -> list:
    """K1: Load and validate entry records."""
    print("\n[K1] Validating entry records...")
    n = len(trades)
    print(f"  Total entries: {n}")

    # K1a
    if n < 150_000:
        print(f"  HARD STOP K1a: entry count {n} < 150,000")
        sys.exit(1)

    fields_to_check = [
        ("spread_pct_at_entry", "spread_pct_at_entry"),
        ("sell_ratio_at_entry", "sell_ratio"),
        ("E_at_entry", "E_margin"),
        ("e_peak_since_tevent_at_entry", "e_peak_ratio"),
    ]
    for src_field, display_name in fields_to_check:
        nulls = sum(1 for t in trades if t.get(src_field) is None)
        pct = 100.0 * nulls / n
        flag = " *** HIGH" if pct > 5.0 else ""
        print(f"  {display_name} null rate: {nulls}/{n} ({pct:.2f}%){flag}")
        # K1b
        if src_field == "spread_pct_at_entry" and pct > 5.0:
            print(f"  HARD STOP K1b: spread_pct_at_entry null rate {pct:.2f}% > 5%")
            sys.exit(1)

    print("  K1 PASS")
    return trades


def run_k2(trades: list, workers: int) -> list[dict]:
    """K2: Forward price lookup per (ticker, date) batch."""
    print(f"\n[K2] Forward price lookup ({len(trades)} entries, {workers} workers)...")

    # Group by (ticker, date)
    batches = defaultdict(list)
    for i, t in enumerate(trades):
        batches[(t["ticker"], t["date"])].append({
            "entry_id": i,
            "entry_t_sec": t["entry_t_sec"],
            "entry_price": t["entry_price"],
            "spread_pct": t["spread_pct_at_entry"],
            "sell_ratio": t["sell_ratio_at_entry"],
            "E_margin": t["E_at_entry"],
            "e_peak_ratio": t["e_peak_since_tevent_at_entry"],
        })

    work_items = [
        {
            "ticker": ticker,
            "date": date,
            "entries": entries,
            "horizons": HORIZONS,
            "gap_tolerance_sec": GAP_TOLERANCE_SEC,
        }
        for (ticker, date), entries in batches.items()
    ]
    print(f"  Batches: {len(work_items)} unique (ticker, date) pairs")

    all_results = [None] * len(trades)
    errors = 0
    completed = 0
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_process_batch, item): item for item in work_items}
        for future in as_completed(futures):
            completed += 1
            try:
                batch_results = future.result()
                for r in batch_results:
                    all_results[r["entry_id"]] = r
                    if r.get("error"):
                        errors += 1
            except Exception as ex:
                errors += 1
            if completed % 100 == 0:
                elapsed = time.time() - t0
                rate = completed / elapsed
                eta = (len(work_items) - completed) / rate if rate > 0 else 0
                print(f"  {completed}/{len(work_items)} batches  [{elapsed:.0f}s, ~{eta:.0f}s remaining]")

    elapsed = time.time() - t0
    print(f"  Done: {len(work_items)} batches in {elapsed:.0f}s ({errors} errors)")

    # Null rates per horizon
    for h in HORIZONS:
        nulls = sum(1 for r in all_results if r is None or r["horizons"].get(h) is None)
        pct = 100.0 * nulls / len(trades)
        flag = " *** HIGH" if pct > 10.0 else ""
        print(f"  t+{h}s null rate: {nulls}/{len(trades)} ({pct:.2f}%){flag}")
        # K2a
        if h == 10 and pct > 10.0:
            print(f"  HARD STOP K2a: t+10s null rate {pct:.2f}% > 10%")
            sys.exit(1)

    print("  K2 PASS")
    return all_results


def run_k3(trades: list, fwd_results: list[dict]) -> list[dict]:
    """K3: Compute forward returns and write parquet."""
    print("\n[K3] Computing forward returns...")
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = []
    for i, (trade, fwd) in enumerate(zip(trades, fwd_results)):
        if fwd is None:
            continue
        entry_price = trade["entry_price"]
        spread_pct = trade["spread_pct_at_entry"] or 0.0
        for h in HORIZONS:
            fwd_mid = fwd["horizons"].get(h)
            if fwd_mid is None or entry_price <= 0:
                continue
            raw_ret = (fwd_mid - entry_price) / entry_price
            cost_adj = raw_ret - spread_pct / 100.0  # spread_pct is percent, return is fraction
            rows.append({
                "entry_id": i,
                "horizon_sec": h,
                "raw_return": raw_ret,
                "cost_adj_return": cost_adj,
                "spread_pct_at_entry": spread_pct,
                "sell_ratio": trade.get("sell_ratio_at_entry"),
                "E_margin": trade.get("E_at_entry"),
                "e_peak_ratio": trade.get("e_peak_since_tevent_at_entry"),
            })

    print(f"  {len(rows)} (entry, horizon) records")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "forward_returns.parquet"
    schema = pa.schema([
        pa.field("entry_id", pa.int32()),
        pa.field("horizon_sec", pa.int16()),
        pa.field("raw_return", pa.float64()),
        pa.field("cost_adj_return", pa.float64()),
        pa.field("spread_pct_at_entry", pa.float64()),
        pa.field("sell_ratio", pa.float64()),
        pa.field("E_margin", pa.float64()),
        pa.field("e_peak_ratio", pa.float64()),
    ])
    arrays = {k: [r[k] for r in rows] for k in schema.names}
    table = pa.table(
        {k: pa.array(v, type=schema.field(k).type) for k, v in arrays.items()}
    )
    pq.write_table(table, str(out_path))
    print(f"  Written: {out_path}")
    return rows


def run_k4(rows: list[dict]) -> dict:
    """K4: Aggregate statistics per horizon."""
    print("\n[K4] Aggregate statistics...")

    by_horizon = defaultdict(list)
    for r in rows:
        by_horizon[r["horizon_sec"]].append(r)

    summary = {}
    table_lines = []
    header = f"{'horizon':>8} {'n':>8} {'mean_raw':>10} {'mean_cadj':>10} {'pct_pos':>8} {'p25':>8} {'p75':>8}"
    print("  " + header)
    print("  " + "-" * len(header))

    for h in HORIZONS:
        h_rows = by_horizon[h]
        if not h_rows:
            continue
        raw = np.array([r["raw_return"] for r in h_rows])
        cadj = np.array([r["cost_adj_return"] for r in h_rows])
        n = len(h_rows)
        mean_raw = float(np.mean(raw))
        mean_cadj = float(np.mean(cadj))
        median_cadj = float(np.median(cadj))
        pct_pos = 100.0 * float(np.mean(cadj > 0))
        p5 = float(np.percentile(cadj, 5))
        p25 = float(np.percentile(cadj, 25))
        p75 = float(np.percentile(cadj, 75))
        p95 = float(np.percentile(cadj, 95))

        summary[h] = {
            "horizon_sec": h,
            "n_entries": n,
            "mean_raw_return": round(mean_raw, 6),
            "mean_cost_adj_return": round(mean_cadj, 6),
            "median_cost_adj_return": round(median_cadj, 6),
            "pct_positive": round(pct_pos, 2),
            "p5": round(p5, 6),
            "p25": round(p25, 6),
            "p75": round(p75, 6),
            "p95": round(p95, 6),
        }

        print(f"  t+{h:>3}s {n:>8d} {mean_raw:>10.5f} {mean_cadj:>10.5f} {pct_pos:>7.1f}% {p25:>8.5f} {p75:>8.5f}")
        table_lines.append(summary[h])

        # K4a
        if h == 10 and mean_cadj <= 0:
            print(f"\n  HARD STOP K4a: mean cost-adjusted return at t+10s = {mean_cadj:.6f} <= 0")
            write_json_atomic({"status": "ESCALATION_K4a", "horizon_summary": list(summary.values())},
                              RESULTS_DIR / "horizon_summary.json")
            sys.exit(1)

    write_json_atomic({"horizons": list(summary.values())}, RESULTS_DIR / "horizon_summary.json")
    print("  K4 PASS")
    return summary


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation."""
    from scipy.stats import spearmanr
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 10:
        return float("nan")
    r, _ = spearmanr(x[mask], y[mask])
    return float(r)


def run_k5(rows: list[dict]) -> dict:
    """K5: Feature stratification by quintiles at t+10s."""
    print("\n[K5] Feature stratification...")

    t10_rows = [r for r in rows if r["horizon_sec"] == 10]
    features = [
        ("sell_ratio", "sell_ratio"),
        ("E_margin", "E_margin"),
        ("e_peak_ratio", "e_peak_ratio"),
    ]

    strat_results = {}
    for feat_key, feat_label in features:
        vals = np.array([r[feat_key] for r in t10_rows if r[feat_key] is not None], dtype=np.float64)
        cadj = np.array([r["cost_adj_return"] for r in t10_rows if r[feat_key] is not None])
        all_cadj = np.array([r["cost_adj_return"] for r in t10_rows])

        rho = spearman_rho(vals, cadj)
        print(f"  {feat_label}: Spearman rho={rho:.4f}, n={len(vals)}")

        quintile_edges = np.percentile(vals, [0, 20, 40, 60, 80, 100])
        quintiles = []
        for q in range(5):
            lo = quintile_edges[q]
            hi = quintile_edges[q + 1]
            if q == 4:
                mask = (vals >= lo) & (vals <= hi)
            else:
                mask = (vals >= lo) & (vals < hi)
            q_cadj = cadj[mask]
            quintiles.append({
                "quintile": q + 1,
                "lo": round(float(lo), 6),
                "hi": round(float(hi), 6),
                "n_entries": int(mask.sum()),
                "mean_cost_adj_return_t10s": round(float(np.mean(q_cadj)), 6) if len(q_cadj) > 0 else None,
            })

        strat_results[feat_key] = {
            "feature": feat_label,
            "spearman_rho": round(rho, 4),
            "n_entries": len(vals),
            "quintiles": quintiles,
        }

    write_json_atomic(strat_results, RESULTS_DIR / "stratification_summary.json")
    print("  K5 PASS")
    return strat_results


def run_k6(rows: list[dict], strat: dict, horizon_summary: dict) -> None:
    """K6: Charts."""
    print("\n[K6] Producing charts...")
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("  WARNING: plotly not available, skipping charts")
        return

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    h_list = sorted(horizon_summary.keys())

    # K6a: mean return by horizon
    mean_raw = [horizon_summary[h]["mean_raw_return"] for h in h_list]
    mean_cadj = [horizon_summary[h]["mean_cost_adj_return"] for h in h_list]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h_list, y=mean_raw, mode="lines+markers", name="Mean raw return"))
    fig.add_trace(go.Scatter(x=h_list, y=mean_cadj, mode="lines+markers", name="Mean cost-adj return"))
    fig.add_vline(x=10, line_dash="dash", line_color="gray", annotation_text="t+10s (primary)")
    fig.add_hline(y=0, line_dash="dash", line_color="red")
    fig.update_layout(title="Mean Return by Horizon", xaxis_title="Horizon (seconds)", yaxis_title="Return (fraction)")
    fig.write_html(str(CHARTS_DIR / "01_mean_return_by_horizon.html"))
    print(f"  Chart 1: {CHARTS_DIR / '01_mean_return_by_horizon.html'}")

    # K6b: t+10s distribution
    t10_cadj = [r["cost_adj_return"] for r in rows if r["horizon_sec"] == 10]
    arr10 = np.array(t10_cadj)
    clipped = arr10[(arr10 >= -0.05) & (arr10 <= 0.05)]
    fig = go.Figure(go.Histogram(x=clipped, nbinsx=100, name="Cost-adj return"))
    fig.add_vline(x=float(np.mean(arr10)), line_dash="dash", annotation_text=f"mean={np.mean(arr10):.5f}")
    fig.add_vline(x=float(np.median(arr10)), line_dash="dot", annotation_text=f"median={np.median(arr10):.5f}")
    fig.update_layout(title="Cost-Adjusted Return Distribution at t+10s", xaxis_title="Return (clipped -0.05..0.05)")
    fig.write_html(str(CHARTS_DIR / "02_return_distribution_t10s.html"))
    print(f"  Chart 2: {CHARTS_DIR / '02_return_distribution_t10s.html'}")

    # K6c: t+30s distribution
    t30_cadj = [r["cost_adj_return"] for r in rows if r["horizon_sec"] == 30]
    arr30 = np.array(t30_cadj)
    clipped30 = arr30[(arr30 >= -0.05) & (arr30 <= 0.05)]
    fig = go.Figure(go.Histogram(x=clipped30, nbinsx=100, name="Cost-adj return"))
    fig.add_vline(x=float(np.mean(arr30)), line_dash="dash", annotation_text=f"mean={np.mean(arr30):.5f}")
    fig.add_vline(x=float(np.median(arr30)), line_dash="dot", annotation_text=f"median={np.median(arr30):.5f}")
    fig.update_layout(title="Cost-Adjusted Return Distribution at t+30s", xaxis_title="Return (clipped -0.05..0.05)")
    fig.write_html(str(CHARTS_DIR / "03_return_distribution_t30s.html"))
    print(f"  Chart 3: {CHARTS_DIR / '03_return_distribution_t30s.html'}")

    # K6d: pct positive by horizon
    pct_pos = [horizon_summary[h]["pct_positive"] for h in h_list]
    fig = go.Figure(go.Bar(x=[f"t+{h}s" for h in h_list], y=pct_pos))
    fig.add_hline(y=50, line_dash="dash", line_color="red", annotation_text="50%")
    fig.update_layout(title="% Entries with Cost-Adj Return > 0 by Horizon", yaxis_title="% Positive")
    fig.write_html(str(CHARTS_DIR / "04_pct_positive_by_horizon.html"))
    print(f"  Chart 4: {CHARTS_DIR / '04_pct_positive_by_horizon.html'}")

    # K6e-g: quintile returns
    chart_map = {
        "sell_ratio": ("05_sell_ratio_quintile_returns.html", "sell_ratio Quintile Returns (t+10s)", "sell_ratio"),
        "E_margin": ("06_e_margin_quintile_returns.html", "E_margin Quintile Returns (t+10s)", "E_margin"),
        "e_peak_ratio": ("07_e_peak_ratio_quintile_returns.html", "e_peak_ratio Quintile Returns (t+10s)", "e_peak_ratio"),
    }
    for feat_key, (fname, title, xlabel) in chart_map.items():
        if feat_key not in strat:
            continue
        quints = strat[feat_key]["quintiles"]
        labels = [f"Q{q['quintile']}\n[{q['lo']:.3f},{q['hi']:.3f}]" for q in quints]
        vals_q = [q["mean_cost_adj_return_t10s"] or 0.0 for q in quints]
        rho = strat[feat_key]["spearman_rho"]
        fig = go.Figure(go.Bar(x=labels, y=vals_q))
        fig.add_hline(y=0, line_dash="dash", line_color="red")
        fig.update_layout(title=f"{title} (Spearman rho={rho:.4f})", yaxis_title="Mean cost-adj return")
        fig.write_html(str(CHARTS_DIR / fname))
        print(f"  Chart: {CHARTS_DIR / fname}")

    print("  K6 PASS")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    args_cli = parser.parse_args()

    LOG_DIR.mkdir(exist_ok=True)
    ts_str = time.strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(
        level=logging.WARNING,
        handlers=[logging.FileHandler(LOG_DIR / f"phase_k_{ts_str}.log")],
    )

    print("Phase K -- Entry Edge Validation")
    print(f"Trades file: {TRADES_PATH}")
    if not TRADES_PATH.exists():
        print(f"ERROR: Trades file not found: {TRADES_PATH}")
        sys.exit(1)

    with open(TRADES_PATH) as f:
        trades = json.load(f)

    # K1
    trades = run_k1(trades)

    # K2
    fwd_results = run_k2(trades, args_cli.workers)

    # K3
    rows = run_k3(trades, fwd_results)

    # K4
    horizon_summary = run_k4(rows)

    # K5
    strat = run_k5(rows)

    # K6
    run_k6(rows, strat, horizon_summary)

    # Final report
    print("\n" + "=" * 60)
    print("Phase K -- Summary")
    print("=" * 60)
    print(f"\nHorizon summary (n={len([r for r in rows if r['horizon_sec']==10])} entries at t+10s):")
    h_header = f"  {'horizon':>8} {'n':>8} {'mean_raw':>10} {'mean_cadj':>10} {'pct_pos':>8} {'p25':>8} {'p75':>8}"
    print(h_header)
    print("  " + "-" * (len(h_header) - 2))
    for h in HORIZONS:
        if h not in horizon_summary:
            continue
        s = horizon_summary[h]
        print(f"  t+{h:>3}s {s['n_entries']:>8d} {s['mean_raw_return']:>10.5f} "
              f"{s['mean_cost_adj_return']:>10.5f} {s['pct_positive']:>7.1f}% "
              f"{s['p25']:>8.5f} {s['p75']:>8.5f}")

    print(f"\nt+5s bias note: mean raw return at t+5s = "
          f"{horizon_summary.get(5, {}).get('mean_raw_return', float('nan')):.5f}. "
          f"Expected artifact of Gate 3 (requires delta_mid_5s > 0 before entry fires).")

    print("\nStratification (Spearman rho, t+10s cost-adj return):")
    for feat_key, v in strat.items():
        print(f"  {v['feature']:>20s}: rho={v['spearman_rho']:>7.4f}, n={v['n_entries']}")

    print("\nEscalation criteria:")
    n_entries = len(trades)
    spread_nulls = sum(1 for t in trades if t.get("spread_pct_at_entry") is None)
    t10_nulls = sum(1 for r in fwd_results if r is None or r["horizons"].get(10) is None)
    mean_cadj_10 = horizon_summary.get(10, {}).get("mean_cost_adj_return", float("nan"))
    checks = [
        ("Entry count >= 150,000", n_entries, n_entries >= 150_000),
        ("spread_pct null rate <= 5%", f"{100*spread_nulls/n_entries:.2f}%", spread_nulls/n_entries <= 0.05),
        ("t+10s null rate <= 10%", f"{100*t10_nulls/n_entries:.2f}%", t10_nulls/n_entries <= 0.10),
        ("Mean cost-adj return t+10s > 0", f"{mean_cadj_10:.6f}", mean_cadj_10 > 0),
    ]
    for name, val, passed in checks:
        print(f"  {'PASS' if passed else 'FAIL'} | {name}: {val}")

    print("\nOutput files:")
    files = [
        RESULTS_DIR / "forward_returns.parquet",
        RESULTS_DIR / "horizon_summary.json",
        RESULTS_DIR / "stratification_summary.json",
        CHARTS_DIR / "01_mean_return_by_horizon.html",
        CHARTS_DIR / "02_return_distribution_t10s.html",
        CHARTS_DIR / "03_return_distribution_t30s.html",
        CHARTS_DIR / "04_pct_positive_by_horizon.html",
        CHARTS_DIR / "05_sell_ratio_quintile_returns.html",
        CHARTS_DIR / "06_e_margin_quintile_returns.html",
        CHARTS_DIR / "07_e_peak_ratio_quintile_returns.html",
    ]
    for f2 in files:
        status = "OK" if f2.exists() else "MISSING"
        print(f"  [{status}] {f2}")

    print("\nPhase K complete.")


if __name__ == "__main__":
    main()
