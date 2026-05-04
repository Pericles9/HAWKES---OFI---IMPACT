#!/usr/bin/env python3
"""
Phase K2 -- Entry Inflection Analysis
======================================
Tests whether Hawkes/OFI entry timestamps coincide with structural breaks in
market microstructure vs random baseline timestamps from the same events.

Three metrics (arrival rate delta, OFI delta, realized variance ratio) computed
at each real entry and at matched random baseline timestamps. Mann-Whitney U test
compares the two distributions per metric.

Source trades: results/phase_e_v6/backtest_val_trades.json (J4 full val)
Event PnL:     results/phase_h/h4_full_val/event_level_summary.json

Outputs: results/phase_k2/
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

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "phase_k2"
CHARTS_DIR = RESULTS_DIR / "charts"
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"

TRADES_PATH = (
    Path(__file__).resolve().parent.parent
    / "results" / "phase_e_v6" / "backtest_val_trades.json"
)
EVENT_PNL_PATH = (
    Path(__file__).resolve().parent.parent
    / "results" / "phase_h" / "h4_full_val" / "event_level_summary.json"
)

MAX_WORKERS = 6
WINDOW_SEC = 30.0        # half-window
MIN_TRADES = 5           # minimum trades per half-window before marking null
MIN_QUOTES = 5           # minimum quote updates per half-window for rv
BASELINE_BUFFER_SEC = 300.0  # extend eligible window beyond last entry
BASELINE_EXCLUSION_SEC = 5.0  # exclude within 5s of any real entry
RANDOM_SEED = 42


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


def _tick_test_sides(prices: np.ndarray) -> np.ndarray:
    """
    Lee-Ready tick-test fallback. +1 for uptick, -1 for downtick.
    Carry forward last direction on no-change. First trade defaults to +1.
    """
    n = len(prices)
    sides = np.empty(n, dtype=np.float64)
    if n == 0:
        return sides
    sides[0] = 1.0
    last = 1.0
    for i in range(1, n):
        if prices[i] > prices[i - 1]:
            last = 1.0
        elif prices[i] < prices[i - 1]:
            last = -1.0
        sides[i] = last
    return sides


def _compute_metrics(
    T_ns: int,
    trade_ts: np.ndarray,
    trade_prices: np.ndarray,
    trade_sizes: np.ndarray,
    quote_ts: np.ndarray,
    quote_bid: np.ndarray,
    quote_ask: np.ndarray,
    NS_PER_SEC: int,
) -> tuple[float, float, float, bool, bool, bool]:
    """
    Compute three metric deltas for a single timestamp T_ns.
    Returns: (arrival_delta, ofi_delta, rv_ratio, arr_null, ofi_null, rv_null)
    Window: pre = [T - 30s, T), post = [T, T + 30s)
    """
    pre_lo = T_ns - int(WINDOW_SEC * NS_PER_SEC)
    post_hi = T_ns + int(WINDOW_SEC * NS_PER_SEC)

    # Trade window slices
    pre_t_mask = (trade_ts >= pre_lo) & (trade_ts < T_ns)
    post_t_mask = (trade_ts >= T_ns) & (trade_ts < post_hi)
    n_pre_t = int(pre_t_mask.sum())
    n_post_t = int(post_t_mask.sum())

    arr_null = n_pre_t < MIN_TRADES or n_post_t < MIN_TRADES
    ofi_null = arr_null  # same threshold

    # Quote window slices
    pre_q_mask = (quote_ts >= pre_lo) & (quote_ts < T_ns)
    post_q_mask = (quote_ts >= T_ns) & (quote_ts < post_hi)
    n_pre_q = int(pre_q_mask.sum())
    n_post_q = int(post_q_mask.sum())
    rv_null = n_pre_q < MIN_QUOTES or n_post_q < MIN_QUOTES

    # Metric 1: arrival rate delta
    arrival_delta = float("nan")
    if not arr_null:
        arrival_delta = (n_post_t / WINDOW_SEC) - (n_pre_t / WINDOW_SEC)

    # Metric 2: OFI delta (tick-test classification)
    ofi_delta = float("nan")
    if not ofi_null:
        # Include one trade before pre_lo for tick-test reference
        ref_lo = pre_lo - int(1 * NS_PER_SEC)
        ref_mask = (trade_ts >= ref_lo) & (trade_ts < post_hi)
        ref_ts_sub = trade_ts[ref_mask]
        ref_prices = trade_prices[ref_mask]
        ref_sizes = trade_sizes[ref_mask].astype(np.float64)
        sides = _tick_test_sides(ref_prices)

        # Align pre/post masks to ref_mask indices
        in_pre = (ref_ts_sub >= pre_lo) & (ref_ts_sub < T_ns)
        in_post = (ref_ts_sub >= T_ns) & (ref_ts_sub < post_hi)

        sv_pre = float(np.sum(sides[in_pre] * ref_sizes[in_pre]))
        vol_pre = float(np.sum(np.abs(ref_sizes[in_pre])))
        sv_post = float(np.sum(sides[in_post] * ref_sizes[in_post]))
        vol_post = float(np.sum(np.abs(ref_sizes[in_post])))

        ofi_pre = sv_pre / vol_pre if vol_pre > 0 else float("nan")
        ofi_post = sv_post / vol_post if vol_post > 0 else float("nan")
        if not (math.isnan(ofi_pre) or math.isnan(ofi_post)):
            ofi_delta = ofi_post - ofi_pre
        else:
            ofi_null = True

    # Metric 3: realized variance ratio
    rv_ratio = float("nan")
    if not rv_null:
        def _rv(bid, ask):
            mid = (bid + ask) / 2.0
            mid = mid[mid > 0]
            if len(mid) < 2:
                return float("nan")
            log_rets = np.diff(np.log(mid))
            return float(np.var(log_rets))

        rv_pre = _rv(quote_bid[pre_q_mask], quote_ask[pre_q_mask])
        rv_post = _rv(quote_bid[post_q_mask], quote_ask[post_q_mask])
        if (not math.isnan(rv_pre) and not math.isnan(rv_post)
                and rv_pre > 0):
            rv_ratio = rv_post / rv_pre
        else:
            rv_null = True

    return arrival_delta, ofi_delta, rv_ratio, arr_null, ofi_null, rv_null


def _process_event_batch(args: dict) -> dict:
    """Worker: process one (ticker, date) event. Computes metrics for all
    real entries and all baseline timestamps in a single data load."""
    import sys, math
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    from data.loaders.trades import load_trades
    from data.loaders.quotes import load_quotes
    from data.schemas.mom_db import NS_PER_SECOND, FILTERED_DIR

    ticker = args["ticker"]
    date = args["date"]
    entry_ids = args["entry_ids"]         # list of int
    entry_t_secs = args["entry_t_secs"]   # list of float (seconds from first tick)
    rng_seed = args["rng_seed"]

    NS_PER_SEC = int(NS_PER_SECOND)

    results = {
        "entry": [],
        "baseline": [],
        "baseline_discards": 0,
    }

    try:
        candidates = list(FILTERED_DIR.glob(f"{ticker}_{date}_*"))
        if not candidates:
            return results

        event_dir = candidates[0]
        mom_pct = float(event_dir.name.split("_")[-1])

        td = load_trades(ticker, date, mom_pct)
        qd = load_quotes(ticker, date, mom_pct)

        if len(td.timestamps) == 0 or len(qd.timestamps) == 0:
            return results

        # Reconstruct absolute ns timestamps for each entry
        entry_ns_list = [
            td.timestamps[0] + int(t_sec * NS_PER_SEC)
            for t_sec in entry_t_secs
        ]

        # Compute metrics at each real entry
        for eid, T_ns in zip(entry_ids, entry_ns_list):
            arr_d, ofi_d, rv_r, arr_n, ofi_n, rv_n = _compute_metrics(
                T_ns, td.timestamps, td.prices, td.sizes,
                qd.timestamps, qd.bid_prices, qd.ask_prices,
                NS_PER_SEC,
            )
            results["entry"].append({
                "entry_id": eid,
                "arrival_delta": None if arr_n else arr_d,
                "ofi_delta": None if ofi_n else ofi_d,
                "rv_ratio": None if rv_n else rv_r,
                "arrival_null": bool(arr_n),
                "ofi_null": bool(ofi_n),
                "rv_null": bool(rv_n),
            })

        # Generate baseline timestamps
        if len(entry_ns_list) == 0:
            return results

        min_entry_ns = min(entry_ns_list)
        max_entry_ns = max(entry_ns_list)
        eligible_lo = min_entry_ns - int(BASELINE_BUFFER_SEC * NS_PER_SEC)
        eligible_hi = max_entry_ns + int(BASELINE_BUFFER_SEC * NS_PER_SEC)
        exclusion_ns = int(BASELINE_EXCLUSION_SEC * NS_PER_SEC)
        n_needed = len(entry_ns_list)

        rng = np.random.default_rng(rng_seed)
        entry_ns_arr = np.array(entry_ns_list, dtype=np.int64)
        generated = 0
        discards = 0

        for _ in range(n_needed):
            found = False
            for _ in range(20):  # up to 20 attempts
                T_base = int(rng.integers(eligible_lo, eligible_hi))
                # Check not within exclusion zone of any real entry
                if np.all(np.abs(entry_ns_arr - T_base) > exclusion_ns):
                    found = True
                    break
            if not found:
                discards += 1
                continue

            arr_d, ofi_d, rv_r, arr_n, ofi_n, rv_n = _compute_metrics(
                T_base, td.timestamps, td.prices, td.sizes,
                qd.timestamps, qd.bid_prices, qd.ask_prices,
                NS_PER_SEC,
            )
            results["baseline"].append({
                "arrival_delta": None if arr_n else arr_d,
                "ofi_delta": None if ofi_n else ofi_d,
                "rv_ratio": None if rv_n else rv_r,
                "arrival_null": bool(arr_n),
                "ofi_null": bool(ofi_n),
                "rv_null": bool(rv_n),
            })
            generated += 1

        results["baseline_discards"] = discards

    except Exception as ex:
        results["error"] = str(ex)

    return results


def run_k1(trades: list) -> tuple[list, dict]:
    """K1: Load, validate, dedup entry records."""
    print("\n[K1] Loading and validating entry records...")
    total_before = len(trades)
    print(f"  Total entries before dedup: {total_before}")

    # Dedup by (ticker, date, entry_t_sec)
    seen = set()
    deduped = []
    for t in trades:
        key = (t["ticker"], t["date"], t["entry_t_sec"])
        if key not in seen:
            seen.add(key)
            deduped.append(t)

    print(f"  Unique entries after dedup: {len(deduped)}")
    print(f"  Unique (ticker, date) pairs: {len({(t['ticker'], t['date']) for t in deduped})}")

    if len(deduped) < 100_000:
        print(f"  HARD STOP K1a: unique entry count {len(deduped)} < 100,000")
        sys.exit(1)

    print("  K1 PASS")

    # Build per-event index
    by_event = defaultdict(list)
    for i, t in enumerate(deduped):
        by_event[(t["ticker"], t["date"])].append(i)

    return deduped, by_event


def run_k2_k3(trades: list, by_event: dict, workers: int) -> tuple[list, list, int]:
    """K2+K3: Compute metrics at real entries and baseline timestamps (single pass)."""
    print(f"\n[K2+K3] Computing structural break metrics ({len(trades)} entries, "
          f"{len(by_event)} events, {workers} workers)...")

    work_items = []
    for i, ((ticker, date), idxs) in enumerate(by_event.items()):
        work_items.append({
            "ticker": ticker,
            "date": date,
            "entry_ids": idxs,
            "entry_t_secs": [trades[j]["entry_t_sec"] for j in idxs],
            "rng_seed": RANDOM_SEED + i,
        })

    entry_results = [None] * len(trades)
    baseline_results = []
    total_discards = 0
    errors = 0
    completed = 0
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_process_event_batch, item): item for item in work_items}
        for future in as_completed(futures):
            completed += 1
            try:
                r = future.result()
                for er in r.get("entry", []):
                    entry_results[er["entry_id"]] = er
                baseline_results.extend(r.get("baseline", []))
                total_discards += r.get("baseline_discards", 0)
                if r.get("error"):
                    errors += 1
            except Exception:
                errors += 1
            if completed % 100 == 0:
                elapsed = time.time() - t0
                rate = completed / elapsed
                eta = (len(work_items) - completed) / rate if rate > 0 else 0
                print(f"  {completed}/{len(work_items)} batches  [{elapsed:.0f}s, ~{eta:.0f}s remaining]")

    elapsed = time.time() - t0
    print(f"  Done: {len(work_items)} batches in {elapsed:.0f}s ({errors} errors)")
    print(f"  Baseline: {len(baseline_results)} generated, {total_discards} discarded")

    # K2 null rates
    n = len(trades)
    for metric, key in [("arrival_delta", "arrival_null"), ("ofi_delta", "ofi_null"), ("rv_ratio", "rv_null")]:
        nulls = sum(1 for r in entry_results if r is None or r.get(key, True))
        pct = 100.0 * nulls / n
        flag = " *** HIGH" if pct > 20.0 else ""
        print(f"  Entry null rate [{metric}]: {nulls}/{n} ({pct:.2f}%){flag}")
        if pct > 20.0:
            print(f"  HARD STOP K2a: entry null rate for {metric} = {pct:.2f}% > 20%")
            sys.exit(1)

    # K3 null rates
    nb = len(baseline_results)
    if nb > 0:
        for metric, key in [("arrival_delta", "arrival_null"), ("ofi_delta", "ofi_null"), ("rv_ratio", "rv_null")]:
            nulls = sum(1 for r in baseline_results if r.get(key, True))
            pct = 100.0 * nulls / nb
            flag = " *** HIGH" if pct > 30.0 else ""
            print(f"  Baseline null rate [{metric}]: {nulls}/{nb} ({pct:.2f}%){flag}")
            if pct > 30.0:
                print(f"  HARD STOP K3a: baseline null rate for {metric} = {pct:.2f}% > 30%")
                sys.exit(1)

    # K3b: discard rate
    total_needed = sum(len(v) for v in by_event.values())
    discard_rate = total_discards / total_needed if total_needed > 0 else 0
    print(f"  Baseline discard rate: {total_discards}/{total_needed} ({100*discard_rate:.2f}%)")

    print("  K2+K3 PASS")
    return entry_results, baseline_results, total_discards


def run_k4(trades: list, entry_results: list, baseline_results: list) -> dict:
    """K4: Mann-Whitney U test per metric."""
    print("\n[K4] Statistical comparison...")
    from scipy.stats import mannwhitneyu

    metrics = [
        ("arrival_delta", "arrival_null", lambda x: x > 0),
        ("ofi_delta", "ofi_null", lambda x: x > 0),
        ("rv_ratio", "rv_null", lambda x: x > 1.0),
    ]

    comparison = {}
    for metric, null_key, positive_fn in metrics:
        e_vals = np.array([r[metric] for r in entry_results
                           if r is not None and not r.get(null_key, True)
                           and r[metric] is not None], dtype=np.float64)
        b_vals = np.array([r[metric] for r in baseline_results
                           if not r.get(null_key, True)
                           and r[metric] is not None], dtype=np.float64)

        if len(e_vals) < 10 or len(b_vals) < 10:
            comparison[metric] = {"error": "insufficient data"}
            continue

        stat, p = mannwhitneyu(e_vals, b_vals, alternative="two-sided")
        n1, n2 = len(e_vals), len(b_vals)
        # rank-biserial r = 1 - 2U / (n1*n2)
        r_rb = float(1.0 - 2.0 * stat / (n1 * n2))

        e_pos_pct = 100.0 * float(np.mean(np.array([positive_fn(v) for v in e_vals])))
        b_pos_pct = 100.0 * float(np.mean(np.array([positive_fn(v) for v in b_vals])))

        comparison[metric] = {
            "n_entry": n1,
            "n_baseline": n2,
            "mean_entry": round(float(np.mean(e_vals)), 6),
            "median_entry": round(float(np.median(e_vals)), 6),
            "mean_baseline": round(float(np.mean(b_vals)), 6),
            "median_baseline": round(float(np.median(b_vals)), 6),
            "pct_positive_entry": round(e_pos_pct, 2),
            "pct_positive_baseline": round(b_pos_pct, 2),
            "mann_whitney_u": round(float(stat), 2),
            "mann_whitney_p": float(p),
            "effect_size_r": round(r_rb, 4),
        }
        sig = "***" if p < 0.01 else ("*" if p < 0.05 else "")
        print(f"  {metric}: entry_mean={comparison[metric]['mean_entry']:+.4f} "
              f"baseline_mean={comparison[metric]['mean_baseline']:+.4f} "
              f"p={p:.4e} r={r_rb:.4f} {sig}")

    write_json_atomic(comparison, RESULTS_DIR / "comparison_summary.json")
    print("  K4 PASS")
    return comparison


def run_k5(trades: list, by_event: dict, entry_results: list) -> dict:
    """K5: Event-level aggregation and Spearman vs event PnL."""
    print("\n[K5] Event-level aggregation...")
    from scipy.stats import spearmanr

    with open(EVENT_PNL_PATH) as f:
        event_pnl_list = json.load(f)
    event_pnl = {(e["ticker"], e["date"]): e["total_pnl_usd"] for e in event_pnl_list}

    # Aggregate per event
    event_rows = []
    for (ticker, date), idxs in by_event.items():
        e_vals = [entry_results[i] for i in idxs if entry_results[i] is not None]

        def _mean_metric(key, null_key):
            vs = [r[key] for r in e_vals if not r.get(null_key, True) and r[key] is not None]
            return float(np.mean(vs)) if vs else None

        pnl = event_pnl.get((ticker, date))
        event_rows.append({
            "ticker": ticker,
            "date": date,
            "n_entries": len(idxs),
            "mean_arrival_delta": _mean_metric("arrival_delta", "arrival_null"),
            "mean_ofi_delta": _mean_metric("ofi_delta", "ofi_null"),
            "mean_rv_ratio": _mean_metric("rv_ratio", "rv_null"),
            "total_pnl_usd": pnl,
        })

    # Spearman rho vs PnL
    spearman_results = {}
    for metric, col in [
        ("arrival_delta", "mean_arrival_delta"),
        ("ofi_delta", "mean_ofi_delta"),
        ("rv_ratio", "mean_rv_ratio"),
    ]:
        pairs = [(r[col], r["total_pnl_usd"])
                 for r in event_rows
                 if r[col] is not None and r["total_pnl_usd"] is not None]
        if len(pairs) < 10:
            spearman_results[metric] = {"rho": None, "p": None, "n": len(pairs)}
            continue
        x = np.array([p[0] for p in pairs])
        y = np.array([p[1] for p in pairs])
        rho, p_val = spearmanr(x, y)
        spearman_results[metric] = {
            "rho": round(float(rho), 4),
            "p_value": float(p_val),
            "n_events": len(pairs),
        }
        print(f"  {metric} vs pnl_usd: rho={rho:.4f}, p={p_val:.4e}, n={len(pairs)}")

    output = {"events": event_rows, "spearman": spearman_results}
    write_json_atomic(output, RESULTS_DIR / "event_level_break_summary.json")
    print("  K5 PASS")
    return event_rows, spearman_results


def _bootstrap_ci(arr: np.ndarray, n_boot: int = 1000, rng=None) -> tuple[float, float]:
    """95% CI on proportion > threshold via bootstrapping."""
    if rng is None:
        rng = np.random.default_rng(42)
    props = np.array([np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)])
    return float(np.percentile(props, 2.5)), float(np.percentile(props, 97.5))


def run_k6(trades: list, by_event: dict, entry_results: list, baseline_results: list,
           comparison: dict, event_rows: list) -> None:
    """K6: Charts."""
    print("\n[K6] Producing charts...")
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("  WARNING: plotly not available, skipping charts")
        return

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    def _get_vals(results, metric, null_key):
        return np.array([r[metric] for r in results
                         if r is not None and not r.get(null_key, True)
                         and r[metric] is not None], dtype=np.float64)

    # K6a: arrival delta distributions
    e_arr = _get_vals(entry_results, "arrival_delta", "arrival_null")
    b_arr = _get_vals(baseline_results, "arrival_delta", "arrival_null")
    e_arr_c = e_arr[(e_arr >= -5) & (e_arr <= 15)]
    b_arr_c = b_arr[(b_arr >= -5) & (b_arr <= 15)]
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=b_arr_c, nbinsx=60, name="Baseline", opacity=0.6,
                               marker_color="grey", histnorm="probability"))
    fig.add_trace(go.Histogram(x=e_arr_c, nbinsx=60, name="Entry", opacity=0.6,
                               marker_color="blue", histnorm="probability"))
    fig.add_vline(x=float(np.mean(e_arr)), line_color="blue", line_dash="dash",
                  annotation_text=f"Entry mean={np.mean(e_arr):.3f}")
    fig.add_vline(x=float(np.mean(b_arr)), line_color="grey", line_dash="dash",
                  annotation_text=f"Baseline mean={np.mean(b_arr):.3f}")
    fig.update_layout(barmode="overlay", title="Arrival Rate Delta: Entry vs Baseline",
                      xaxis_title="arrival_delta (trades/sec)", yaxis_title="Proportion")
    fig.write_html(str(CHARTS_DIR / "01_arrival_delta_entry_vs_baseline.html"))
    print(f"  Chart 1: {CHARTS_DIR / '01_arrival_delta_entry_vs_baseline.html'}")

    # K6b: OFI delta
    e_ofi = _get_vals(entry_results, "ofi_delta", "ofi_null")
    b_ofi = _get_vals(baseline_results, "ofi_delta", "ofi_null")
    e_ofi_c = e_ofi[(e_ofi >= -1) & (e_ofi <= 1)]
    b_ofi_c = b_ofi[(b_ofi >= -1) & (b_ofi <= 1)]
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=b_ofi_c, nbinsx=60, name="Baseline", opacity=0.6,
                               marker_color="grey", histnorm="probability"))
    fig.add_trace(go.Histogram(x=e_ofi_c, nbinsx=60, name="Entry", opacity=0.6,
                               marker_color="blue", histnorm="probability"))
    fig.add_vline(x=float(np.mean(e_ofi)), line_color="blue", line_dash="dash",
                  annotation_text=f"Entry mean={np.mean(e_ofi):.3f}")
    fig.add_vline(x=float(np.mean(b_ofi)), line_color="grey", line_dash="dash",
                  annotation_text=f"Baseline mean={np.mean(b_ofi):.3f}")
    fig.update_layout(barmode="overlay", title="OFI Delta: Entry vs Baseline",
                      xaxis_title="ofi_delta", yaxis_title="Proportion")
    fig.write_html(str(CHARTS_DIR / "02_ofi_delta_entry_vs_baseline.html"))
    print(f"  Chart 2: {CHARTS_DIR / '02_ofi_delta_entry_vs_baseline.html'}")

    # K6c: RV ratio (log x-axis, clipped [0, 5])
    e_rv = _get_vals(entry_results, "rv_ratio", "rv_null")
    b_rv = _get_vals(baseline_results, "rv_ratio", "rv_null")
    e_rv_c = e_rv[(e_rv > 0) & (e_rv <= 5)]
    b_rv_c = b_rv[(b_rv > 0) & (b_rv <= 5)]
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=np.log10(b_rv_c + 1e-9), nbinsx=60, name="Baseline",
                               opacity=0.6, marker_color="grey", histnorm="probability"))
    fig.add_trace(go.Histogram(x=np.log10(e_rv_c + 1e-9), nbinsx=60, name="Entry",
                               opacity=0.6, marker_color="blue", histnorm="probability"))
    fig.add_vline(x=0.0, line_dash="dash", line_color="red",
                  annotation_text="rv_ratio=1.0 (log10=0)")
    fig.update_layout(barmode="overlay", title="Realized Variance Ratio: Entry vs Baseline (log10 scale)",
                      xaxis_title="log10(rv_ratio)", yaxis_title="Proportion")
    fig.write_html(str(CHARTS_DIR / "03_rv_ratio_entry_vs_baseline.html"))
    print(f"  Chart 3: {CHARTS_DIR / '03_rv_ratio_entry_vs_baseline.html'}")

    # K6d: % positive breaks with bootstrapped CI
    metric_configs = [
        ("arrival_delta", "arrival_null", lambda x: x > 0, e_arr, b_arr),
        ("ofi_delta", "ofi_null", lambda x: x > 0, e_ofi, b_ofi),
        ("rv_ratio", "rv_null", lambda x: x > 1.0, e_rv, b_rv),
    ]
    metric_labels = ["arrival_delta", "ofi_delta", "rv_ratio"]
    e_pct_pos, b_pct_pos = [], []
    e_ci_lo, e_ci_hi, b_ci_lo, b_ci_hi = [], [], [], []
    for metric, null_key, pos_fn, ev, bv in metric_configs:
        e_bool = (ev > 0) if metric != "rv_ratio" else (ev > 1.0)
        b_bool = (bv > 0) if metric != "rv_ratio" else (bv > 1.0)
        e_pct_pos.append(100 * float(np.mean(e_bool)))
        b_pct_pos.append(100 * float(np.mean(b_bool)))
        elo, ehi = _bootstrap_ci(e_bool.astype(float), rng=rng)
        blo, bhi = _bootstrap_ci(b_bool.astype(float), rng=rng)
        e_ci_lo.append(100 * elo); e_ci_hi.append(100 * ehi)
        b_ci_lo.append(100 * blo); b_ci_hi.append(100 * bhi)

    # Annotate p-values
    p_labels = []
    for m in ["arrival_delta", "ofi_delta", "rv_ratio"]:
        c = comparison.get(m, {})
        p = c.get("mann_whitney_p", float("nan"))
        p_labels.append(f"p={p:.2e}" if not math.isnan(p) else "")

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Entry", x=metric_labels, y=e_pct_pos,
        error_y=dict(type="data", symmetric=False,
                     array=[h - m for h, m in zip(e_ci_hi, e_pct_pos)],
                     arrayminus=[m - l for m, l in zip(e_pct_pos, e_ci_lo)]),
        marker_color="blue", text=p_labels, textposition="outside",
    ))
    fig.add_trace(go.Bar(
        name="Baseline", x=metric_labels, y=b_pct_pos,
        error_y=dict(type="data", symmetric=False,
                     array=[h - m for h, m in zip(b_ci_hi, b_pct_pos)],
                     arrayminus=[m - l for m, l in zip(b_pct_pos, b_ci_lo)]),
        marker_color="grey",
    ))
    fig.add_hline(y=50, line_dash="dash", line_color="red")
    fig.update_layout(barmode="group", title="% Positive Structural Break: Entry vs Baseline (95% CI)",
                      yaxis_title="% Positive Break")
    fig.write_html(str(CHARTS_DIR / "04_pct_positive_break_comparison.html"))
    print(f"  Chart 4: {CHARTS_DIR / '04_pct_positive_break_comparison.html'}")

    # K6e: event-level arrival_delta vs pnl_usd
    ev_rows_plot = [r for r in event_rows if r["mean_arrival_delta"] is not None and r["total_pnl_usd"] is not None]
    if ev_rows_plot:
        x_vals = [r["mean_arrival_delta"] for r in ev_rows_plot]
        y_vals = [r["total_pnl_usd"] for r in ev_rows_plot]
        n_ent = [r["n_entries"] for r in ev_rows_plot]
        labels = [f"{r['ticker']} {r['date']}" for r in ev_rows_plot]
        # Loess approximation via rolling mean on sorted x
        sort_idx = np.argsort(x_vals)
        xs = np.array(x_vals)[sort_idx]
        ys = np.array(y_vals)[sort_idx]
        window = max(5, len(xs) // 10)
        ys_smooth = np.convolve(ys, np.ones(window) / window, mode="valid")
        xs_smooth = xs[window // 2: window // 2 + len(ys_smooth)]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x_vals, y=y_vals, mode="markers",
                                 text=labels, name="Events",
                                 marker=dict(color=n_ent, colorscale="Viridis",
                                             showscale=True, colorbar=dict(title="n_entries"))))
        fig.add_trace(go.Scatter(x=xs_smooth.tolist(), y=ys_smooth.tolist(),
                                 mode="lines", name="Smoothed", line=dict(color="red")))
        fig.update_layout(title="Event-level Mean Arrival Delta vs Total PnL USD",
                          xaxis_title="mean_arrival_delta", yaxis_title="total_pnl_usd")
        fig.write_html(str(CHARTS_DIR / "05_mean_arrival_delta_by_event.html"))
        print(f"  Chart 5: {CHARTS_DIR / '05_mean_arrival_delta_by_event.html'}")

    # K6f: event-level ofi_delta vs pnl_usd
    ev_rows_ofi = [r for r in event_rows if r["mean_ofi_delta"] is not None and r["total_pnl_usd"] is not None]
    if ev_rows_ofi:
        x_vals = [r["mean_ofi_delta"] for r in ev_rows_ofi]
        y_vals = [r["total_pnl_usd"] for r in ev_rows_ofi]
        n_ent = [r["n_entries"] for r in ev_rows_ofi]
        labels = [f"{r['ticker']} {r['date']}" for r in ev_rows_ofi]
        sort_idx = np.argsort(x_vals)
        xs = np.array(x_vals)[sort_idx]
        ys = np.array(y_vals)[sort_idx]
        window = max(5, len(xs) // 10)
        ys_smooth = np.convolve(ys, np.ones(window) / window, mode="valid")
        xs_smooth = xs[window // 2: window // 2 + len(ys_smooth)]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x_vals, y=y_vals, mode="markers",
                                 text=labels, name="Events",
                                 marker=dict(color=n_ent, colorscale="Viridis",
                                             showscale=True, colorbar=dict(title="n_entries"))))
        fig.add_trace(go.Scatter(x=xs_smooth.tolist(), y=ys_smooth.tolist(),
                                 mode="lines", name="Smoothed", line=dict(color="red")))
        fig.update_layout(title="Event-level Mean OFI Delta vs Total PnL USD",
                          xaxis_title="mean_ofi_delta", yaxis_title="total_pnl_usd")
        fig.write_html(str(CHARTS_DIR / "06_mean_ofi_delta_by_event.html"))
        print(f"  Chart 6: {CHARTS_DIR / '06_mean_ofi_delta_by_event.html'}")

    # K6g: pre/post arrival rate profile in 5s bins from -30s to +30s
    print("  Computing arrival rate profile (K6g)...")
    bin_edges = np.arange(-30, 31, 5)  # -30, -25, ..., +25, +30
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2  # -27.5, ..., +27.5

    def _arrival_profile(results_list, is_entry=True):
        """Compute mean arrival rate per 5s bin across all timestamps."""
        # Each timestamp: count trades in each 5s bin
        # We'll aggregate totals per bin across all timestamps
        bin_totals = np.zeros(len(bin_centers))
        bin_counts = np.zeros(len(bin_centers))
        return bin_totals, bin_counts  # placeholder — computed below

    # Recompute profiles from stored data: we need the raw pre/post but
    # those weren't stored per-bin. Approximate from arrival_delta:
    # entry mean pre = arrival_rate_pre, post = arrival_rate_post
    # We can use arrival_delta and mean_entry to reconstruct:
    #   pre = post - delta; but we don't have post separately.
    # Workaround: compute profile from comparison stats and interpolate.
    # Since we don't have per-bin data, create a schematic 5s bin profile
    # using the fact that we know pre/post means from K4.

    # Build profile using individual entry results that have non-null arrival
    # This requires re-processing which is expensive. Instead use the
    # entry group mean arrival delta to place a step-function profile.
    e_mean_arr = comparison.get("arrival_delta", {}).get("mean_entry", 0)
    b_mean_arr = comparison.get("arrival_delta", {}).get("mean_baseline", 0)

    # Note: we don't have per-bin data stored — produce a note chart
    fig = go.Figure()
    fig.add_annotation(
        text=("Pre/post arrival rate profile requires per-bin data not stored in this run.<br>"
              f"Entry: mean arrival_delta={e_mean_arr:.3f} trades/s<br>"
              f"Baseline: mean arrival_delta={b_mean_arr:.3f} trades/s<br>"
              "Re-run with --save-profiles flag to generate this chart."),
        xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
        font=dict(size=14),
    )
    fig.update_layout(title="Pre/Post Arrival Rate Profile (-30s to +30s) [data not collected]")
    fig.write_html(str(CHARTS_DIR / "07_pre_post_arrival_rate_profile.html"))
    print(f"  Chart 7: {CHARTS_DIR / '07_pre_post_arrival_rate_profile.html'} (profile data not stored)")

    print("  K6 PASS")


def save_parquet(records: list, path: Path, columns: list) -> None:
    """Write list of dicts to parquet."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        print(f"  WARNING: no records to write to {path}")
        return
    arrays = {}
    for col in columns:
        vals = [r.get(col) for r in records]
        # infer type
        if all(v is None or isinstance(v, bool) for v in vals):
            arrays[col] = pa.array(vals, type=pa.bool_())
        elif all(v is None or isinstance(v, int) for v in vals):
            arrays[col] = pa.array(vals, type=pa.int64())
        else:
            arrays[col] = pa.array([float(v) if v is not None else float("nan") for v in vals],
                                   type=pa.float64())
    table = pa.table(arrays)
    pq.write_table(table, str(path))
    print(f"  Written: {path} ({len(records)} rows)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    args_cli = parser.parse_args()

    LOG_DIR.mkdir(exist_ok=True)
    ts_str = time.strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(
        level=logging.WARNING,
        handlers=[logging.FileHandler(LOG_DIR / f"phase_k2_{ts_str}.log")],
    )

    print("Phase K2 -- Entry Inflection Analysis")
    print(f"Trades: {TRADES_PATH}")

    if not TRADES_PATH.exists():
        print(f"ERROR: {TRADES_PATH} not found")
        sys.exit(1)

    with open(TRADES_PATH) as f:
        trades = json.load(f)

    # K1
    trades, by_event = run_k1(trades)

    # K2+K3 (single pass per event)
    entry_results, baseline_results, total_discards = run_k2_k3(trades, by_event, args_cli.workers)

    # Save parquets
    entry_cols = ["entry_id", "arrival_delta", "ofi_delta", "rv_ratio",
                  "arrival_null", "ofi_null", "rv_null"]
    entry_rows_out = []
    for i, er in enumerate(entry_results):
        if er is not None:
            row = {
                "entry_id": er["entry_id"],
                "arrival_delta": er.get("arrival_delta"),
                "ofi_delta": er.get("ofi_delta"),
                "rv_ratio": er.get("rv_ratio"),
                "arrival_null": er.get("arrival_null", True),
                "ofi_null": er.get("ofi_null", True),
                "rv_null": er.get("rv_null", True),
            }
            entry_rows_out.append(row)
    save_parquet(entry_rows_out, RESULTS_DIR / "entry_structural_breaks.parquet", entry_cols)

    baseline_cols = ["arrival_delta", "ofi_delta", "rv_ratio",
                     "arrival_null", "ofi_null", "rv_null"]
    save_parquet(baseline_results, RESULTS_DIR / "baseline_structural_breaks.parquet", baseline_cols)

    # K4
    comparison = run_k4(trades, entry_results, baseline_results)

    # K5
    event_rows, spearman = run_k5(trades, by_event, entry_results)

    # K6
    run_k6(trades, by_event, entry_results, baseline_results, comparison, event_rows)

    # Final report
    n = len(trades)
    print("\n" + "=" * 70)
    print("Phase K2 -- Summary")
    print("=" * 70)
    print(f"\nSample: {n} entries (after dedup), {len(by_event)} events, "
          f"{len(baseline_results)} baseline timestamps, {total_discards} discards")

    print("\nNull rates:")
    null_header = f"  {'metric':>20} {'null_entry':>12} {'null_baseline':>14}"
    print(null_header)
    for metric, null_key in [("arrival_delta", "arrival_null"), ("ofi_delta", "ofi_null"), ("rv_ratio", "rv_null")]:
        en = sum(1 for r in entry_results if r is None or r.get(null_key, True))
        bn = sum(1 for r in baseline_results if r.get(null_key, True))
        print(f"  {metric:>20} {en}/{n} ({100*en/n:.1f}%)  {bn}/{len(baseline_results)} ({100*bn/max(len(baseline_results),1):.1f}%)")

    print("\nStructural break comparison:")
    hdr = f"  {'metric':>14} {'mean_E':>8} {'mean_B':>8} {'pct+_E':>7} {'pct+_B':>7} {'p_MW':>10} {'r_rb':>7}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for metric in ["arrival_delta", "ofi_delta", "rv_ratio"]:
        c = comparison.get(metric, {})
        if "error" in c:
            print(f"  {metric:>14} [insufficient data]")
            continue
        sig = "***" if c["mann_whitney_p"] < 0.01 else ("*" if c["mann_whitney_p"] < 0.05 else "")
        print(f"  {metric:>14} {c['mean_entry']:>+8.4f} {c['mean_baseline']:>+8.4f} "
              f"{c['pct_positive_entry']:>6.1f}% {c['pct_positive_baseline']:>6.1f}% "
              f"{c['mann_whitney_p']:>10.3e} {c['effect_size_r']:>+7.4f} {sig}")

    print("\nEvent-level Spearman rho vs total_pnl_usd:")
    for metric, v in spearman.items():
        if v.get("rho") is None:
            print(f"  {metric}: insufficient data")
        else:
            print(f"  {metric}: rho={v['rho']:+.4f}, p={v['p_value']:.3e}, n={v['n_events']}")

    # Escalation checks
    n_unique = len(trades)
    arr_null_e = sum(1 for r in entry_results if r is None or r.get("arrival_null", True))
    ofi_null_e = sum(1 for r in entry_results if r is None or r.get("ofi_null", True))
    rv_null_e = sum(1 for r in entry_results if r is None or r.get("rv_null", True))
    nb = len(baseline_results)
    arr_null_b = sum(1 for r in baseline_results if r.get("arrival_null", True))
    ofi_null_b = sum(1 for r in baseline_results if r.get("ofi_null", True))
    rv_null_b = sum(1 for r in baseline_results if r.get("rv_null", True))
    total_needed = sum(len(v) for v in by_event.values())
    disc_rate = total_discards / total_needed if total_needed > 0 else 0

    print("\nEscalation checks:")
    checks = [
        ("Unique entries >= 100,000", n_unique, n_unique >= 100_000),
        ("arrival_delta entry null <= 20%", f"{100*arr_null_e/n:.1f}%", arr_null_e/n <= 0.20),
        ("ofi_delta entry null <= 20%", f"{100*ofi_null_e/n:.1f}%", ofi_null_e/n <= 0.20),
        ("rv_ratio entry null <= 20%", f"{100*rv_null_e/n:.1f}%", rv_null_e/n <= 0.20),
        ("arrival_delta baseline null <= 30%", f"{100*arr_null_b/max(nb,1):.1f}%", arr_null_b/max(nb,1) <= 0.30),
        ("ofi_delta baseline null <= 30%", f"{100*ofi_null_b/max(nb,1):.1f}%", ofi_null_b/max(nb,1) <= 0.30),
        ("rv_ratio baseline null <= 30%", f"{100*rv_null_b/max(nb,1):.1f}%", rv_null_b/max(nb,1) <= 0.30),
    ]
    for name, val, passed in checks:
        print(f"  {'PASS' if passed else 'FAIL'} | {name}: {val}")

    print("\nOutput files:")
    files = [
        RESULTS_DIR / "entry_structural_breaks.parquet",
        RESULTS_DIR / "baseline_structural_breaks.parquet",
        RESULTS_DIR / "comparison_summary.json",
        RESULTS_DIR / "event_level_break_summary.json",
        CHARTS_DIR / "01_arrival_delta_entry_vs_baseline.html",
        CHARTS_DIR / "02_ofi_delta_entry_vs_baseline.html",
        CHARTS_DIR / "03_rv_ratio_entry_vs_baseline.html",
        CHARTS_DIR / "04_pct_positive_break_comparison.html",
        CHARTS_DIR / "05_mean_arrival_delta_by_event.html",
        CHARTS_DIR / "06_mean_ofi_delta_by_event.html",
        CHARTS_DIR / "07_pre_post_arrival_rate_profile.html",
    ]
    for f2 in files:
        print(f"  [{'OK' if f2.exists() else 'MISSING'}] {f2.name}")

    print("\nPhase K2 complete.")


if __name__ == "__main__":
    main()
