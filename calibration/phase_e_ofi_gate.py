#!/usr/bin/env python3
"""
Phase E — OFI_norm Directional Gate Calibration
================================================
Replays EPG + Gate 3 on training events to collect OFI_norm at each
qualifying gate fire. Selects a single threshold for the directional gate.

Uses simple Hawkes replay (no online MLE refit) since the calibration
needs EPG timing + OFI_norm at gate fires, not precise per-event params.

Reads: training split only (date < val_split_start_date)
Writes: results/phase_e_ofi_gate/  and  config/ofi_gate_params.json
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.schemas.mom_db import FILTERED_DIR, CONFIG_DIR, NS_PER_SECOND
from data.loaders.trades import load_trades, list_events, _session_ns_bounds
from data.loaders.quotes import load_quotes
from core.hawkes.engine import hawkes_replay_fixed_beta
from core.ofi.trade_ofi import compute_trade_ofi
from core.events.event_anchor import EventAnchor
from core.events.participation_gate import ParticipationGate, GateState
from core.filters.setup_filter import run_setup_filter

# ── Constants ──────────────────────────────────────────────────────────
PHASE_NAME = "phase_e_ofi_gate_cal"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "phase_e_ofi_gate"
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"

DEFAULT_GATE3_K = 0.25
EPG_K = 5
EPG_TAU = 300.0
EPG_P = 0.65
EPG_WARMUP = 300.0
BETA_FIXED = 0.1

LN2 = math.log(2)


# ── Logging ────────────────────────────────────────────────────────────
def setup_logging() -> logging.Logger:
    LOG_DIR.mkdir(exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"{PHASE_NAME}_{timestamp}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | pid=%(process)d | %(message)s",
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(),
        ],
    )
    logger = logging.getLogger(PHASE_NAME)
    logger.info(f"Logging to {log_path}")
    return logger


log = setup_logging()


# ── Utility ────────────────────────────────────────────────────────────
def _find_mid_at_trades(trade_ts, quote_ts, bid, ask):
    n = len(trade_ts)
    mid = np.empty(n, dtype=np.float64)
    spread = np.empty(n, dtype=np.float64)
    q_idx = 0
    n_q = len(quote_ts)
    for i in range(n):
        while q_idx < n_q - 1 and quote_ts[q_idx + 1] <= trade_ts[i]:
            q_idx += 1
        mid[i] = (bid[q_idx] + ask[q_idx]) / 2.0
        spread[i] = ask[q_idx] - bid[q_idx]
    return mid, spread


def _compute_delta_mid(t_sec, mid, window_sec=5.0):
    n = len(t_sec)
    delta = np.full(n, np.nan, dtype=np.float64)
    j = 0
    for i in range(n):
        target = t_sec[i] - window_sec
        if target < t_sec[0]:
            continue
        while j < i - 1 and t_sec[j + 1] <= target:
            j += 1
        delta[i] = mid[i] - mid[j]
    return delta


# ── Worker: collect OFI_norm at gate fires ─────────────────────────────
def _process_event(args: dict) -> dict:
    """Replay EPG + Gate 3 for one event. Return OFI_norm values at gate fires.

    Uses simple Hawkes replay with median params (no MLE refit) for speed.
    """
    ticker = args["ticker"]
    date = args["date"]
    mom_pct = args["mom_pct"]
    fp = args["hawkes_params"]
    rho_E = args.get("rho_E", 0.99)
    q_bar_cfg = args["q_bar_cfg"]
    gate3_k = args.get("gate3_k", DEFAULT_GATE3_K)

    result = {
        "ticker": ticker, "date": date,
        "status": "success",
        "ofi_norm_at_fires": [],
        "n_gate_fires": 0,
        "n_trades": 0,
    }

    try:
        td = load_trades(ticker, date, mom_pct)
        if td is None or td.n_trades < 30:
            result["status"] = "skipped"
            result["reason"] = "insufficient trades"
            return result

        qd = load_quotes(ticker, date, mom_pct)
        if qd is None or qd.n_quotes < 10:
            result["status"] = "skipped"
            result["reason"] = "insufficient quotes"
            return result

        # Setup filter
        start_ns, end_ns = _session_ns_bounds(date)
        sf_result = run_setup_filter(
            timestamps=td.timestamps, prices=td.prices, sizes=td.sizes,
            session_start_ns=start_ns, session_end_ns=end_ns,
        )
        if not sf_result.passes:
            result["status"] = "skipped"
            result["reason"] = "setup_filter_fail"
            return result

        N = td.n_trades
        result["n_trades"] = N

        # OFI
        tier_qbar = q_bar_cfg.get("wide", {}).get("q_bar_fallback", 193.0)
        ofi_result = compute_trade_ofi(
            trade_timestamps=td.timestamps,
            trade_prices=td.prices,
            trade_sizes=td.sizes.astype(np.float64),
            quote_timestamps=qd.timestamps,
            quote_bid_prices=qd.bid_prices,
            quote_ask_prices=qd.ask_prices,
            quote_bid_sizes=qd.bid_sizes.astype(np.float64),
            quote_ask_sizes=qd.ask_sizes.astype(np.float64),
            window_sec=10.0,
            q_bar_fallback=tier_qbar,
        )
        sides = ofi_result.sides

        # Simple Hawkes replay with median params (no MLE refit)
        lam_buy_out = np.zeros(N, dtype=np.float64)
        lam_sell_out = np.zeros(N, dtype=np.float64)
        E_out = np.zeros(N, dtype=np.float64)
        Edot_out = np.zeros(N, dtype=np.float64)

        hawkes_replay_fixed_beta(
            td.t_sec, sides,
            fp["alpha_buy_self"], 0.0,
            fp["alpha_sell_self"], 0.0,
            fp["mu_buy"], fp["mu_sell"],
            fp["beta"], rho_E,
            lam_buy_out, lam_sell_out, E_out, Edot_out,
        )

        lambda_hat = lam_buy_out + lam_sell_out
        lambda_ref = fp["mu_buy"] + fp["mu_sell"]

        # EPG
        anchor = EventAnchor(lambda_ref=lambda_ref, k_multiplier=EPG_K)
        gate = ParticipationGate(
            half_life_seconds=EPG_TAU,
            peak_threshold_p=EPG_P,
            warmup_seconds=EPG_WARMUP,
        )

        epg_states = []
        t_event_fired = False
        for i in range(N):
            t_ev = anchor.update(lambda_hat[i], td.t_sec[i])
            if t_ev is not None and not t_event_fired:
                gate.activate(t_ev)
                t_event_fired = True
            dv = float(td.prices[i]) * float(td.sizes[i])
            gs = gate.update(dv, td.t_sec[i])
            epg_states.append(gs)

        if not t_event_fired:
            result["status"] = "skipped"
            result["reason"] = "no_t_event"
            return result

        # Mid and spread
        mid_arr, spread_arr = _find_mid_at_trades(
            td.timestamps, qd.timestamps,
            qd.bid_prices, qd.ask_prices,
        )
        delta_mid_5s = _compute_delta_mid(td.t_sec, mid_arr, 5.0)

        # Collect OFI_norm at every qualifying gate fire
        ofi_norms = []
        for i in range(N):
            if epg_states[i] != GateState.PASS:
                continue
            if np.isnan(delta_mid_5s[i]):
                continue
            s = spread_arr[i]
            if s <= 0:
                continue
            if abs(delta_mid_5s[i]) <= gate3_k * s:
                continue
            # Gate 3 fires here. Record OFI_norm (both directions)
            ofi_norms.append(float(ofi_result.ofi_norm[i]))

        result["ofi_norm_at_fires"] = ofi_norms
        result["n_gate_fires"] = len(ofi_norms)
        return result

    except Exception as e:
        import traceback
        result["status"] = "error"
        result["error"] = str(e)
        result["traceback"] = traceback.format_exc()
        return result


# ── Main ───────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="OFI_norm gate calibration")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-events", type=int, default=None)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load configs
    with open(CONFIG_DIR / "holdout_boundary.json") as f:
        boundary = json.load(f)
    with open(CONFIG_DIR / "hawkes_params.json") as f:
        hawkes_median = json.load(f)
    with open(CONFIG_DIR / "q_bar_tiers.json") as f:
        q_bar_cfg = json.load(f)

    # Training split only
    val_start = boundary["val_split_start_date"]
    all_events = list_events(min_mom=50.0, require_date=True)
    train_events = [e for e in all_events if e["date"] < val_start]

    # Assert no val/test leakage
    test_start = boundary["test_split_start_date"]
    for e in train_events:
        assert e["date"] < val_start, f"Train event {e['ticker']} {e['date']} >= val_start"

    log.info(f"Training events: {len(train_events)}")

    if args.max_events:
        train_events = train_events[:args.max_events]

    # Build work items (all use median hawkes params for fast replay)
    work_items = []
    for ev in train_events:
        work_items.append({
            "ticker": ev["ticker"],
            "date": ev["date"],
            "mom_pct": ev["mom_pct"],
            "hawkes_params": hawkes_median,
            "rho_E": hawkes_median.get("rho", 0.99),
            "q_bar_cfg": q_bar_cfg,
            "gate3_k": DEFAULT_GATE3_K,
        })

    log.info(f"Work items: {len(work_items)}")

    # Process in parallel
    t0 = time.time()
    all_results = []
    status_counts = defaultdict(int)
    events_done = 0

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(_process_event, item): item for item in work_items}
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as e:
                item = futures[future]
                log.error(f"Worker exception: {item['ticker']} {item['date']}: {e}")
                result = {
                    "ticker": item["ticker"], "date": item["date"],
                    "status": "error", "error": str(e),
                    "ofi_norm_at_fires": [], "n_gate_fires": 0,
                }

            all_results.append(result)
            status_counts[result["status"]] += 1

            if result["status"] == "error":
                log.error(f"Error {result['ticker']} {result['date']}: "
                          f"{result.get('error', 'unknown')}")

            events_done += 1
            if events_done % 200 == 0:
                elapsed = time.time() - t0
                rate = events_done / elapsed if elapsed > 0 else 0
                log.info(f"Progress: {events_done}/{len(work_items)} "
                         f"({100*events_done/len(work_items):.1f}%) "
                         f"Rate: {rate:.1f}/s")

    elapsed = time.time() - t0
    log.info(f"Calibration complete: {events_done} events in {elapsed:.1f}s")
    log.info(f"Status: {dict(status_counts)}")

    # Collect all OFI_norm values at gate fires
    all_ofi_norms = []
    n_events_with_fires = 0
    n_errors = 0
    for r in all_results:
        if r["status"] == "error":
            n_errors += 1
        if r.get("n_gate_fires", 0) > 0:
            n_events_with_fires += 1
            all_ofi_norms.extend(r["ofi_norm_at_fires"])

    n_total_fires = len(all_ofi_norms)
    log.info(f"Gate fires: {n_total_fires} across {n_events_with_fires} events")
    log.info(f"Errors: {n_errors}")

    # Escalation: fewer than 200 gate fires
    if n_total_fires < 200:
        msg = (f"ESCALATION: Only {n_total_fires} EPG PASS gate fires in training set. "
               f"Cannot reliably calibrate threshold. Stopping.")
        log.error(msg)
        print(msg)
        return

    # Escalation: error rate > 5%
    error_rate = n_errors / len(all_results) if all_results else 0
    if error_rate > 0.05:
        msg = (f"ESCALATION: Error rate {error_rate:.1%} > 5%. "
               f"{n_errors} errors out of {len(all_results)} events.")
        log.error(msg)
        print(msg)
        return

    ofi_arr = np.array(all_ofi_norms)

    # Distribution stats
    frac_positive = float(np.mean(ofi_arr > 0))
    frac_gt_05 = float(np.mean(ofi_arr > 0.5))
    frac_gt_10 = float(np.mean(ofi_arr > 1.0))

    stats = {
        "n_gate_fires": n_total_fires,
        "n_events_with_fires": n_events_with_fires,
        "mean": round(float(np.mean(ofi_arr)), 4),
        "median": round(float(np.median(ofi_arr)), 4),
        "std": round(float(np.std(ofi_arr)), 4),
        "p25": round(float(np.percentile(ofi_arr, 25)), 4),
        "p75": round(float(np.percentile(ofi_arr, 75)), 4),
        "p90": round(float(np.percentile(ofi_arr, 90)), 4),
        "p95": round(float(np.percentile(ofi_arr, 95)), 4),
        "fraction_positive": round(frac_positive, 4),
        "fraction_gt_0.5": round(frac_gt_05, 4),
        "fraction_gt_1.0": round(frac_gt_10, 4),
        "min": round(float(np.min(ofi_arr)), 4),
        "max": round(float(np.max(ofi_arr)), 4),
    }

    log.info("OFI_norm distribution at EPG PASS gate fires:")
    for k, v in stats.items():
        log.info(f"  {k}: {v}")

    # Threshold sweep
    candidates = [0.0, 0.25, 0.5, 0.75, 1.0]
    print("\n--- OFI_norm Threshold Sweep ---")
    print("{:<12} {:>10} {:>8}".format("Threshold", "Pass Rate", "N Pass"))
    print("-" * 32)

    sweep_results = []
    for thresh in candidates:
        pass_rate = float(np.mean(ofi_arr > thresh))
        n_pass = int(np.sum(ofi_arr > thresh))
        print("{:<12.2f} {:>9.1%} {:>8}".format(thresh, pass_rate, n_pass))
        sweep_results.append({
            "threshold": thresh,
            "pass_rate": round(pass_rate, 4),
            "n_pass": n_pass,
        })

    # Select: lowest threshold with pass rate >= 50%
    selected = None
    for sw in sweep_results:
        if sw["pass_rate"] >= 0.50:
            selected = sw
            break

    if selected is None:
        # Fallback to sign-only filter (0.0)
        selected = sweep_results[0]
        log.warning("No threshold achieves >= 50% pass rate. Using 0.0 (sign-only).")

    threshold = selected["threshold"]
    pass_rate = selected["pass_rate"]
    log.info("Selected threshold: {} (pass rate: {:.1%})".format(threshold, pass_rate))
    print("\nSelected: OFI_norm > {} (pass rate: {:.1%})".format(threshold, pass_rate))

    # Save config
    config = {
        "ofi_norm_threshold": threshold,
        "calibrated_on": "train_epg_pass",
        "calibration_date": time.strftime("%Y-%m-%d"),
        "n_gate_fires": n_total_fires,
        "n_events_with_fires": n_events_with_fires,
        "pass_rate_at_threshold": pass_rate,
        "fraction_positive": stats["fraction_positive"],
        "distribution": stats,
        "sweep": sweep_results,
    }

    config_path = CONFIG_DIR / "ofi_gate_params.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    log.info(f"Config written: {config_path}")

    # Save raw OFI_norm values for histogram
    np.save(RESULTS_DIR / "ofi_norm_at_fires.npy", ofi_arr)

    # Plot histogram
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(ofi_arr, bins=100, alpha=0.7, color="steelblue", edgecolor="white")
        ax.axvline(0, color="red", linestyle="--", linewidth=1, label="OFI_norm = 0")
        ax.axvline(threshold, color="green", linestyle="--", linewidth=2,
                   label="Threshold = {:.2f}".format(threshold))
        ax.axvline(np.median(ofi_arr), color="orange", linestyle="--", linewidth=1,
                   label="Median = {:.2f}".format(np.median(ofi_arr)))
        ax.set_xlabel("OFI_norm at Gate 3 Fire (EPG PASS)")
        ax.set_ylabel("Count")
        ax.set_title("OFI_norm Distribution at Gate Fires (n={})".format(n_total_fires))
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Clip x-axis for readability (99th percentile)
        p1 = float(np.percentile(ofi_arr, 1))
        p99 = float(np.percentile(ofi_arr, 99))
        margin = (p99 - p1) * 0.1
        ax.set_xlim(p1 - margin, p99 + margin)

        plt.tight_layout()
        hist_path = RESULTS_DIR / "ofi_norm_distribution.png"
        plt.savefig(hist_path, dpi=150)
        plt.close()
        log.info(f"Histogram: {hist_path}")
    except Exception as e:
        log.warning(f"Failed to plot histogram: {e}")

    # Summary
    summary = {
        "status_counts": dict(status_counts),
        "n_events_processed": len(all_results),
        "n_events_with_fires": n_events_with_fires,
        "n_total_gate_fires": n_total_fires,
        "n_errors": n_errors,
        "error_rate": round(error_rate, 4),
        "ofi_norm_stats": stats,
        "threshold_sweep": sweep_results,
        "selected_threshold": threshold,
        "selected_pass_rate": pass_rate,
        "elapsed_sec": round(elapsed, 1),
    }

    summary_path = RESULTS_DIR / "calibration_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    log.info(f"Summary: {summary_path}")

    print("\nDone. {} gate fires across {} events.".format(n_total_fires, n_events_with_fires))
    print("Threshold: {}, Config: {}".format(threshold, config_path))


if __name__ == "__main__":
    main()
