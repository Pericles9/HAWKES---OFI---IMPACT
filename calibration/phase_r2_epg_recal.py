#!/usr/bin/env python3
"""
Phase R2 -- EPG k Recalibration Against Per-Event lambda_ref
=============================================================
Re-runs R1 crossing analysis on training events using per-event empirical
lambda_ref from compute_lambda_ref_per_event() instead of Hawkes mu.

Sweeps k in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0].
For each k: crossing rate, time-to-T_event percentiles, early-fire count,
never-fire count, actual multiplier at crossing.

Writes to: results/epg_recal/
Reads from: training split only
"""
from __future__ import annotations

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

from data.schemas.mom_db import FILTERED_DIR, CONFIG_DIR, NS_PER_SECOND
from data.loaders.trades import (
    load_trades, list_events, compute_lambda_ref_per_event,
)
from data.loaders.quotes import load_quotes
from core.hawkes.engine import hawkes_replay_fixed_beta
from core.ofi.trade_ofi import compute_trade_ofi

# ── Constants ─────────────────────────────────────────────────────────

PHASE_NAME = "phase_r2_epg_recal"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "epg_recal"
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"

K_VALUES = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]

TIER_TIGHT_MAX = 0.005
TIER_MEDIUM_MAX = 0.02


# ── Logging ───────────────────────────────────────────────────────────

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


# ── Test split assertion ──────────────────────────────────────────────

def assert_test_split_not_touched(event_dates: list[str]) -> None:
    holdout_path = CONFIG_DIR / "holdout_boundary.json"
    with open(holdout_path) as f:
        boundary = json.load(f)
    # Training: dates < val_split_start_date
    boundary_date = boundary["val_split_start_date"]
    violations = [d for d in event_dates if d is not None and d >= boundary_date]
    if violations:
        raise ValueError(
            f"SPLIT VIOLATION: {len(violations)} events at or after "
            f"val boundary {boundary_date}."
        )


# ── Utilities ─────────────────────────────────────────────────────────

def write_json_atomic(data, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=output_path.parent, suffix=".tmp", delete=False,
    ) as f:
        json.dump(data, f, indent=2)
        tmp_path = Path(f.name)
    os.replace(str(tmp_path), str(output_path))
    log.info(f"Written: {output_path}")


def classify_spread_tier(median_spread_frac: float) -> str:
    if median_spread_frac < TIER_TIGHT_MAX:
        return "tight"
    elif median_spread_frac < TIER_MEDIUM_MAX:
        return "medium"
    else:
        return "wide"


# ── Worker function ───────────────────────────────────────────────────

def _process_event(args: dict) -> dict:
    """Process one training event: compute per-event lambda_ref, Hawkes
    replay, and crossing times for all k values."""
    ticker = args["ticker"]
    date = args["date"]
    mom_pct = args["mom_pct"]
    event_idx = args["event_idx"]
    hawkes_median = args["hawkes_median"]
    q_bar_cfg = args["q_bar_cfg"]

    try:
        td = load_trades(ticker, date, mom_pct)
        if td.n_trades < 30:
            return {"ticker": ticker, "date": date, "event_idx": event_idx,
                    "status": "skipped", "reason": "too few trades"}

        qd = load_quotes(ticker, date, mom_pct)
        if qd.n_quotes < 10:
            return {"ticker": ticker, "date": date, "event_idx": event_idx,
                    "status": "skipped", "reason": "too few quotes"}

        N = td.n_trades

        # ── Per-event empirical lambda_ref ────────────────────────
        per_event_lref = compute_lambda_ref_per_event(ticker, date)
        if math.isnan(per_event_lref) or per_event_lref <= 0:
            # Fallback: session-level rate (same event's own rate)
            duration = td.t_sec[-1] - td.t_sec[0] if N > 1 else 1.0
            per_event_lref = N / max(duration, 1.0)
            lref_source = "session_fallback"
        else:
            lref_source = "T-3_to_T-1"

        # ── Spread tier ──────────────────────────────────────────
        mid_q = (qd.bid_prices + qd.ask_prices) / 2.0
        valid_mid = mid_q > 0
        if np.any(valid_mid):
            spread_frac = (
                qd.ask_prices[valid_mid] - qd.bid_prices[valid_mid]
            ) / mid_q[valid_mid]
            pos = spread_frac > 0
            median_spread_frac = float(np.median(spread_frac[pos])) if np.any(pos) else 0.0
        else:
            median_spread_frac = 0.0
        tier = classify_spread_tier(median_spread_frac)

        # ── OFI for sides ────────────────────────────────────────
        tier_cfg = q_bar_cfg.get(tier, {})
        q_bar_fallback = tier_cfg.get("q_bar_fallback", 200.0)
        q_bar_cap = tier_cfg.get("q_bar_winsorize_cap", 700.0)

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
            q_bar_fallback=q_bar_fallback,
            q_bar_winsorize_cap=q_bar_cap,
        )
        sides = ofi_result.sides

        # ── Hawkes replay (fixed params, no online refit — same as Phase R) ──
        lam_buy_out = np.empty(N, dtype=np.float64)
        lam_sell_out = np.empty(N, dtype=np.float64)
        E_out = np.empty(N, dtype=np.float64)
        Edot_out = np.empty(N, dtype=np.float64)

        fp = hawkes_median.get("final_params", hawkes_median)

        hawkes_replay_fixed_beta(
            t_sec=td.t_sec,
            sides=sides,
            alpha_self_buy=fp["alpha_buy_self"],
            alpha_cross_buy=0.0,  # K=1 univariate — no cross-excitation
            alpha_self_sell=fp["alpha_sell_self"],
            alpha_cross_sell=0.0,
            mu_buy=fp["mu_buy"],
            mu_sell=fp["mu_sell"],
            beta_mle=fp.get("beta_fixed", fp.get("beta", 0.1)),
            rho_E=hawkes_median.get("rho", 0.99),
            lam_buy_out=lam_buy_out,
            lam_sell_out=lam_sell_out,
            E_out=E_out,
            Edot_out=Edot_out,
        )

        lambda_hat = lam_buy_out + lam_sell_out
        max_lambda_hat = float(np.max(lambda_hat))

        # ── Crossing detection for all k values ──────────────────
        crossings = {}
        for k in K_VALUES:
            threshold = k * per_event_lref
            crossing_idx = None
            for i in range(N):
                if lambda_hat[i] > threshold:
                    crossing_idx = i
                    break

            if crossing_idx is not None:
                cross_t_sec = float(td.t_sec[crossing_idx])
                actual_mult = float(lambda_hat[crossing_idx]) / per_event_lref
                crossings[str(k)] = {
                    "fires": True,
                    "crossing_time_sec": cross_t_sec,
                    "crossing_idx": int(crossing_idx),
                    "lambda_hat_at_crossing": float(lambda_hat[crossing_idx]),
                    "actual_multiplier": actual_mult,
                }
            else:
                crossings[str(k)] = {
                    "fires": False,
                    "crossing_time_sec": None,
                    "crossing_idx": None,
                    "lambda_hat_at_crossing": None,
                    "actual_multiplier": None,
                }

        return {
            "ticker": ticker,
            "date": date,
            "mom_pct": mom_pct,
            "event_idx": event_idx,
            "status": "ok",
            "n_trades": N,
            "lambda_ref": float(per_event_lref),
            "lambda_ref_source": lref_source,
            "max_lambda_hat": max_lambda_hat,
            "max_multiplier": max_lambda_hat / per_event_lref,
            "crossings": crossings,
        }

    except FileNotFoundError as e:
        return {"ticker": ticker, "date": date, "event_idx": event_idx,
                "status": "error", "reason": str(e)}
    except Exception as e:
        return {"ticker": ticker, "date": date, "event_idx": event_idx,
                "status": "error", "reason": f"{type(e).__name__}: {e}"}


# ── Main ──────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Phase R2: EPG k recalibration")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-events", type=int, default=None,
                        help="Limit number of training events (for quick testing)")
    cli_args = parser.parse_args()

    # ── Load configs ──────────────────────────────────────────
    with open(CONFIG_DIR / "hawkes_params.json") as f:
        hawkes_cfg = json.load(f)
    hawkes_median = hawkes_cfg.get("hawkes_median", hawkes_cfg)

    with open(CONFIG_DIR / "q_bar_tiers.json") as f:
        q_bar_cfg = json.load(f)

    with open(CONFIG_DIR / "holdout_boundary.json") as f:
        holdout = json.load(f)

    val_start = holdout["val_split_start_date"]

    # ── Collect training events ───────────────────────────────
    all_events = list_events(min_mom=50.0, require_date=True)
    train_events = [e for e in all_events if e["date"] < val_start]

    assert_test_split_not_touched([e["date"] for e in train_events])

    if cli_args.max_events:
        train_events = train_events[:cli_args.max_events]

    log.info(f"Training events: {len(train_events)}")

    # ── Build work items ──────────────────────────────────────
    work_items = []
    for idx, ev in enumerate(train_events):
        work_items.append({
            "ticker": ev["ticker"],
            "date": ev["date"],
            "mom_pct": ev["mom_pct"],
            "event_idx": idx,
            "hawkes_median": hawkes_median,
            "q_bar_cfg": q_bar_cfg,
        })

    # ── Process in parallel ───────────────────────────────────
    results = []
    t0 = time.time()
    n_workers = cli_args.workers

    if n_workers <= 1:
        for item in work_items:
            results.append(_process_event(item))
            if len(results) % 100 == 0:
                log.info(f"Processed {len(results)}/{len(work_items)}")
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = {executor.submit(_process_event, item): item
                       for item in work_items}
            for future in as_completed(futures):
                results.append(future.result())
                if len(results) % 200 == 0:
                    log.info(f"Processed {len(results)}/{len(work_items)}")

    elapsed = time.time() - t0
    log.info(f"Processed {len(results)} events in {elapsed:.1f}s")

    # ── Filter to valid results ───────────────────────────────
    ok_results = [r for r in results if r["status"] == "ok"]
    skipped = [r for r in results if r["status"] == "skipped"]
    errors = [r for r in results if r["status"] == "error"]
    log.info(f"OK: {len(ok_results)}, Skipped: {len(skipped)}, Errors: {len(errors)}")

    if errors:
        for e in errors[:5]:
            log.warning(f"Error: {e['ticker']} {e['date']}: {e['reason']}")

    # ── Aggregate per k value ─────────────────────────────────
    n_total = len(ok_results)
    sweep_results = {}

    for k in K_VALUES:
        k_str = str(k)
        fires = [r for r in ok_results if r["crossings"][k_str]["fires"]]
        no_fires = [r for r in ok_results if not r["crossings"][k_str]["fires"]]

        crossing_times = [r["crossings"][k_str]["crossing_time_sec"] for r in fires]
        actual_mults = [r["crossings"][k_str]["actual_multiplier"] for r in fires]

        crossing_rate = len(fires) / n_total * 100 if n_total > 0 else 0

        # Percentiles
        if crossing_times:
            ct = np.array(crossing_times)
            am = np.array(actual_mults)
            stats = {
                "crossing_rate_pct": round(crossing_rate, 2),
                "n_fires": len(fires),
                "n_no_fires": len(no_fires),
                "n_total": n_total,
                "crossing_time_p10": round(float(np.percentile(ct, 10)), 2),
                "crossing_time_p25": round(float(np.percentile(ct, 25)), 2),
                "crossing_time_median": round(float(np.median(ct)), 2),
                "crossing_time_p75": round(float(np.percentile(ct, 75)), 2),
                "crossing_time_p90": round(float(np.percentile(ct, 90)), 2),
                "crossing_time_mean": round(float(np.mean(ct)), 2),
                "n_within_10s": int(np.sum(ct <= 10.0)),
                "pct_within_10s": round(float(np.sum(ct <= 10.0) / n_total * 100), 2),
                "n_within_120s": int(np.sum(ct <= 120.0)),
                "pct_within_120s": round(float(np.sum(ct <= 120.0) / n_total * 100), 2),
                "actual_mult_p25": round(float(np.percentile(am, 25)), 3),
                "actual_mult_median": round(float(np.median(am)), 3),
                "actual_mult_p75": round(float(np.percentile(am, 75)), 3),
            }
        else:
            stats = {
                "crossing_rate_pct": 0.0,
                "n_fires": 0,
                "n_no_fires": len(no_fires),
                "n_total": n_total,
            }

        sweep_results[k_str] = stats
        log.info(
            f"k={k}: crossing={crossing_rate:.1f}%, "
            f"median_t={stats.get('crossing_time_median', 'N/A')}s, "
            f"<10s={stats.get('pct_within_10s', 'N/A')}%, "
            f"never_fires={len(no_fires)}"
        )

    # ── Lambda_ref distribution ───────────────────────────────
    lrefs = [r["lambda_ref"] for r in ok_results]
    lref_sources = [r["lambda_ref_source"] for r in ok_results]
    lref_arr = np.array(lrefs)
    lambda_ref_dist = {
        "n_events": n_total,
        "n_T3_T1": sum(1 for s in lref_sources if s == "T-3_to_T-1"),
        "n_session_fallback": sum(1 for s in lref_sources if s == "session_fallback"),
        "min": round(float(np.min(lref_arr)), 4),
        "p10": round(float(np.percentile(lref_arr, 10)), 4),
        "p25": round(float(np.percentile(lref_arr, 25)), 4),
        "median": round(float(np.median(lref_arr)), 4),
        "mean": round(float(np.mean(lref_arr)), 4),
        "p75": round(float(np.percentile(lref_arr, 75)), 4),
        "p90": round(float(np.percentile(lref_arr, 90)), 4),
        "max": round(float(np.max(lref_arr)), 4),
    }
    log.info(f"lambda_ref distribution: median={lambda_ref_dist['median']}, "
             f"mean={lambda_ref_dist['mean']}, max={lambda_ref_dist['max']}")

    # ── TPST audit ────────────────────────────────────────────
    tpst_results = [r for r in ok_results
                    if r["ticker"] == "TPST" and r["date"] == "2024-04-01"]
    # Also check training split TPST events
    tpst_all = [r for r in ok_results if r["ticker"] == "TPST"]
    tpst_audit = {
        "note": "TPST 2024-04-01 is in val split, not training. Showing all training TPST events.",
        "training_tpst_events": len(tpst_all),
    }
    if tpst_all:
        for tr in tpst_all:
            tpst_audit[f"TPST_{tr['date']}"] = {
                "lambda_ref": tr["lambda_ref"],
                "max_lambda_hat": tr["max_lambda_hat"],
                "max_multiplier": round(tr["max_multiplier"], 3),
            }

    # ── Write results ─────────────────────────────────────────
    output = {
        "phase": "R2",
        "description": "EPG k recalibration against per-event empirical lambda_ref",
        "date": time.strftime("%Y-%m-%d"),
        "n_training_events_total": len(train_events),
        "n_ok": len(ok_results),
        "n_skipped": len(skipped),
        "n_errors": len(errors),
        "k_values_swept": K_VALUES,
        "lambda_ref_distribution": lambda_ref_dist,
        "sweep_results": sweep_results,
        "tpst_audit": tpst_audit,
        "per_event_results": ok_results,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output, RESULTS_DIR / "r1_recal_sweep.json")

    # ── Print summary table ───────────────────────────────────
    print("\n" + "=" * 90)
    print("Phase R2 — EPG k Recalibration Sweep Results")
    print("=" * 90)
    print(f"Training events: {n_total} (T-3..T-1: {lambda_ref_dist['n_T3_T1']}, "
          f"fallback: {lambda_ref_dist['n_session_fallback']})")
    print(f"lambda_ref: median={lambda_ref_dist['median']}, "
          f"mean={lambda_ref_dist['mean']}, range=[{lambda_ref_dist['min']}, {lambda_ref_dist['max']}]")
    print()
    print(f"{'k':>5} | {'Cross%':>7} | {'Never':>6} | {'Med(s)':>7} | {'P10(s)':>7} | "
          f"{'P25(s)':>7} | {'P75(s)':>7} | {'<10s%':>6} | {'<120s%':>7} | "
          f"{'mult_med':>9}")
    print("-" * 90)
    for k in K_VALUES:
        k_str = str(k)
        s = sweep_results[k_str]
        if s.get("n_fires", 0) > 0:
            print(f"{k:5.1f} | {s['crossing_rate_pct']:6.1f}% | {s['n_no_fires']:6d} | "
                  f"{s['crossing_time_median']:7.1f} | {s['crossing_time_p10']:7.1f} | "
                  f"{s['crossing_time_p25']:7.1f} | {s['crossing_time_p75']:7.1f} | "
                  f"{s['pct_within_10s']:5.1f}% | {s['pct_within_120s']:6.1f}% | "
                  f"{s['actual_mult_median']:9.3f}")
        else:
            print(f"{k:5.1f} | {s['crossing_rate_pct']:6.1f}% | {s['n_no_fires']:6d} | "
                  f"{'N/A':>7} | {'N/A':>7} | {'N/A':>7} | {'N/A':>7} | "
                  f"{'N/A':>6} | {'N/A':>7} | {'N/A':>9}")
    print("=" * 90)

    # ── Selection criteria evaluation ─────────────────────────
    print("\nSelection Criteria Evaluation:")
    print(f"  C1: Crossing rate >= 95%")
    print(f"  C2: <10% of events fire within 10s")
    print(f"  C3: Median crossing time <= 120s")
    print()
    for k in K_VALUES:
        k_str = str(k)
        s = sweep_results[k_str]
        c1 = s["crossing_rate_pct"] >= 95.0
        c2 = s.get("pct_within_10s", 100) < 10.0
        c3 = s.get("crossing_time_median", 999) <= 120.0
        status = "PASS" if (c1 and c2 and c3) else "FAIL"
        fails = []
        if not c1:
            fails.append(f"C1={s['crossing_rate_pct']:.1f}%")
        if not c2:
            fails.append(f"C2={s.get('pct_within_10s', 'N/A')}%")
        if not c3:
            fails.append(f"C3={s.get('crossing_time_median', 'N/A')}s")
        fail_str = f" ({', '.join(fails)})" if fails else ""
        print(f"  k={k}: {status}{fail_str}")

    log.info("Phase R2 sweep complete.")


if __name__ == "__main__":
    main()
