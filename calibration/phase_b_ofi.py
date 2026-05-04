"""
Phase B -- OFI Feature Calibration

Computes per-tier Q_bar statistics, ambiguity rate distributions, and
session-hour-specific classifier diagnostics across the training catalog.

Writes to:
  config/lee_ready_thresholds.json  (calibrated veto_rate_pct per session)
  config/q_bar_tiers.json           (per-tier Q_bar median + 95th pctile)
  results/phase_b/phase_b_summary.json
  results/phase_b/phase_b_full_results.json

Reads from: training split only (test split never touched).

Usage:
    cd d:\\Trading Research\\hawkes-ofi-impact
    python -m calibration.phase_b_ofi [--max-events N] [--resume] [--workers N]
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import shutil
import sys
import tempfile
import time
import traceback as tb_module
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

# ── Project imports ────────────────────────────────────────────────────

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.schemas.mom_db import FILTERED_DIR, CONFIG_DIR, NS_PER_SECOND
from data.loaders.trades import load_trades, _session_ns_bounds, _et_offset_ns
from data.loaders.quotes import load_quotes
from core.ofi.trade_ofi import compute_trade_ofi
from core.ofi.quote_ofi import (
    compute_microprice_array,
    compute_quote_imbalance_array,
    apply_persistence_filter,
)

# ── Constants ──────────────────────────────────────────────────────────

PHASE_NAME = "phase_b_ofi"
CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "checkpoints"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "phase_b"
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"

# Spread tier boundaries (as fraction of price, not bps)
TIER_TIGHT_MAX = 0.005    # < 0.5%
TIER_MEDIUM_MAX = 0.02    # 0.5% - 2%
# > 2% = Wide

# Session hour boundaries (ET)
PRE_MARKET_END = 9.5      # 9:30 AM ET
POST_MARKET_START = 16.0  # 4:00 PM ET

# Checkpoint interval
CHECKPOINT_INTERVAL = 100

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
            logging.StreamHandler(sys.stdout),
        ],
    )
    logger = logging.getLogger(PHASE_NAME)
    logger.info(f"Logging to {log_path}")
    return logger


log = setup_logging()

# ── Test split assertion ───────────────────────────────────────────────

def assert_test_split_not_touched(event_dates: list[str]) -> None:
    holdout_path = CONFIG_DIR / "holdout_boundary.json"
    if not holdout_path.exists():
        raise FileNotFoundError(
            "config/holdout_boundary.json not found. Run Phase 0.5 first."
        )
    with open(holdout_path) as f:
        boundary = json.load(f)

    boundary_date = boundary["test_split_start_date"]
    violations = [d for d in event_dates if d >= boundary_date]
    if violations:
        raise ValueError(
            f"TEST SPLIT VIOLATION: {len(violations)} events at or after "
            f"holdout boundary {boundary_date}. "
            f"First violation: {violations[0]}."
        )


# ── Checkpointing ─────────────────────────────────────────────────────

def save_checkpoint(event_idx: int, state: dict) -> None:
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    path = CHECKPOINT_DIR / f"{PHASE_NAME}_checkpoint_{event_idx}.pkl"
    with open(path, "wb") as f:
        pickle.dump(state, f)
    log.info(f"Checkpoint written at event {event_idx} -> {path}")


def load_latest_checkpoint() -> tuple[int, dict] | None:
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    checkpoints = sorted(CHECKPOINT_DIR.glob(f"{PHASE_NAME}_checkpoint_*.pkl"))
    if not checkpoints:
        return None
    latest = checkpoints[-1]
    event_idx = int(latest.stem.split("_")[-1])
    with open(latest, "rb") as f:
        state = pickle.load(f)
    log.info(f"Resuming from checkpoint: event {event_idx} ({latest})")
    return event_idx, state


def cleanup_checkpoints() -> None:
    for path in CHECKPOINT_DIR.glob(f"{PHASE_NAME}_checkpoint_*.pkl"):
        path.unlink()
    log.info(f"Checkpoints cleaned up for {PHASE_NAME}")


# ── Config backup ─────────────────────────────────────────────────────

def backup_config(config_filename: str, iteration: int = 1) -> None:
    src = CONFIG_DIR / config_filename
    if not src.exists():
        return
    backup_name = f"{src.stem}_phase_b_iter{iteration}.json"
    dst = src.parent / backup_name
    shutil.copy2(src, dst)
    log.info(f"Config backed up: {src} -> {dst}")


# ── Atomic JSON writer ────────────────────────────────────────────────

def write_json_atomic(data, output_path: Path) -> None:
    import os
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=output_path.parent, suffix=".tmp", delete=False
    ) as f:
        json.dump(data, f, indent=2)
        tmp_path = Path(f.name)
    os.replace(str(tmp_path), str(output_path))  # works on Windows (unlike rename)
    log.info(f"Written: {output_path}")


# ── Progress logging ──────────────────────────────────────────────────

def log_progress(completed: int, total: int, start_time: float) -> None:
    elapsed = time.time() - start_time
    rate = completed / elapsed if elapsed > 0 else 0
    remaining = (total - completed) / rate if rate > 0 else float("inf")
    log.info(
        f"Progress: {completed}/{total} events "
        f"({100 * completed / total:.1f}%) | "
        f"Rate: {rate:.1f} events/sec | "
        f"ETA: {remaining / 60:.1f}min"
    )


# ── Spread tier classification ─────────────────────────────────────────

def classify_spread_tier(median_spread_frac: float) -> str:
    """Classify an event into a spread tier based on median spread as fraction of price."""
    if median_spread_frac < TIER_TIGHT_MAX:
        return "tight"
    elif median_spread_frac < TIER_MEDIUM_MAX:
        return "medium"
    else:
        return "wide"


# ── Session hour from timestamp ────────────────────────────────────────

def _timestamp_to_et_hour(ts_ns: int, date_str: str) -> float:
    """Convert a nanosecond timestamp to ET hour of day (e.g. 9.5 = 9:30 AM)."""
    # _et_offset_ns returns the ET-to-UTC offset: UTC = ET + offset
    # So ET = UTC - offset
    et_offset = _et_offset_ns(date_str)
    from datetime import datetime, timezone
    year, month, day = (int(x) for x in date_str.split("-"))
    midnight_utc_ns = int(
        datetime(year, month, day, tzinfo=timezone.utc).timestamp()
    ) * NS_PER_SECOND

    # Nanoseconds since midnight in ET: subtract offset to go UTC -> ET
    ns_since_midnight_et = ts_ns - midnight_utc_ns - et_offset
    hour = ns_since_midnight_et / (3600.0 * NS_PER_SECOND)
    return hour


def classify_session(hour_et: float) -> str:
    """Classify an ET hour into a session bucket."""
    if hour_et < PRE_MARKET_END:
        return "pre_market"
    elif hour_et >= POST_MARKET_START:
        return "post_market"
    else:
        return "regular_hours"


# ── Per-event worker ───────────────────────────────────────────────────

def _process_event(args: dict) -> dict:
    """Process a single event: compute OFI diagnostics.

    Returns a dict with per-event diagnostics.
    """
    ticker = args["ticker"]
    date = args["date"]
    mom_pct = args["mom_pct"]
    event_idx = args.get("event_idx", -1)

    try:
        # Load data
        td = load_trades(ticker, date, mom_pct)
        if td.n_trades < 10:
            return {
                "ticker": ticker, "date": date, "status": "skipped",
                "reason": "too few trades",
            }

        # Check if quotes exist
        dir_name = f"{ticker}_{date}_{mom_pct}"
        q_path = FILTERED_DIR / dir_name / "quotes.parquet"
        if not q_path.exists():
            # Try glob match
            candidates = list(FILTERED_DIR.glob(f"{ticker}_{date}_*"))
            has_quotes = any((c / "quotes.parquet").exists() for c in candidates)
        else:
            has_quotes = True

        if not has_quotes:
            return {
                "ticker": ticker, "date": date, "status": "skipped",
                "reason": "no quotes",
            }

        qd = load_quotes(ticker, date, mom_pct)
        if qd.n_quotes < 10:
            return {
                "ticker": ticker, "date": date, "status": "skipped",
                "reason": "too few quotes",
            }

        # ---- Trade OFI ----
        result = compute_trade_ofi(
            trade_timestamps=td.timestamps,
            trade_prices=td.prices,
            trade_sizes=td.sizes.astype(np.float64),
            quote_timestamps=qd.timestamps,
            quote_bid_prices=qd.bid_prices,
            quote_ask_prices=qd.ask_prices,
            quote_bid_sizes=qd.bid_sizes.astype(np.float64),
            quote_ask_sizes=qd.ask_sizes.astype(np.float64),
            window_sec=10.0,
        )

        # ---- Quote OFI ----
        mp = compute_microprice_array(
            qd.bid_prices, qd.ask_prices, qd.bid_sizes, qd.ask_sizes,
        )
        qi = compute_quote_imbalance_array(qd.bid_sizes, qd.ask_sizes)
        qi_filt = apply_persistence_filter(qi, min_consecutive=3, threshold=0.0)

        # ---- Spread tier ----
        mid = (qd.bid_prices + qd.ask_prices) / 2.0
        valid_mid = mid > 0
        if np.any(valid_mid):
            spread_frac = (qd.ask_prices[valid_mid] - qd.bid_prices[valid_mid]) / mid[valid_mid]
            median_spread_frac = float(np.median(spread_frac[spread_frac > 0])) if np.any(spread_frac > 0) else 0.0
        else:
            median_spread_frac = 0.0
        tier = classify_spread_tier(median_spread_frac)

        # ---- Per-60s window ambiguity rates ----
        window_60s_ns = 60 * NS_PER_SECOND
        window_amb_rates = []
        window_step2_rates = []
        if td.n_trades > 0:
            t_start = td.timestamps[0]
            t_end = td.timestamps[-1]
            win_start = t_start
            while win_start < t_end:
                win_end = win_start + window_60s_ns
                mask = (td.timestamps >= win_start) & (td.timestamps < win_end)
                n_in_win = int(np.sum(mask))
                if n_in_win > 0:
                    sides_in_win = result.sides[mask]
                    n_amb = int(np.sum(sides_in_win == 0))
                    window_amb_rates.append(n_amb / n_in_win)
                    # Step 2 activation: we can't separate step1/step2 per window
                    # from the batch result, so we track overall ambiguity per window
                win_start = win_end

        # ---- Session hour at first trade ----
        if td.n_trades > 0 and date is not None:
            first_hour = _timestamp_to_et_hour(int(td.timestamps[0]), date)
            session = classify_session(first_hour)
        else:
            first_hour = 0.0
            session = "unknown"

        # ---- OFI_norm statistics ----
        ofi_norm_finite = bool(np.all(np.isfinite(result.ofi_norm)))
        ofi_norm_min = float(np.min(result.ofi_norm)) if len(result.ofi_norm) > 0 else 0.0
        ofi_norm_max = float(np.max(result.ofi_norm)) if len(result.ofi_norm) > 0 else 0.0
        ofi_norm_std = float(np.std(result.ofi_norm)) if len(result.ofi_norm) > 0 else 0.0

        # ---- Sanity checks ----
        flags = []
        if not ofi_norm_finite:
            flags.append("OFI_norm contains non-finite values")
        if result.ambiguity_rate > 0.5:
            flags.append(f"High ambiguity rate: {result.ambiguity_rate:.3f}")

        return {
            "ticker": ticker,
            "date": date,
            "status": "success",
            "n_trades": td.n_trades,
            "n_quotes": qd.n_quotes,
            # Trade OFI diagnostics
            "q_bar": float(result.q_bar),
            "ambiguity_rate": float(result.ambiguity_rate),
            "step2_activation": float(result.step2_activation),
            "ofi_norm_finite": ofi_norm_finite,
            "ofi_norm_min": ofi_norm_min,
            "ofi_norm_max": ofi_norm_max,
            "ofi_norm_std": ofi_norm_std,
            # Spread tier
            "median_spread_frac": median_spread_frac,
            "spread_tier": tier,
            # Session info
            "first_trade_hour_et": float(first_hour),
            "session": session,
            # Per-60s window ambiguity rates
            "window_amb_rates": window_amb_rates,
            # Quote OFI diagnostics
            "qi_filt_nonzero_frac": float(np.count_nonzero(qi_filt) / len(qi_filt)) if len(qi_filt) > 0 else 0.0,
            "mp_finite": bool(np.all(np.isfinite(mp))),
            # Flags
            "sanity_flags": flags,
            "sanity_ok": len(flags) == 0,
        }

    except Exception as e:
        return {
            "ticker": ticker,
            "date": date,
            "status": "error",
            "error": str(e),
            "traceback": tb_module.format_exc(),
        }


# ── Aggregation ────────────────────────────────────────────────────────

def aggregate_results(results: list[dict]) -> dict:
    """Aggregate per-event results into per-tier and per-session statistics."""
    success = [r for r in results if r["status"] == "success"]
    n_success = len(success)
    n_skipped = sum(1 for r in results if r["status"] == "skipped")
    n_errors = sum(1 for r in results if r["status"] == "error")

    log.info(
        f"Aggregating: {n_success} success, {n_skipped} skipped, {n_errors} errors"
    )

    # ---- Per-tier Q_bar statistics ----
    tier_q_bars = {"tight": [], "medium": [], "wide": []}
    for r in success:
        tier_q_bars[r["spread_tier"]].append(r["q_bar"])

    q_bar_tiers = {}
    for tier, values in tier_q_bars.items():
        if len(values) > 0:
            arr = np.array(values)
            q_bar_tiers[tier] = {
                "n_events": len(values),
                "median": float(np.median(arr)),
                "p95": float(np.percentile(arr, 95)),
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
            }
        else:
            q_bar_tiers[tier] = {
                "n_events": 0,
                "median": 100.0,  # fallback
                "p95": 500.0,
                "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0,
            }

    # ---- Per-session ambiguity rate statistics ----
    session_stats = {}
    for session_key in ["pre_market", "regular_hours", "post_market"]:
        sess_events = [r for r in success if r["session"] == session_key]
        if len(sess_events) > 0:
            amb_rates = [r["ambiguity_rate"] for r in sess_events]
            step2_rates = [r["step2_activation"] for r in sess_events]

            # Collect all per-60s window ambiguity rates for veto threshold
            all_window_rates = []
            for r in sess_events:
                all_window_rates.extend(r.get("window_amb_rates", []))

            session_stats[session_key] = {
                "n_events": len(sess_events),
                "amb_rate_mean": float(np.mean(amb_rates)),
                "amb_rate_median": float(np.median(amb_rates)),
                "amb_rate_p85": float(np.percentile(amb_rates, 85)),
                "step2_rate_mean": float(np.mean(step2_rates)),
                "step2_rate_median": float(np.median(step2_rates)),
                # Veto threshold: 85th percentile of per-60s-window ambiguity rates
                "window_amb_rate_p85": float(np.percentile(all_window_rates, 85)) if len(all_window_rates) > 0 else 0.50,
                "n_windows": len(all_window_rates),
            }
        else:
            session_stats[session_key] = {
                "n_events": 0,
                "amb_rate_mean": 0.0, "amb_rate_median": 0.0,
                "amb_rate_p85": 0.0, "step2_rate_mean": 0.0,
                "step2_rate_median": 0.0, "window_amb_rate_p85": 0.50,
                "n_windows": 0,
            }

    # ---- Sanity summary ----
    n_with_flags = sum(1 for r in success if not r["sanity_ok"])
    flag_rate = n_with_flags / n_success if n_success > 0 else 0.0

    # ---- OFI_norm overall stats ----
    all_ofi_stds = [r["ofi_norm_std"] for r in success if r["ofi_norm_std"] > 0]
    n_non_finite = sum(1 for r in success if not r["ofi_norm_finite"])

    return {
        "n_total": len(results),
        "n_success": n_success,
        "n_skipped": n_skipped,
        "n_errors": n_errors,
        "q_bar_tiers": q_bar_tiers,
        "session_stats": session_stats,
        "sanity": {
            "n_with_flags": n_with_flags,
            "flag_rate": flag_rate,
            "n_ofi_norm_non_finite": n_non_finite,
        },
        "ofi_norm_std_median": float(np.median(all_ofi_stds)) if all_ofi_stds else 0.0,
    }


# ── Config generation ──────────────────────────────────────────────────

def generate_lee_ready_config(session_stats: dict) -> dict:
    """Generate calibrated lee_ready_thresholds.json from session statistics.

    Veto threshold = 85th percentile of per-60s-window ambiguity rates,
    converted to a percentage for the config file.
    """
    config = {}
    for session_key in ["pre_market", "regular_hours", "post_market"]:
        stats = session_stats.get(session_key, {})
        veto_p85 = stats.get("window_amb_rate_p85", 0.50)
        # Convert to integer percentage, round up to be conservative
        veto_pct = int(np.ceil(veto_p85 * 100))
        # Clamp to reasonable range [50, 95]
        veto_pct = max(50, min(95, veto_pct))

        config[session_key] = {
            "step1_ambiguity_thresh": 0.10,  # default; manual labeling needed for calibration
            "step2_margin": 0.5,             # default; manual labeling needed for calibration
            "veto_rate_pct": veto_pct,
        }

    return config


def generate_q_bar_config(q_bar_tiers: dict) -> dict:
    """Generate q_bar_tiers.json with per-tier median and 95th percentile."""
    config = {}
    for tier, stats in q_bar_tiers.items():
        config[tier] = {
            "q_bar_fallback": stats["median"],
            "q_bar_winsorize_cap": stats["p95"],
            "n_events": stats["n_events"],
        }
    return config


# ── CLI ────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Phase B: OFI feature calibration")
    parser.add_argument(
        "--max-events", type=int, default=None,
        help="Limit to N events for smoke testing (default: all)",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from latest checkpoint if available",
    )
    parser.add_argument(
        "--workers", type=int, default=8,
        help="Number of parallel workers (default: 8)",
    )
    return parser.parse_args()


# ── Main ───────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ---- Load training events ----
    splits_path = CONFIG_DIR / "splits.json"
    if not splits_path.exists():
        raise FileNotFoundError("config/splits.json not found. Run Phase 0.5 first.")
    with open(splits_path) as f:
        splits = json.load(f)

    train_events = splits["train"]
    log.info(f"Training events loaded: {len(train_events)}")

    # ---- Test split assertion ----
    event_dates = [e["date"] for e in train_events if e.get("date")]
    assert_test_split_not_touched(event_dates)
    log.info("Test split assertion passed")

    # ---- Limit events if smoke testing ----
    if args.max_events is not None:
        train_events = train_events[: args.max_events]
        log.info(f"Limited to {len(train_events)} events (--max-events)")

    total_events = len(train_events)

    # ---- Config backup ----
    backup_config("lee_ready_thresholds.json")

    # ---- Resume from checkpoint ----
    start_idx = 0
    all_results = []
    if args.resume:
        ckpt = load_latest_checkpoint()
        if ckpt is not None:
            start_idx, state = ckpt
            all_results = state["results"]
            log.info(f"Resumed with {len(all_results)} completed results")

    # ---- Prepare work items ----
    work_items = []
    for i, ev in enumerate(train_events[start_idx:], start=start_idx):
        work_items.append({
            "ticker": ev["ticker"],
            "date": ev["date"],
            "mom_pct": ev["mom_pct"],
            "event_idx": i,
        })

    log.info(
        f"Processing {len(work_items)} events "
        f"(starting at {start_idx}, workers={args.workers})"
    )

    # ---- Process events ----
    t_start = time.time()
    completed = len(all_results)

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(_process_event, item): item
            for item in work_items
        }

        for future in as_completed(futures):
            item = futures[future]
            try:
                result = future.result()
            except Exception as e:
                log.error(
                    f"Worker exception for {item['ticker']} {item['date']}: {e}",
                    exc_info=True,
                )
                result = {
                    "ticker": item["ticker"],
                    "date": item["date"],
                    "status": "error",
                    "error": str(e),
                }

            all_results.append(result)
            completed += 1

            if result["status"] == "error":
                log.error(
                    f"Event {item['ticker']} {item['date']} failed: "
                    f"{result.get('error', 'unknown')}"
                )
            elif result["status"] == "skipped":
                log.info(
                    f"Event {item['ticker']} {item['date']} skipped: "
                    f"{result.get('reason', '')}"
                )
            else:
                log.info(
                    f"Event {completed}/{total_events} | "
                    f"{result['ticker']} {result['date']} | "
                    f"trades={result['n_trades']} tier={result['spread_tier']} "
                    f"amb={result['ambiguity_rate']:.3f} "
                    f"q_bar={result['q_bar']:.1f}"
                )

            # Sanity warnings
            if result.get("sanity_flags"):
                for flag in result["sanity_flags"]:
                    log.warning(
                        f"SANITY: {flag} | {item['ticker']} {item['date']}"
                    )

            # Progress + checkpoint
            if completed % CHECKPOINT_INTERVAL == 0:
                log_progress(completed, total_events, t_start)
                save_checkpoint(completed, {"results": all_results})

    elapsed = time.time() - t_start
    log.info(f"All events processed in {elapsed / 60:.1f} min")

    # ---- Aggregate results ----
    summary = aggregate_results(all_results)
    summary["elapsed_sec"] = elapsed
    summary["phase"] = "B"
    summary["description"] = "OFI feature calibration"

    # ---- Log summary ----
    log.info("=" * 60)
    log.info("PHASE B SUMMARY")
    log.info(f"  Events: {summary['n_success']} success, "
             f"{summary['n_skipped']} skipped, {summary['n_errors']} errors")
    for tier, stats in summary["q_bar_tiers"].items():
        log.info(f"  Q_bar [{tier}]: n={stats['n_events']} "
                 f"median={stats['median']:.1f} p95={stats['p95']:.1f}")
    for sess, stats in summary["session_stats"].items():
        log.info(f"  Session [{sess}]: n={stats['n_events']} "
                 f"amb_rate_p85={stats['amb_rate_p85']:.3f} "
                 f"window_amb_p85={stats['window_amb_rate_p85']:.3f} "
                 f"step2_mean={stats['step2_rate_mean']:.3f}")
    log.info(f"  Sanity flag rate: {summary['sanity']['flag_rate']:.3f}")
    log.info("=" * 60)

    # ---- Check Step 2 activation diagnostic ----
    reg_stats = summary["session_stats"].get("regular_hours", {})
    if reg_stats.get("step2_rate_mean", 0) > 0.30:
        log.warning(
            "Step 2 fires > 30% during regular hours "
            f"({reg_stats['step2_rate_mean']:.3f}). "
            "Ambiguity threshold may be too wide."
        )

    # ---- Write results ----
    # Strip window_amb_rates from full results (too large for JSON)
    results_for_disk = []
    for r in all_results:
        r_copy = dict(r)
        r_copy.pop("window_amb_rates", None)
        r_copy.pop("traceback", None)
        results_for_disk.append(r_copy)

    write_json_atomic(results_for_disk, RESULTS_DIR / "phase_b_full_results.json")
    write_json_atomic(summary, RESULTS_DIR / "phase_b_summary.json")

    # ---- Write calibrated configs ----
    lee_ready_config = generate_lee_ready_config(summary["session_stats"])
    write_json_atomic(lee_ready_config, CONFIG_DIR / "lee_ready_thresholds.json")
    log.info(f"Calibrated lee_ready_thresholds.json: {json.dumps(lee_ready_config, indent=2)}")

    q_bar_config = generate_q_bar_config(summary["q_bar_tiers"])
    write_json_atomic(q_bar_config, CONFIG_DIR / "q_bar_tiers.json")
    log.info(f"Calibrated q_bar_tiers.json: {json.dumps(q_bar_config, indent=2)}")

    # ---- Cleanup checkpoints ----
    cleanup_checkpoints()
    log.info("Phase B calibration complete.")


if __name__ == "__main__":
    main()
