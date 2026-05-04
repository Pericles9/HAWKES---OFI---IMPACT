"""
Phase C -- Price Impact Bridge Calibration (Iteration 2)

Reformulated 2026-03-21: OFI impact prediction replaced with burst magnitude
gate after R^2 < 0.001 finding. Per-event processing from iter 1 is reused;
this iteration only re-runs the aggregation step.

Steps:
  0. Pre-calibration checks (test split assertion)
  1. Load per-event results from iter 1 (or re-run per-event processing)
  2. Gate 3 threshold calibration (K_tier sweep, V_min selection)
  3. perm_frac calibration per tier (OLS dm60 on dm5)
  4. EXIT 2 subcritical threshold
  5. Visual deliverables

Writes to:
  config/price_impact_bridge_params.json
  config/exit2_subcritical_threshold.json
  results/phase_c/phase_c_iter2_summary.json
  results/phase_c/gate3_threshold_sweep.png
  results/phase_c/activity_qualifier_analysis.png
  results/phase_c/perm_frac_distributions.png

Usage:
    cd d:\\Trading Research\\hawkes-ofi-impact
    python -m calibration.phase_c_impact --from-results
    python -m calibration.phase_c_impact [--max-events N] [--resume] [--workers N]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import re
import shutil
import sys
import tempfile
import time
import traceback as tb_module
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Project imports ────────────────────────────────────────────────────

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.schemas.mom_db import FILTERED_DIR, CONFIG_DIR, NS_PER_SECOND
from data.loaders.trades import load_trades, list_events, _et_offset_ns
from data.loaders.quotes import load_quotes
from core.hawkes.engine import HawkesEngine, hawkes_replay_fixed_beta
from core.ofi.trade_ofi import compute_trade_ofi
from core.impact.price_impact_bridge import (
    PriceImpactBridge,
    CalibrationResult,
    ols_slope_r2,
    _compute_spread_derivative,
    _is_clean_event,
)

# ── Constants ──────────────────────────────────────────────────────────

PHASE_NAME = "phase_c_impact"
CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "checkpoints"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "phase_c"
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"

# Spread tier boundaries (as fraction of price)
TIER_TIGHT_MAX = 0.005    # < 0.5%
TIER_MEDIUM_MAX = 0.02    # 0.5% - 2%

# Session boundaries
PRE_MARKET_END = 9.5
POST_MARKET_START = 16.0

CHECKPOINT_INTERVAL = 100

# E_min for event cleanliness — relative threshold
# With K=1 beta~1352, E(t) drops to 1.0 between individual trades (kernel
# timescale ~0.7ms).  Absolute thresholds near 1.0 misclassify nearly all
# events as multi-burst.  Use a relative threshold: E_min = max(E_peak * frac, floor).
E_MIN_RELATIVE_FRAC = 0.05   # 5% of E_peak
E_MIN_FLOOR = 5.0             # absolute minimum (well above baseline=1.0)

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
    violations = [d for d in event_dates if d is not None and d >= boundary_date]
    if violations:
        raise ValueError(
            f"TEST SPLIT VIOLATION: {len(violations)} events at or after "
            f"holdout boundary {boundary_date}."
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


# ── Config backup & atomic write ──────────────────────────────────────


def backup_config(config_filename: str, iteration: int = 1) -> None:
    src = CONFIG_DIR / config_filename
    if not src.exists():
        return
    backup_name = f"{src.stem}_phase_c_iter{iteration}.json"
    dst = src.parent / backup_name
    shutil.copy2(src, dst)
    log.info(f"Config backed up: {src} -> {dst}")


def write_json_atomic(data, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=output_path.parent, suffix=".tmp", delete=False
    ) as f:
        json.dump(data, f, indent=2)
        tmp_path = Path(f.name)
    os.replace(str(tmp_path), str(output_path))
    log.info(f"Written: {output_path}")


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


# ── Burst time detection (price-based) ────────────────────────────────


def find_price_burst_time(
    quote_ts_ns: np.ndarray,   # int64
    bid_prices: np.ndarray,    # float64
    ask_prices: np.ndarray,    # float64
    window_sec: float = 30.0,
) -> np.int64:
    """Find the midpoint of the steepest rolling mid-price move.

    Scans through quotes looking for the `window_sec`-second window with the
    largest absolute mid-price change.  Returns the MIDPOINT timestamp of
    that window (start + window/2), so OFI has history and the measurement
    is centered on the period of fastest price change.
    """
    mids = (bid_prices + ask_prices) / 2.0
    valid = mids > 0
    n = len(quote_ts_ns)

    if np.sum(valid) < 2:
        return np.int64(quote_ts_ns[0])

    window_ns = np.int64(int(window_sec * 1e9))
    half_window_ns = window_ns // 2
    best_abs_change = 0.0
    best_start_t = np.int64(quote_ts_ns[0])

    # Sliding-window O(N) scan
    j = 0
    for i in range(n):
        if not valid[i]:
            continue
        target = quote_ts_ns[i] + window_ns
        # Advance j to the end of the window
        while j < n - 1 and quote_ts_ns[j] < target:
            j += 1
        if not valid[j]:
            continue

        change = abs(mids[j] - mids[i])
        if change > best_abs_change:
            best_abs_change = change
            best_start_t = np.int64(quote_ts_ns[i])

    # Return midpoint of the best window
    midpoint_t = best_start_t + half_window_ns
    # Find nearest actual quote to the midpoint
    mid_idx = int(np.searchsorted(quote_ts_ns, midpoint_t, side="left"))
    mid_idx = min(mid_idx, n - 1)
    return np.int64(quote_ts_ns[mid_idx])


# ── Spread tier classification ─────────────────────────────────────────


def classify_spread_tier(median_spread_frac: float) -> str:
    if median_spread_frac < TIER_TIGHT_MAX:
        return "tight"
    elif median_spread_frac < TIER_MEDIUM_MAX:
        return "medium"
    else:
        return "wide"


# ── Per-event worker ───────────────────────────────────────────────────


def _process_event(args: dict) -> dict:
    """Process a single event: replay E(t), compute delta-mid, OFI, spread derivative.

    Returns a dict with all per-event quantities needed for regression.
    """
    ticker = args["ticker"]
    date = args["date"]
    mom_pct = args["mom_pct"]
    event_idx = args.get("event_idx", -1)
    hawkes_cfg = args["hawkes_cfg"]         # per-event fitted params
    hawkes_median = args["hawkes_median"]   # median params (fallback)
    q_bar_cfg = args["q_bar_cfg"]
    ofi_windows = args.get("ofi_windows", [10.0])

    try:
        # ── Load data ──────────────────────────────────────────────
        td = load_trades(ticker, date, mom_pct)
        if td.n_trades < 30:
            return {
                "ticker": ticker, "date": date, "event_idx": event_idx,
                "status": "skipped", "reason": "too few trades",
            }

        qd = load_quotes(ticker, date, mom_pct)
        if qd.n_quotes < 10:
            return {
                "ticker": ticker, "date": date, "event_idx": event_idx,
                "status": "skipped", "reason": "too few quotes",
            }

        # ── Spread tier ────────────────────────────────────────────
        mid = (qd.bid_prices + qd.ask_prices) / 2.0
        valid_mid = mid > 0
        if np.any(valid_mid):
            spread_frac = (
                qd.ask_prices[valid_mid] - qd.bid_prices[valid_mid]
            ) / mid[valid_mid]
            pos = spread_frac > 0
            median_spread_frac = float(np.median(spread_frac[pos])) if np.any(pos) else 0.0
        else:
            median_spread_frac = 0.0
        tier = classify_spread_tier(median_spread_frac)

        # Q_bar config for this tier
        tier_cfg = q_bar_cfg.get(tier, {})
        q_bar_fallback = tier_cfg.get("fallback", 200.0)
        q_bar_cap = tier_cfg.get("cap", 700.0)

        # ── Step 1: E(t) trajectory replay ─────────────────────────
        # Prepare sides array from trade classifier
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

        # Replay Hawkes to get E(t) trajectory (fixed beta — no adaptive scaling)
        # Use per-event fitted params if available, else fall back to median
        N = td.n_trades
        lam_buy_out = np.empty(N, dtype=np.float64)
        lam_sell_out = np.empty(N, dtype=np.float64)
        E_out = np.empty(N, dtype=np.float64)
        Edot_out = np.empty(N, dtype=np.float64)

        hc = hawkes_cfg if hawkes_cfg is not None else hawkes_median
        # Per-event params have 'final_params' sub-dict; median params are flat
        fp = hc.get("final_params", hc)

        hawkes_replay_fixed_beta(
            t_sec=td.t_sec,
            sides=sides,
            alpha_self_buy=fp["alpha_buy_self"],
            alpha_cross_buy=fp["alpha_buy_cross"],
            alpha_self_sell=fp["alpha_sell_self"],
            alpha_cross_sell=fp["alpha_sell_cross"],
            mu_buy=fp["mu_buy"],
            mu_sell=fp["mu_sell"],
            beta_mle=fp["beta"],
            rho_E=hc.get("rho", 0.9999),
            lam_buy_out=lam_buy_out,
            lam_sell_out=lam_sell_out,
            E_out=E_out,
            Edot_out=Edot_out,
        )

        # ── Find burst time (price-based) ────────────────────────
        # E(t) peak with K=1 beta~1352 finds the densest microsecond of
        # trade clustering across the entire day, NOT the momentum event.
        # Instead, find the steepest rolling mid-price move — this identifies
        # when the actual momentum event occurred.
        burst_t_ns = find_price_burst_time(
            qd.timestamps, qd.bid_prices, qd.ask_prices,
            window_sec=120.0,
        )
        # Map burst time to nearest trade index for E(t) lookup
        burst_trade_idx = int(np.searchsorted(td.timestamps, burst_t_ns, side="left"))
        burst_trade_idx = min(burst_trade_idx, N - 1)
        burst_t_sec = td.t_sec[burst_trade_idx]

        # Ensure burst is at least 10s into the session so OFI has history
        min_burst_sec = 10.0
        if burst_t_sec < min_burst_sec:
            shifted_idx = int(np.searchsorted(td.t_sec, min_burst_sec, side="left"))
            if shifted_idx < N:
                burst_trade_idx = shifted_idx
                burst_t_sec = td.t_sec[burst_trade_idx]
                burst_t_ns = td.timestamps[burst_trade_idx]

        # E(t) at burst time (for diagnostics and cleanliness)
        E_at_burst = float(E_out[burst_trade_idx])
        E_peak_val = float(np.max(E_out))  # global E peak (diagnostic only)

        # ── Step 2: Event cleanliness ──────────────────────────────
        # Use relative E_min based on E at burst time.
        e_times_rel = td.t_sec - burst_t_sec
        e_min = max(E_at_burst * E_MIN_RELATIVE_FRAC, E_MIN_FLOOR)
        is_clean = bool(_is_clean_event(
            E_out, e_times_rel, e_min, 5.0, 60.0,
        ))

        # ── Step 3: Delta-mid measurement (single-pass) ───────────
        # Find mid at burst time, burst+5s, burst+60s from quotes

        mid_at_burst = _find_mid_at_time(
            qd.timestamps, qd.bid_prices, qd.ask_prices, burst_t_ns,
        )
        mid_at_5s = _find_mid_at_time(
            qd.timestamps, qd.bid_prices, qd.ask_prices,
            burst_t_ns + 5 * NS_PER_SECOND,
        )
        mid_at_60s = _find_mid_at_time(
            qd.timestamps, qd.bid_prices, qd.ask_prices,
            burst_t_ns + 60 * NS_PER_SECOND,
        )

        delta_mid_5s = mid_at_5s - mid_at_burst if (
            np.isfinite(mid_at_5s) and np.isfinite(mid_at_burst)
        ) else np.nan
        delta_mid_60s = mid_at_60s - mid_at_burst if (
            np.isfinite(mid_at_60s) and np.isfinite(mid_at_burst)
        ) else np.nan

        # ── OFI at burst time ─────────────────────────────────────
        ofi_gate_at_burst = float(ofi_result.ofi_gate[burst_trade_idx])
        ofi_norm_at_burst = float(ofi_result.ofi_norm[burst_trade_idx])

        # ── OFI at burst for multiple windows ─────────────────────
        ofi_by_window = {}
        for win_sec in ofi_windows:
            ofi_r = compute_trade_ofi(
                trade_timestamps=td.timestamps,
                trade_prices=td.prices,
                trade_sizes=td.sizes.astype(np.float64),
                quote_timestamps=qd.timestamps,
                quote_bid_prices=qd.bid_prices,
                quote_ask_prices=qd.ask_prices,
                quote_bid_sizes=qd.bid_sizes.astype(np.float64),
                quote_ask_sizes=qd.ask_sizes.astype(np.float64),
                window_sec=win_sec,
                q_bar_fallback=q_bar_fallback,
                q_bar_winsorize_cap=q_bar_cap,
            )
            ofi_by_window[str(win_sec)] = float(ofi_r.ofi_gate[burst_trade_idx])

        # ── Spread derivative at burst ────────────────────────────
        spread_dot = float(_compute_spread_derivative(
            qd.timestamps.astype(np.int64),
            qd.bid_prices.astype(np.float64),
            qd.ask_prices.astype(np.float64),
            np.int64(int(burst_t_ns)),
            np.int64(10 * NS_PER_SECOND),
            np.int64(50_000_000),  # 50ms persistence
        ))

        # ── EXIT 2: E(t) exhaustion point ─────────────────────────
        # Find where E first drops below e_min after burst and stays there
        exhaustion_E = np.nan
        if burst_trade_idx < N - 1:
            below = False
            for j in range(burst_trade_idx + 1, N):
                if E_out[j] <= e_min:
                    if not below:
                        exhaustion_E = float(E_out[j])
                        below = True
                elif below:
                    # Recovered — take the last value before recovery
                    break

        # ── Sanity checks ─────────────────────────────────────────
        flags = []
        if E_peak_val < E_MIN_FLOOR:
            flags.append(f"Low E peak: {E_peak_val:.2f}")
        if not np.isfinite(delta_mid_5s):
            flags.append("delta_mid_5s is NaN")
        if not np.isfinite(delta_mid_60s):
            flags.append("delta_mid_60s is NaN")

        return {
            "ticker": ticker,
            "date": date,
            "event_idx": event_idx,
            "status": "success",
            "n_trades": td.n_trades,
            "n_quotes": qd.n_quotes,
            "tier": tier,
            "median_spread_frac": median_spread_frac,
            # E(t) trajectory
            "E_peak": E_peak_val,
            "E_at_burst": E_at_burst,
            "burst_trade_idx": burst_trade_idx,
            "e_min_used": e_min,
            "burst_t_sec": float(burst_t_sec),
            "is_clean": is_clean,
            # Delta-mid
            "delta_mid_5s": delta_mid_5s,
            "delta_mid_60s": delta_mid_60s,
            "mid_at_burst": mid_at_burst,
            # OFI
            "ofi_gate_at_burst": ofi_gate_at_burst,
            "ofi_norm_at_burst": ofi_norm_at_burst,
            "ofi_by_window": ofi_by_window,
            # Spread derivative
            "spread_dot": spread_dot,
            # EXIT 2
            "exhaustion_E": exhaustion_E,
            # Diagnostics
            "q_bar": float(ofi_result.q_bar),
            "ambiguity_rate": float(ofi_result.ambiguity_rate),
            "lambda_ref": N / max(td.t_sec[-1], 1.0) if N > 1 else 1.0,
            "n_base": float(hc.get("n_base", 0.0)),
            "sanity_flags": flags,
            "sanity_ok": len(flags) == 0,
        }

    except Exception as e:
        return {
            "ticker": ticker, "date": date, "event_idx": event_idx,
            "status": "error", "error": str(e),
            "traceback": tb_module.format_exc(),
        }


def _find_mid_at_time(
    quote_ts: np.ndarray, bids: np.ndarray, asks: np.ndarray, target_ns: int,
    max_search: int = 50,
) -> float:
    """Find mid price at or after target timestamp.

    Searches up to `max_search` quotes forward from the target to find
    one with valid bid/ask > 0.  Returns NaN if not found.
    """
    idx = np.searchsorted(quote_ts, target_ns, side="left")
    n = len(quote_ts)
    if idx >= n:
        idx = n - 1
    if idx < 0:
        return np.nan
    # Search forward for first valid quote
    for k in range(min(max_search, n - idx)):
        bid = bids[idx + k]
        ask = asks[idx + k]
        if bid > 0 and ask > 0:
            return (bid + ask) / 2.0
    return np.nan
    return (bid + ask) / 2.0


# ══════════════════════════════════════════════════════════════════════
# Aggregation and regression
# ══════════════════════════════════════════════════════════════════════


def load_iter1_results(results_path: Path) -> list[dict]:
    """Load per-event results from Phase C iter 1.

    Handles NaN values in JSON (replaced with null before parsing).
    """
    with open(results_path) as f:
        txt = f.read()
    txt = re.sub(r": NaN", ": null", txt)
    data = json.loads(txt)
    log.info(f"Loaded {len(data)} events from {results_path}")
    return data


def run_calibration(results: list[dict], val_start: str) -> dict:
    """Run Gate 3 + perm_frac calibration on per-event results.

    Returns dict with CalibrationResult, EXIT 2 config, summary, bridge.
    """
    success = [r for r in results if r.get("status") == "success"]
    log.info(f"Calibrating on {len(success)} successful events")

    # Build arrays from per-event results
    n = len(success)
    delta_mid_5s = np.array([
        r["delta_mid_5s"] if r["delta_mid_5s"] is not None else np.nan
        for r in success
    ])
    delta_mid_60s = np.array([
        r["delta_mid_60s"] if r["delta_mid_60s"] is not None else np.nan
        for r in success
    ])
    mid_at_burst = np.array([
        r["mid_at_burst"] if r["mid_at_burst"] is not None else np.nan
        for r in success
    ])
    median_spread_frac = np.array([
        r["median_spread_frac"] if r["median_spread_frac"] is not None else np.nan
        for r in success
    ])
    n_trades_arr = np.array([r["n_trades"] for r in success], dtype=np.float64)
    q_bar_arr = np.array([
        r["q_bar"] if r["q_bar"] is not None else 0.0
        for r in success
    ], dtype=np.float64)
    tiers = np.array([r["tier"] for r in success])
    is_clean = np.array([r.get("is_clean", True) for r in success])
    dates = np.array([r["date"] for r in success])

    # Derived arrays
    spread_at_burst = median_spread_frac * mid_at_burst  # dollars
    dollar_vol = n_trades_arr * q_bar_arr

    # -- Outlier filter --
    # Remove events with extreme delta_mid values (data quality issues:
    # warrants, preferred shares with $100K mid prices, impossible moves).
    # Two-layer filter:
    #   1. Absolute: |dm5| > $50 or |dm60| > $100 (P99 is $4.75 / $6.50)
    #   2. Fractional: |dm5/mid| > 0.50 (50% in 5s is extreme)
    abs_dm5 = np.abs(delta_mid_5s)
    abs_dm60 = np.abs(delta_mid_60s)
    with np.errstate(divide='ignore', invalid='ignore'):
        dm5_frac = abs_dm5 / np.where(mid_at_burst > 0, mid_at_burst, np.nan)

    outlier_mask = (
        (abs_dm5 > 50.0) | (abs_dm60 > 100.0) |
        (dm5_frac > 0.50)
    )
    n_outliers = int(np.sum(outlier_mask & np.isfinite(delta_mid_5s)))
    if n_outliers > 0:
        log.warning(
            f"Filtering {n_outliers} events with extreme delta_mid "
            f"(|dm5|>$50 or |dm60|>$100 or |dm5/mid|>50%)"
        )
        # Set outlier dm values to NaN so OLS ignores them
        delta_mid_5s[outlier_mask] = np.nan
        delta_mid_60s[outlier_mask] = np.nan

    # Train/val split
    train_mask = np.array([d < val_start for d in dates], dtype=bool)
    log.info(
        f"Train: {int(np.sum(train_mask))}, "
        f"Val: {int(np.sum(~train_mask))}, "
        f"Clean: {int(np.sum(is_clean))}"
    )

    # -- Gate 3 + perm_frac calibration (training data only) --
    t_dm5 = delta_mid_5s[train_mask]
    t_dm60 = delta_mid_60s[train_mask]
    t_spread = spread_at_burst[train_mask]
    t_dv = dollar_vol[train_mask]
    t_tiers = tiers[train_mask]
    t_mid = mid_at_burst[train_mask]

    bridge = PriceImpactBridge(config_path="nonexistent.json")
    cal_result = bridge.calibrate(
        delta_mid_5s=t_dm5,
        delta_mid_60s=t_dm60,
        spread_at_burst=t_spread,
        dollar_vol=t_dv,
        tiers=t_tiers,
        mid_at_burst=t_mid,
        k_candidates=(0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0),
        v_min_candidates=(0, 25000, 50000, 100000, 200000, 500000),
    )
    cal_result.calibration_date = time.strftime("%Y-%m-%d")
    cal_result.n_events_success = int(np.sum(train_mask))

    # -- Validation: Gate 3 pass rates on held-out data --
    val_gate3_rates = {}
    for tier in ["tight", "medium", "wide"]:
        val_mask = (~train_mask) & (tiers == tier) & np.isfinite(delta_mid_5s)
        n_val = int(np.sum(val_mask))
        if n_val < 5:
            val_gate3_rates[tier] = {"n": n_val, "pass_rate": 0.0,
                                      "same_dir_rate": 0.0, "amp_rate": 0.0}
            continue
        n_pass = 0
        pass_dm5 = []
        pass_dm60 = []
        for j in np.where(val_mask)[0]:
            passes = bridge.check_gate3(
                delta_mid_5s[j], spread_at_burst[j], dollar_vol[j], tiers[j],
            )
            if passes:
                n_pass += 1
                pass_dm5.append(delta_mid_5s[j])
                pass_dm60.append(delta_mid_60s[j])
        pass_rate = n_pass / n_val if n_val > 0 else 0.0

        # Same-dir and amplification on val gate passes
        same_dir = 0.0
        amp = 0.0
        if len(pass_dm5) >= 3:
            pf_val = np.array(pass_dm60) / np.where(
                np.abs(pass_dm5) > 1e-10, pass_dm5, np.nan,
            )
            pf_valid = pf_val[np.isfinite(pf_val)]
            if len(pf_valid) >= 3:
                same_dir = float(np.mean(pf_valid > 0))
                amp = float(np.mean(pf_valid > 1.0))
        val_gate3_rates[tier] = {
            "n": n_val, "n_pass": n_pass, "pass_rate": pass_rate,
            "same_dir_rate": same_dir, "amp_rate": amp,
        }
    log.info(f"Validation Gate 3 rates: {val_gate3_rates}")

    # -- Validation: perm_frac on held-out data --
    val_perm_frac = {}
    for tier in ["tight", "medium", "wide"]:
        val_mask = (~train_mask) & (tiers == tier)
        val_mask &= np.isfinite(delta_mid_5s) & np.isfinite(delta_mid_60s)
        if np.sum(val_mask) >= 5:
            slope, r2, nn = ols_slope_r2(delta_mid_5s[val_mask], delta_mid_60s[val_mask])
            val_perm_frac[tier] = {
                "slope": float(slope) if np.isfinite(slope) else np.nan,
                "r2": float(r2) if np.isfinite(r2) else 0.0,
                "n": int(nn),
            }
        else:
            val_perm_frac[tier] = {"slope": np.nan, "r2": 0.0, "n": int(np.sum(val_mask))}
    log.info(f"Validation perm_frac: {val_perm_frac}")

    # -- EXIT 2 subcritical threshold --
    exhaustion_vals = []
    for r in success:
        e_val = r.get("exhaustion_E")
        if r.get("is_clean") and e_val is not None and np.isfinite(e_val):
            exhaustion_vals.append(e_val)

    exit2_cfg = {
        "calibration_date": time.strftime("%Y-%m-%d"),
        "method": "burst_exhaustion_25th_percentile",
        "n_burst_events_used": len(exhaustion_vals),
    }
    if len(exhaustion_vals) >= 10:
        arr = np.array(exhaustion_vals)
        exit2_cfg["exhaustion_threshold_e"] = float(np.percentile(arr, 25))
        exit2_cfg["exhaustion_distribution_percentiles"] = {
            "5th": float(np.percentile(arr, 5)),
            "25th": float(np.percentile(arr, 25)),
            "50th": float(np.percentile(arr, 50)),
            "75th": float(np.percentile(arr, 75)),
            "95th": float(np.percentile(arr, 95)),
        }
    else:
        exit2_cfg["exhaustion_threshold_e"] = 1.0
        exit2_cfg["exhaustion_distribution_percentiles"] = {}
        log.warning(f"Only {len(exhaustion_vals)} exhaustion values. Default EXIT 2 threshold.")

    # -- OFI directional confirmation stats --
    ofi_sign_agreement = {}
    for tier in ["tight", "medium", "wide"]:
        t_mask = (tiers == tier) & np.isfinite(delta_mid_5s)
        ofi_gate_arr = np.array([
            r["ofi_gate_at_burst"] if r["ofi_gate_at_burst"] is not None else 0.0
            for r in success
        ])
        both_nonzero = t_mask & (np.abs(delta_mid_5s) > 1e-10) & (np.abs(ofi_gate_arr) > 1e-10)
        if np.sum(both_nonzero) >= 5:
            same = np.sign(ofi_gate_arr[both_nonzero]) == np.sign(delta_mid_5s[both_nonzero])
            ofi_sign_agreement[tier] = float(np.mean(same))
        else:
            ofi_sign_agreement[tier] = np.nan

    # -- Build summary --
    n_errors = sum(1 for r in results if r.get("status") == "error")
    n_skipped = sum(1 for r in results if r.get("status") == "skipped")
    n_sanity_flags = sum(1 for r in success if not r.get("sanity_ok", True))

    tier_counts = {}
    for tier in ["tight", "medium", "wide"]:
        mask_t = tiers == tier
        mask_c = mask_t & is_clean
        tier_counts[tier] = {
            "total": int(np.sum(mask_t)),
            "clean": int(np.sum(mask_c)),
            "clean_frac": float(np.sum(mask_c) / max(np.sum(mask_t), 1)),
        }

    summary = {
        "iteration": 2,
        "description": "Gate 3 reformulated: burst magnitude + activity qualifier",
        "n_total": len(results),
        "n_success": len(success),
        "n_skipped": n_skipped,
        "n_errors": n_errors,
        "n_sanity_flags": n_sanity_flags,
        "tier_counts": tier_counts,
        "gate3_calibration": {},
        "perm_frac_calibration": {},
        "validation_gate3": val_gate3_rates,
        "validation_perm_frac": val_perm_frac,
        "ofi_sign_agreement": ofi_sign_agreement,
        "exit2_threshold": exit2_cfg,
        "v_min": cal_result.v_min,
    }

    for tier in ["tight", "medium", "wide"]:
        tp = cal_result.tier_params.get(tier)
        if tp is not None:
            summary["gate3_calibration"][tier] = {
                "k_tier": tp.k_tier,
                "pass_rate": tp.pass_rate,
                "same_dir_rate": tp.same_dir_rate,
                "amplification_rate": tp.amplification_rate,
                "n_events": tp.n_events,
            }
            summary["perm_frac_calibration"][tier] = {
                "slope": tp.perm_frac,
                "r2": tp.perm_frac_r2,
                "n_events": tp.perm_frac_n,
            }

    # Store arrays for visual deliverables
    return {
        "cal_result": cal_result,
        "exit2_cfg": exit2_cfg,
        "summary": summary,
        "bridge": bridge,
        # Arrays for plots
        "_arrays": {
            "delta_mid_5s": delta_mid_5s,
            "delta_mid_60s": delta_mid_60s,
            "spread_at_burst": spread_at_burst,
            "dollar_vol": dollar_vol,
            "tiers": tiers,
            "train_mask": train_mask,
        },
    }


# ======================================================================
# Visual deliverables
# ======================================================================


TIER_COLORS = {"tight": "#2196F3", "medium": "#FF9800", "wide": "#4CAF50"}


def plot_gate3_threshold_sweep(arrays: dict, bridge: PriceImpactBridge,
                                output_path: Path) -> None:
    """Plot 1: Pass rate and same-dir rate vs K_tier per tier."""
    dm5 = arrays["delta_mid_5s"]
    spread = arrays["spread_at_burst"]
    dv = arrays["dollar_vol"]
    tiers = arrays["tiers"]
    train_mask = arrays["train_mask"]
    dm60 = arrays["delta_mid_60s"]
    v_min = bridge._v_min

    k_range = np.arange(0.25, 4.1, 0.25)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
    fig.suptitle("Gate 3 Threshold Sweep: Pass Rate & Same-Dir Rate vs K_tier", fontsize=13)

    for ax_idx, tier in enumerate(["tight", "medium", "wide"]):
        ax = axes[ax_idx]
        t_mask = train_mask & (tiers == tier) & np.isfinite(dm5)
        n_tier = int(np.sum(t_mask))
        if n_tier < 10:
            ax.set_title(f"{tier} (n={n_tier})")
            continue

        abs_dm5_t = np.abs(dm5[t_mask])
        spread_t = spread[t_mask]
        dv_t = dv[t_mask]
        dm5_t = dm5[t_mask]
        dm60_t = dm60[t_mask]

        pass_rates = []
        same_dir_rates = []
        amp_rates = []

        for k in k_range:
            gate = (abs_dm5_t > k * spread_t) & (dv_t >= v_min)
            n_pass = int(np.sum(gate))
            pr = n_pass / n_tier
            pass_rates.append(pr)

            if n_pass >= 3:
                with np.errstate(divide='ignore', invalid='ignore'):
                    pf = np.where(np.abs(dm5_t[gate]) > 1e-10,
                                  dm60_t[gate] / dm5_t[gate], np.nan)
                pf_valid = pf[np.isfinite(pf)]
                sd = float(np.mean(pf_valid > 0)) if len(pf_valid) >= 3 else 0.0
                amp = float(np.mean(pf_valid > 1.0)) if len(pf_valid) >= 3 else 0.0
            else:
                sd = 0.0
                amp = 0.0
            same_dir_rates.append(sd)
            amp_rates.append(amp)

        ax.plot(k_range, pass_rates, 'o-', color=TIER_COLORS[tier],
                label="Pass rate", linewidth=2, markersize=4)
        ax.plot(k_range, same_dir_rates, 's--', color='#E91E63',
                label="Same-dir rate", linewidth=2, markersize=4)
        ax.plot(k_range, amp_rates, '^:', color='#9C27B0',
                label="Amplification rate", linewidth=2, markersize=4)

        # Mark selected K
        tp = bridge._tier_params.get(tier)
        if tp is not None:
            ax.axvline(tp.k_tier, color='red', linestyle='--', alpha=0.7,
                       label=f"Selected K={tp.k_tier}")

        ax.axhline(0.65, color='gray', linestyle=':', alpha=0.5, label="same_dir=0.65")
        ax.set_title(f"{tier} (n={n_tier})")
        ax.set_xlabel("K_tier")
        ax.set_ylabel("Rate")
        ax.legend(fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Plot saved: {output_path}")


def plot_activity_qualifier(arrays: dict, bridge: PriceImpactBridge,
                             output_path: Path) -> None:
    """Plot 2: Amplification rate vs dollar_vol (continuous, per tier)."""
    dm5 = arrays["delta_mid_5s"]
    dm60 = arrays["delta_mid_60s"]
    dv = arrays["dollar_vol"]
    tiers = arrays["tiers"]
    train_mask = arrays["train_mask"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Activity Qualifier: Amplification Rate vs Dollar Volume", fontsize=13)

    for ax_idx, tier in enumerate(["tight", "medium", "wide"]):
        ax = axes[ax_idx]
        t_mask = train_mask & (tiers == tier) & np.isfinite(dm5) & np.isfinite(dm60)
        n_tier = int(np.sum(t_mask))
        if n_tier < 20:
            ax.set_title(f"{tier} (n={n_tier})")
            continue

        dm5_t = dm5[t_mask]
        dm60_t = dm60[t_mask]
        dv_t = dv[t_mask]

        # Per-event perm_frac
        with np.errstate(divide='ignore', invalid='ignore'):
            pf = np.where(np.abs(dm5_t) > 1e-10, dm60_t / dm5_t, np.nan)

        valid = np.isfinite(pf)
        if np.sum(valid) < 20:
            ax.set_title(f"{tier} (valid pf n={int(np.sum(valid))})")
            continue

        dv_valid = dv_t[valid]
        pf_valid = pf[valid]

        # Rolling amplification rate: sort by dollar_vol, rolling window
        sort_idx = np.argsort(dv_valid)
        dv_sorted = dv_valid[sort_idx]
        pf_sorted = pf_valid[sort_idx]

        win = max(50, len(dv_sorted) // 10)
        amp_rolling = np.array([
            np.mean(pf_sorted[max(0, i - win // 2):i + win // 2] > 1.0)
            for i in range(len(pf_sorted))
        ])
        same_dir_rolling = np.array([
            np.mean(pf_sorted[max(0, i - win // 2):i + win // 2] > 0)
            for i in range(len(pf_sorted))
        ])

        ax.plot(dv_sorted, amp_rolling, '-', color='#9C27B0',
                label=f"Amplification (win={win})", linewidth=1.5, alpha=0.8)
        ax.plot(dv_sorted, same_dir_rolling, '-', color='#E91E63',
                label=f"Same-dir (win={win})", linewidth=1.5, alpha=0.8)

        # Mark V_min
        if bridge._v_min > 0:
            ax.axvline(bridge._v_min, color='red', linestyle='--', alpha=0.7,
                       label=f"V_min={bridge._v_min:.0f}")

        ax.set_title(f"{tier} (n={int(np.sum(valid))})")
        ax.set_xlabel("Dollar Volume")
        ax.set_ylabel("Rate")
        ax.set_xscale("log")
        ax.legend(fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Plot saved: {output_path}")


def plot_perm_frac_distributions(arrays: dict, cal_result: CalibrationResult,
                                  output_path: Path) -> None:
    """Plot 3: perm_frac distribution per tier with same-dir/amp rates."""
    dm5 = arrays["delta_mid_5s"]
    dm60 = arrays["delta_mid_60s"]
    tiers = arrays["tiers"]
    train_mask = arrays["train_mask"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Per-Event perm_frac Distribution by Tier", fontsize=13)

    for ax_idx, tier in enumerate(["tight", "medium", "wide"]):
        ax = axes[ax_idx]
        t_mask = train_mask & (tiers == tier) & np.isfinite(dm5) & np.isfinite(dm60)
        n_tier = int(np.sum(t_mask))
        if n_tier < 10:
            ax.set_title(f"{tier} (n={n_tier})")
            continue

        dm5_t = dm5[t_mask]
        dm60_t = dm60[t_mask]

        with np.errstate(divide='ignore', invalid='ignore'):
            pf = np.where(np.abs(dm5_t) > 1e-10, dm60_t / dm5_t, np.nan)
        pf_valid = pf[np.isfinite(pf)]

        # Clip for visualization
        pf_clipped = np.clip(pf_valid, -5, 10)

        ax.hist(pf_clipped, bins=60, color=TIER_COLORS[tier], alpha=0.7,
                edgecolor='white', linewidth=0.5)
        ax.axvline(0, color='black', linestyle='-', alpha=0.5, linewidth=1)
        ax.axvline(1.0, color='red', linestyle='--', alpha=0.7,
                   label="perm_frac=1.0")

        # Stats
        same_dir = float(np.mean(pf_valid > 0))
        amp_rate = float(np.mean(pf_valid > 1.0))
        tp = cal_result.tier_params.get(tier)
        ols_slope = tp.perm_frac if tp is not None else np.nan

        stats_text = (
            f"n={len(pf_valid)}\n"
            f"OLS slope={ols_slope:.3f}\n"
            f"Same-dir={same_dir:.1%}\n"
            f"Amp rate={amp_rate:.1%}\n"
            f"Median={np.median(pf_valid):.3f}"
        )
        ax.text(0.97, 0.97, stats_text, transform=ax.transAxes,
                fontsize=9, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        ax.set_title(f"{tier}")
        ax.set_xlabel("perm_frac (dm60/dm5)")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Plot saved: {output_path}")


# ══════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="Phase C: Price Impact Bridge Calibration (Iteration 2)"
    )
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--from-results", action="store_true",
        help="Skip per-event processing; load existing phase_c_full_results.json"
    )
    args = parser.parse_args()

    # ── Step 0: Pre-calibration checks ─────────────────────────────
    log.info("=== Phase C Iteration 2: Burst Magnitude Gate Calibration ===")

    # Load holdout boundary for train/val split
    with open(CONFIG_DIR / "holdout_boundary.json") as f:
        holdout = json.load(f)
    val_start = holdout["val_split_start_date"]
    test_start = holdout["test_split_start_date"]
    log.info(f"Val start: {val_start}, Test start: {test_start}")

    # ── Config backup ──────────────────────────────────────────────
    backup_config("price_impact_bridge_params.json", iteration=2)
    backup_config("exit2_subcritical_threshold.json", iteration=2)

    if args.from_results:
        # ── Load existing per-event results ────────────────────────
        results_path = RESULTS_DIR / "phase_c_full_results.json"
        if not results_path.exists():
            log.error(f"{results_path} not found. Run full Phase C first.")
            sys.exit(1)
        completed_results = load_iter1_results(results_path)

        # Test split assertion
        event_dates = [
            r["date"] for r in completed_results
            if r.get("date") is not None
        ]
        assert_test_split_not_touched(event_dates)
        log.info("Test split assertion passed")

        t_start = time.time()
    else:
        # ── Full per-event processing (same as iter 1) ────────────
        # Load median Hawkes params (fallback)
        hawkes_path = CONFIG_DIR / "hawkes_params.json"
        if not hawkes_path.exists():
            log.error("config/hawkes_params.json not found. Run Phase A first.")
            sys.exit(1)
        with open(hawkes_path) as f:
            hawkes_median = json.load(f)
        log.info(f"Loaded median Hawkes params: beta={hawkes_median['beta']:.1f}")

        # Load per-event Phase A fitted params
        phase_a_results_path = (
            Path(__file__).resolve().parent.parent
            / "results" / "phase_a" / "production_fit_results.json"
        )
        per_event_params = {}
        if phase_a_results_path.exists():
            with open(phase_a_results_path) as f:
                phase_a_results = json.load(f)
            for r in phase_a_results:
                if r.get("status") == "success" and "final_params" in r:
                    key = (r["ticker"], r["date"])
                    per_event_params[key] = r
            log.info(f"Loaded {len(per_event_params)} per-event Hawkes params from Phase A")
        else:
            log.warning("Phase A per-event results not found. Using median params for all events.")

        # Load Q_bar tiers
        qbar_path = CONFIG_DIR / "q_bar_tiers.json"
        if not qbar_path.exists():
            log.error("config/q_bar_tiers.json not found. Run Phase B first.")
            sys.exit(1)
        with open(qbar_path) as f:
            q_bar_cfg = json.load(f)
        log.info("Loaded Q_bar tiers config")

        # List all events (training + validation, not test)
        all_events = list_events(min_mom=50.0, require_date=True)
        events = [
            e for e in all_events
            if e["date"] is not None and e["date"] < test_start
        ]
        log.info(f"Total events (train+val): {len(events)}")

        # Test split assertion
        event_dates = [e["date"] for e in events if e["date"] is not None]
        assert_test_split_not_touched(event_dates)
        log.info("Test split assertion passed")

        if args.max_events is not None:
            events = events[:args.max_events]
            log.info(f"Limited to {len(events)} events (--max-events)")

        # Checkpoint resume
        start_idx = 0
        completed_results = []
        if args.resume:
            checkpoint = load_latest_checkpoint()
            if checkpoint is not None:
                start_idx, state = checkpoint
                completed_results = state.get("results", [])
                log.info(f"Resuming from event {start_idx} with {len(completed_results)} results")

        ofi_windows = [5.0, 10.0, 20.0, 30.0]
        remaining_events = events[start_idx:]
        log.info(f"Processing {len(remaining_events)} events with {args.workers} workers")

        work_items = []
        n_with_per_event = 0
        for i, ev in enumerate(remaining_events, start=start_idx):
            key = (ev["ticker"], ev["date"])
            event_hawkes = per_event_params.get(key, None)
            if event_hawkes is not None:
                n_with_per_event += 1
            work_items.append({
                "ticker": ev["ticker"],
                "date": ev["date"],
                "mom_pct": ev["mom_pct"],
                "event_idx": i,
                "hawkes_cfg": event_hawkes,
                "hawkes_median": hawkes_median,
                "q_bar_cfg": q_bar_cfg,
                "ofi_windows": ofi_windows,
            })
        log.info(
            f"Per-event Hawkes params matched: {n_with_per_event}/{len(work_items)} "
            f"({100 * n_with_per_event / max(len(work_items), 1):.1f}%)"
        )

        t_start = time.time()
        n_completed = len(completed_results)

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
                        "ticker": item["ticker"], "date": item["date"],
                        "event_idx": item["event_idx"],
                        "status": "error", "error": str(e),
                        "traceback": tb_module.format_exc(),
                    }

                completed_results.append(result)
                n_completed += 1

                if result["status"] == "error":
                    log.error(
                        f"Event {result.get('event_idx', '?')} "
                        f"{result['ticker']} {result['date']} FAILED: "
                        f"{result.get('error', 'unknown')}"
                    )
                elif result["status"] == "success":
                    clean_str = "CLEAN" if result["is_clean"] else "MULTI"
                    log.info(
                        f"Event {result['event_idx']} {result['ticker']} "
                        f"{result['date']} | tier={result['tier']} | "
                        f"burst_t={result['burst_t_sec']:.0f}s | "
                        f"E@burst={result.get('E_at_burst',0):.1f} | {clean_str} | "
                        f"dm5={result['delta_mid_5s']:.4f} | "
                        f"ofi={result['ofi_gate_at_burst']:.1f}"
                    )

                if n_completed % CHECKPOINT_INTERVAL == 0:
                    save_checkpoint(n_completed, {"results": completed_results})
                    log_progress(n_completed, len(events), t_start)

    # ── Run calibration (both modes converge here) ─────────────────
    log.info("=== Running Gate 3 + perm_frac calibration ===")
    reg = run_calibration(completed_results, val_start)
    cal_result = reg["cal_result"]
    bridge = reg["bridge"]
    summary = reg["summary"]
    exit2_cfg = reg["exit2_cfg"]
    arrays = reg["_arrays"]

    # ── Log key results ────────────────────────────────────────────
    log.info(f"  V_min (activity qualifier): {cal_result.v_min:.0f}")
    for tier in ["tight", "medium", "wide"]:
        tp = cal_result.tier_params.get(tier)
        if tp is not None:
            log.info(
                f"  {tier}: K={tp.k_tier:.2f} "
                f"pass_rate={tp.pass_rate:.3f} "
                f"same_dir={tp.same_dir_rate:.3f} "
                f"amp={tp.amplification_rate:.3f} "
                f"perm_frac={tp.perm_frac:.3f} (R2={tp.perm_frac_r2:.4f}) "
                f"n={tp.n_events}"
            )

    log.info(
        f"  EXIT 2 threshold: {exit2_cfg.get('exhaustion_threshold_e', 'N/A')} "
        f"(n={exit2_cfg['n_burst_events_used']})"
    )

    # ── Sanity checks ──────────────────────────────────────────────
    sanity_warnings = []
    for tier in ["tight", "medium", "wide"]:
        tp = cal_result.tier_params.get(tier)
        if tp is None:
            continue
        # perm_frac > 1 is expected (momentum amplification), but < 0 is a red flag
        if tp.perm_frac < 0.0:
            sanity_warnings.append(
                f"SANITY: {tier} perm_frac={tp.perm_frac:.3f} < 0 (mean reversion)"
            )
        if tp.same_dir_rate < 0.50:
            sanity_warnings.append(
                f"SANITY: {tier} same_dir_rate={tp.same_dir_rate:.3f} < 0.50"
            )
        # Validation check
        val_g3 = summary["validation_gate3"].get(tier, {})
        val_sd = val_g3.get("same_dir_rate", 0)
        if val_sd > 0 and val_sd < 0.50:
            sanity_warnings.append(
                f"SANITY: {tier} val same_dir_rate={val_sd:.3f} < 0.50"
            )

    for w in sanity_warnings:
        log.warning(w)
    summary["sanity_warnings"] = sanity_warnings

    # ── Visual deliverables ────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    plot_gate3_threshold_sweep(
        arrays, bridge,
        RESULTS_DIR / "gate3_threshold_sweep.png",
    )
    plot_activity_qualifier(
        arrays, bridge,
        RESULTS_DIR / "activity_qualifier_analysis.png",
    )
    plot_perm_frac_distributions(
        arrays, cal_result,
        RESULTS_DIR / "perm_frac_distributions.png",
    )

    # ── Write outputs ──────────────────────────────────────────────
    # Config: price_impact_bridge_params.json
    config_data = bridge.save_config(cal_result)
    write_json_atomic(config_data, CONFIG_DIR / "price_impact_bridge_params.json")

    # Config: exit2_subcritical_threshold.json
    write_json_atomic(exit2_cfg, CONFIG_DIR / "exit2_subcritical_threshold.json")

    # Results
    write_json_atomic(summary, RESULTS_DIR / "phase_c_iter2_summary.json")

    if not args.from_results:
        # Only write full results if we re-processed (don't overwrite iter 1)
        serializable_results = []
        for r in completed_results:
            sr = {k: v for k, v in r.items() if k != "traceback"}
            for k, v in sr.items():
                if isinstance(v, (np.floating, np.integer)):
                    sr[k] = float(v) if isinstance(v, np.floating) else int(v)
                elif isinstance(v, np.bool_):
                    sr[k] = bool(v)
            serializable_results.append(sr)
        write_json_atomic(serializable_results, RESULTS_DIR / "phase_c_full_results.json")
        cleanup_checkpoints()

    elapsed = time.time() - t_start
    log.info(
        f"=== Phase C iter 2 calibration complete in {elapsed:.1f}s ==="
    )
    log.info(f"  {summary['n_success']} successful events")
    log.info(f"  Config written: config/price_impact_bridge_params.json")
    log.info(f"  Config written: config/exit2_subcritical_threshold.json")
    log.info(f"  Summary: results/phase_c/phase_c_iter2_summary.json")
    log.info(f"  Plots: results/phase_c/*.png")


if __name__ == "__main__":
    main()
