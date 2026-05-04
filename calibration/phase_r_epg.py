#!/usr/bin/env python3
"""
Phase R -- Event Participation Gate Research
=============================================
Analyzes lambda_hat crossing distribution, dollar volume intensity decay,
correlation breakdown, continuation events, and pre-market viability.

Writes to: results/epg/
Reads from: training split only (dates < val_split_start_date)
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import pickle
import re
import sys
import tempfile
import time
import traceback as tb_module
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy import stats as sp_stats

# ── Project imports ────────────────────────────────────────────────────

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.schemas.mom_db import FILTERED_DIR, CONFIG_DIR, NS_PER_SECOND
from data.loaders.trades import load_trades, list_events, _et_offset_ns
from data.loaders.quotes import load_quotes
from core.hawkes.engine import hawkes_replay_fixed_beta
from core.ofi.trade_ofi import compute_trade_ofi

# ── Constants ──────────────────────────────────────────────────────────

PHASE_NAME = "phase_r_epg"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "epg"
CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "checkpoints"
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"

K_VALUES = [3, 5, 10, 20]
HALF_LIVES_SEC = [120, 300, 600]  # 2m, 5m, 10m
PEAK_THRESHOLDS = [0.80, 0.65, 0.50]
CORRELATION_WINDOW_SEC = 30
LN2 = math.log(2)

TIER_TIGHT_MAX = 0.005
TIER_MEDIUM_MAX = 0.02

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
            logging.StreamHandler(),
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


# ── Utilities ──────────────────────────────────────────────────────────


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


def find_mid_at_time(
    quote_ts_ns: np.ndarray, bids: np.ndarray, asks: np.ndarray,
    target_ns: int, max_search: int = 50,
) -> float:
    idx = int(np.searchsorted(quote_ts_ns, target_ns, side="left"))
    n = len(quote_ts_ns)
    if idx >= n:
        idx = n - 1
    if idx < 0:
        return np.nan
    for k in range(min(max_search, n - idx)):
        bid = bids[idx + k]
        ask = asks[idx + k]
        if bid > 0 and ask > 0:
            return (bid + ask) / 2.0
    return np.nan


def _timestamp_to_et_hour(ts_ns: int, date_str: str) -> float:
    et_offset = _et_offset_ns(date_str)
    year, month, day = (int(x) for x in date_str.split("-"))
    midnight_utc_ns = int(
        datetime(year, month, day, tzinfo=timezone.utc).timestamp()
    ) * NS_PER_SECOND
    ns_since_midnight_et = ts_ns - midnight_utc_ns - et_offset
    hour = ns_since_midnight_et / (3600.0 * NS_PER_SECOND)
    return hour


def load_phase_c_results(path: Path) -> list[dict]:
    with open(path) as f:
        txt = f.read()
    txt = re.sub(r": NaN", ": null", txt)
    txt = re.sub(r": Infinity", ": null", txt)
    txt = re.sub(r": -Infinity", ": null", txt)
    return json.loads(txt)


# ── Dollar volume intensity ───────────────────────────────────────────


def compute_lambda_v_series(
    t_sec: np.ndarray,
    prices: np.ndarray,
    sizes: np.ndarray,
    half_life_sec: float,
) -> np.ndarray:
    """Compute exponentially decaying dollar volume intensity at each trade.

    lambda_V(t_i) = lambda_V(t_{i-1}) * exp(-ln2 * dt / tau) + dv_i * (ln2 / tau)
    """
    n = len(t_sec)
    lv = np.zeros(n, dtype=np.float64)
    if n == 0:
        return lv
    rate_const = LN2 / half_life_sec
    dv_0 = float(prices[0]) * float(sizes[0])
    lv[0] = dv_0 * rate_const
    for i in range(1, n):
        dt = t_sec[i] - t_sec[i - 1]
        decay = math.exp(-LN2 * dt / half_life_sec) if dt > 0 else 1.0
        dv = float(prices[i]) * float(sizes[i])
        lv[i] = lv[i - 1] * decay + dv * rate_const
    return lv


# ── Worker function ───────────────────────────────────────────────────


def _process_event(args: dict) -> dict:
    """Process a single event for all R1-R5 data collection."""
    ticker = args["ticker"]
    date = args["date"]
    mom_pct = args["mom_pct"]
    event_idx = args["event_idx"]
    hawkes_cfg = args["hawkes_cfg"]
    hawkes_median = args["hawkes_median"]
    q_bar_cfg = args["q_bar_cfg"]
    phase_c_meta = args["phase_c_meta"]
    save_chart_data = args.get("save_chart_data", False)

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

        # ── Spread tier ───────────────────────────────────────────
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

        # ── Hawkes replay ────────────────────────────────────────
        lam_buy_out = np.empty(N, dtype=np.float64)
        lam_sell_out = np.empty(N, dtype=np.float64)
        E_out = np.empty(N, dtype=np.float64)
        Edot_out = np.empty(N, dtype=np.float64)

        hc = hawkes_cfg if hawkes_cfg is not None else hawkes_median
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

        lambda_hat = lam_buy_out + lam_sell_out

        # ── lambda_ref ───────────────────────────────────────────
        lambda_ref = None
        if phase_c_meta and phase_c_meta.get("lambda_ref"):
            lambda_ref = phase_c_meta["lambda_ref"]
        if hawkes_cfg and hawkes_cfg.get("lambda_ref"):
            lambda_ref = hawkes_cfg["lambda_ref"]
        if lambda_ref is None or lambda_ref <= 0:
            duration = td.t_sec[-1] - td.t_sec[0] if N > 1 else 1.0
            lambda_ref = N / max(duration, 1.0)

        # ── Session classification ───────────────────────────────
        et_hour = _timestamp_to_et_hour(int(td.timestamps[0]), date)
        is_premarket = et_hour < 9.5

        # Mid at first tick
        mid_first = find_mid_at_time(
            qd.timestamps, qd.bid_prices, qd.ask_prices, int(td.timestamps[0]),
        )

        # ── R1: Crossing detection ───────────────────────────────
        crossings = {}
        for k in K_VALUES:
            threshold = k * lambda_ref
            crossing_idx = None
            for i in range(N):
                if lambda_hat[i] > threshold:
                    crossing_idx = i
                    break

            if crossing_idx is not None:
                cross_t_sec = td.t_sec[crossing_idx]
                cross_tps = float(lambda_hat[crossing_idx])

                # Dollar volume rate in trailing 5s window at crossing
                cross_t_ns = int(td.timestamps[crossing_idx])
                window_start_sec = cross_t_sec - 5.0
                dv_in_window = 0.0
                for j in range(crossing_idx, -1, -1):
                    if td.t_sec[j] < window_start_sec:
                        break
                    dv_in_window += float(td.prices[j]) * float(td.sizes[j])
                dvrate = dv_in_window / 5.0

                # Gap magnitude at crossing
                mid_cross = find_mid_at_time(
                    qd.timestamps, qd.bid_prices, qd.ask_prices, cross_t_ns,
                )
                if np.isfinite(mid_first) and mid_first > 0 and np.isfinite(mid_cross):
                    gap_pct = (mid_cross - mid_first) / mid_first * 100.0
                else:
                    gap_pct = None

                crossings[k] = {
                    "crossing_time_sec": float(cross_t_sec),
                    "tps_at_crossing": cross_tps,
                    "dvrate_at_crossing": float(dvrate),
                    "gap_pct_at_crossing": float(gap_pct) if gap_pct is not None else None,
                    "crossing_idx": crossing_idx,
                }
            else:
                crossings[k] = None

        # ── R2: Dollar volume intensity ──────────────────────────
        # Use k=5 crossing as provisional T_event
        t_event_idx = None
        if crossings.get(5) is not None:
            t_event_idx = crossings[5]["crossing_idx"]
        elif crossings.get(3) is not None:
            t_event_idx = crossings[3]["crossing_idx"]

        lambda_v_data = {}
        for tau in HALF_LIVES_SEC:
            lv = compute_lambda_v_series(td.t_sec, td.prices, td.sizes, tau)

            if t_event_idx is not None:
                t_event_sec = td.t_sec[t_event_idx]
                lv_post = lv[t_event_idx:]
                t_post = td.t_sec[t_event_idx:] - t_event_sec

                if len(lv_post) > 0:
                    # Running peak (causal): peak_so_far at each trade
                    running_peak = np.maximum.accumulate(lv_post)

                    # For each threshold p, find first FAIL time
                    # (first index where lv < p * running_peak_so_far)
                    # and total time in PASS state
                    first_fail = {}
                    pass_duration = {}
                    for p in PEAK_THRESHOLDS:
                        thresh_series = p * running_peak
                        # First fail: first index where lv < threshold
                        fail_idx = None
                        for j in range(1, len(lv_post)):  # skip j=0 (always PASS)
                            if lv_post[j] < thresh_series[j]:
                                fail_idx = j
                                break
                        if fail_idx is not None:
                            first_fail[str(p)] = float(t_post[fail_idx])
                        else:
                            first_fail[str(p)] = None  # never fails

                        # Total time in PASS state (sum of dt for PASS trades)
                        total_pass_sec = 0.0
                        total_sec = float(t_post[-1]) if len(t_post) > 1 else 0.0
                        for j in range(1, len(lv_post)):
                            if lv_post[j] >= thresh_series[j]:
                                total_pass_sec += t_post[j] - t_post[j - 1]
                        pass_frac = total_pass_sec / max(total_sec, 1e-9)
                        pass_duration[str(p)] = {
                            "total_pass_sec": round(total_pass_sec, 2),
                            "total_sec": round(total_sec, 2),
                            "pass_frac": round(float(pass_frac), 4),
                        }

                    # Running peak stats
                    final_running_peak = float(running_peak[-1])
                    # Time of first peak (when running_peak first reaches its max)
                    first_peak_idx = 0
                    for j in range(1, len(running_peak)):
                        if running_peak[j] > running_peak[first_peak_idx]:
                            first_peak_idx = j

                    lambda_v_data[str(tau)] = {
                        "final_running_peak": final_running_peak,
                        "first_fail": first_fail,
                        "pass_duration": pass_duration,
                    }
                else:
                    lambda_v_data[str(tau)] = None
            else:
                lambda_v_data[str(tau)] = None

        # ── R3: Correlation analysis (30s bins after T_event) ────
        corr_bins = []
        if t_event_idx is not None:
            t_event_sec_val = td.t_sec[t_event_idx]
            # Use 5-minute half-life for correlation
            lv_5m = compute_lambda_v_series(td.t_sec, td.prices, td.sizes, 300.0)

            # Build bin edges from T_event to end of data
            session_end_sec = td.t_sec[-1]
            bin_start = t_event_sec_val
            while bin_start + CORRELATION_WINDOW_SEC <= session_end_sec:
                bin_end = bin_start + CORRELATION_WINDOW_SEC
                bin_end_ns = int(td.timestamps[0]) + int(bin_end * NS_PER_SECOND)
                bin_start_ns = int(td.timestamps[0]) + int(bin_start * NS_PER_SECOND)

                # Trades in this bin
                mask = (td.t_sec >= bin_start) & (td.t_sec < bin_end)
                n_trades_bin = int(np.sum(mask))

                if n_trades_bin > 0:
                    mean_lv = float(np.mean(lv_5m[mask]))
                else:
                    mean_lv = 0.0

                # |delta_mid| for this bin
                mid_start_bin = find_mid_at_time(
                    qd.timestamps, qd.bid_prices, qd.ask_prices, bin_start_ns,
                )
                mid_end_bin = find_mid_at_time(
                    qd.timestamps, qd.bid_prices, qd.ask_prices, bin_end_ns,
                )
                if np.isfinite(mid_start_bin) and np.isfinite(mid_end_bin):
                    abs_dm = abs(mid_end_bin - mid_start_bin)
                else:
                    abs_dm = None

                corr_bins.append({
                    "bin_center_sec": float(bin_start + CORRELATION_WINDOW_SEC / 2 - t_event_sec_val),
                    "mean_lambda_v": mean_lv,
                    "abs_delta_mid": float(abs_dm) if abs_dm is not None else None,
                    "n_trades": n_trades_bin,
                })
                bin_start = bin_end

        # ── Chart data (for candlestick charts) ──────────────────
        chart_data = None
        if save_chart_data and t_event_idx is not None:
            # Build 1-minute OHLCV and lambda_V series for charting
            t_event_sec_val = td.t_sec[t_event_idx]
            lv_5m = compute_lambda_v_series(td.t_sec, td.prices, td.sizes, 300.0)

            # 1-min candles from T_event - 5min to end (show some pre-T_event context)
            candle_start = max(0.0, t_event_sec_val - 300.0)
            candles = []
            t = candle_start
            while t < td.t_sec[-1]:
                t_end = t + 60.0
                mask = (td.t_sec >= t) & (td.t_sec < t_end)
                if np.any(mask):
                    p = td.prices[mask]
                    s = td.sizes[mask]
                    candles.append({
                        "t_sec": float(t - t_event_sec_val),  # relative to T_event
                        "open": float(p[0]),
                        "high": float(np.max(p)),
                        "low": float(np.min(p)),
                        "close": float(p[-1]),
                        "volume": float(np.sum(s.astype(np.float64) * p)),
                    })
                t = t_end

            # Lambda_V at each candle time
            lv_at_candles = []
            for c in candles:
                c_sec = c["t_sec"] + t_event_sec_val
                idx = int(np.searchsorted(td.t_sec, c_sec))
                idx = min(idx, len(lv_5m) - 1)
                lv_at_candles.append(float(lv_5m[idx]))

            # Running peak series for lambda_V (causal — no look-ahead)
            lv_post_chart = lv_5m[t_event_idx:]
            running_peak_chart = np.maximum.accumulate(lv_post_chart) if len(lv_post_chart) > 0 else np.array([0.0])
            t_post_chart = td.t_sec[t_event_idx:] - t_event_sec_val

            # For each candle, find the running peak at that candle's time
            lv_running_peak_at_candles = []
            for c in candles:
                c_sec = c["t_sec"]  # relative to T_event
                if c_sec < 0:
                    lv_running_peak_at_candles.append(0.0)
                else:
                    idx_rp = int(np.searchsorted(t_post_chart, c_sec))
                    idx_rp = min(idx_rp, len(running_peak_chart) - 1)
                    lv_running_peak_at_candles.append(float(running_peak_chart[idx_rp]))

            chart_data = {
                "candles": candles,
                "lv_at_candles": lv_at_candles,
                "lv_running_peak_at_candles": lv_running_peak_at_candles,
                "t_event_sec_from_start": float(t_event_sec_val),
            }

        # ── Assemble result ──────────────────────────────────────
        return {
            "ticker": ticker,
            "date": date,
            "event_idx": event_idx,
            "status": "success",
            "n_trades": N,
            "tier": tier,
            "lambda_ref": float(lambda_ref),
            "is_premarket": is_premarket,
            "et_hour": float(et_hour),
            "mom_pct": mom_pct,
            "crossings": crossings,
            "lambda_v_data": lambda_v_data,
            "corr_bins": corr_bins,
            "chart_data": chart_data,
        }

    except Exception as e:
        return {
            "ticker": ticker, "date": date, "event_idx": event_idx,
            "status": "error", "error": str(e),
            "traceback": tb_module.format_exc(),
        }


# ══════════════════════════════════════════════════════════════════════
#  POST-PROCESSING — Analysis Functions
# ══════════════════════════════════════════════════════════════════════


def analyze_r1(results: list[dict]) -> dict:
    """R1 -- Characterize the lambda_hat crossing distribution."""
    log.info("Analyzing R1: lambda_hat crossing distribution")
    success = [r for r in results if r["status"] == "success"]

    r1 = {}
    for k in K_VALUES:
        times = []
        tps_vals = []
        dvrates = []
        gaps = []
        no_crossing = 0

        for r in success:
            c = r["crossings"].get(k) if isinstance(r["crossings"].get(k), dict) else None
            if c is None:
                no_crossing += 1
                continue
            times.append(c["crossing_time_sec"])
            tps_vals.append(c["tps_at_crossing"])
            dvrates.append(c["dvrate_at_crossing"])
            if c["gap_pct_at_crossing"] is not None:
                gaps.append(c["gap_pct_at_crossing"])

        def pct_stats(arr):
            if not arr:
                return {}
            a = np.array(arr)
            return {
                "median": round(float(np.median(a)), 4),
                "p25": round(float(np.percentile(a, 25)), 4),
                "p75": round(float(np.percentile(a, 75)), 4),
                "p95": round(float(np.percentile(a, 95)), 4),
                "mean": round(float(np.mean(a)), 4),
                "n": len(arr),
            }

        crossing_rate = 1.0 - no_crossing / len(success) if success else 0.0

        r1[str(k)] = {
            "crossing_rate": round(crossing_rate, 4),
            "n_with_crossing": len(times),
            "n_no_crossing": no_crossing,
            "crossing_time": pct_stats(times),
            "tps_at_crossing": pct_stats(tps_vals),
            "dvrate_at_crossing": pct_stats(dvrates),
            "gap_pct_at_crossing": pct_stats(gaps),
        }

        if times:
            log.info(
                f"  k={k}: crossing_rate={crossing_rate:.1%}, "
                f"median_time={np.median(times):.1f}s, "
                f"median_gap={np.median(gaps):.2f}% ({len(times)} events)"
            )
        else:
            log.info(f"  k={k}: no crossings found")

    return r1


def analyze_r2(results: list[dict]) -> dict:
    """R2 -- Characterize dollar volume intensity decay (running peak, causal)."""
    log.info("Analyzing R2: dollar volume intensity decay (running peak)")
    success = [r for r in results if r["status"] == "success"]

    r2 = {"all": {}, "premarket": {}, "regular": {}}

    def arr_stats(arr):
        if not arr:
            return {}
        a = np.array(arr)
        return {
            "median": round(float(np.median(a)), 2),
            "p25": round(float(np.percentile(a, 25)), 2),
            "p75": round(float(np.percentile(a, 75)), 2),
            "mean": round(float(np.mean(a)), 2),
            "n": len(arr),
        }

    for tau in HALF_LIVES_SEC:
        tau_key = str(tau)
        for subset_name, subset in [
            ("all", success),
            ("premarket", [r for r in success if r["is_premarket"]]),
            ("regular", [r for r in success if not r["is_premarket"]]),
        ]:
            running_peaks = []
            first_fail_vals = {str(p): [] for p in PEAK_THRESHOLDS}
            pass_frac_vals = {str(p): [] for p in PEAK_THRESHOLDS}

            for r in subset:
                lv = r["lambda_v_data"].get(tau_key)
                if lv is None:
                    continue
                running_peaks.append(lv["final_running_peak"])

                for p in PEAK_THRESHOLDS:
                    pk = str(p)
                    # First fail time (seconds from T_event)
                    ff = lv["first_fail"].get(pk)
                    if ff is not None:
                        first_fail_vals[pk].append(ff)
                    # Pass fraction
                    pd_data = lv["pass_duration"].get(pk)
                    if pd_data is not None:
                        pass_frac_vals[pk].append(pd_data["pass_frac"])

            first_fail_stats = {}
            pass_frac_stats = {}
            for pk in [str(p) for p in PEAK_THRESHOLDS]:
                first_fail_stats[pk] = arr_stats(first_fail_vals[pk])
                pass_frac_stats[pk] = arr_stats(pass_frac_vals[pk])
                # Also track how many events never fail
                n_total = len([r for r in subset
                               if r["lambda_v_data"].get(tau_key) is not None])
                n_with_fail = len(first_fail_vals[pk])
                first_fail_stats[pk]["n_never_fail"] = n_total - n_with_fail
                first_fail_stats[pk]["pct_never_fail"] = round(
                    (n_total - n_with_fail) / max(n_total, 1) * 100, 1
                )

            r2[subset_name][tau_key] = {
                "running_peak": arr_stats(running_peaks),
                "first_fail": first_fail_stats,
                "pass_fraction": pass_frac_stats,
            }

    # Log key findings
    for tau in HALF_LIVES_SEC:
        tk = str(tau)
        all_data = r2["all"].get(tk, {})
        ff65 = all_data.get("first_fail", {}).get("0.65", {})
        pf65 = all_data.get("pass_fraction", {}).get("0.65", {})
        log.info(
            f"  tau={tau}s: first_fail_65%_median={ff65.get('median', 'N/A')}s, "
            f"pass_frac_65%_median={pf65.get('median', 'N/A')}, "
            f"never_fail={ff65.get('pct_never_fail', 'N/A')}%"
        )

    return r2


def analyze_r3(results: list[dict]) -> dict:
    """R3 -- Identify correlation breakdown periods."""
    log.info("Analyzing R3: correlation between lambda_V and |delta_mid|")
    success = [r for r in results if r["status"] == "success"]

    per_event_corrs = []
    all_bins_lv = []
    all_bins_dm = []
    n_low_corr_events = 0
    total_bins = 0
    low_corr_bins = 0

    for r in success:
        bins = r.get("corr_bins", [])
        if len(bins) < 5:
            continue

        lvs = []
        dms = []
        for b in bins:
            if b["abs_delta_mid"] is not None and b["mean_lambda_v"] > 0:
                lvs.append(b["mean_lambda_v"])
                dms.append(b["abs_delta_mid"])
                all_bins_lv.append(b["mean_lambda_v"])
                all_bins_dm.append(b["abs_delta_mid"])

        total_bins += len(lvs)

        if len(lvs) >= 5:
            corr, pval = sp_stats.pearsonr(lvs, dms)
            per_event_corrs.append({
                "ticker": r["ticker"],
                "date": r["date"],
                "corr": float(corr) if np.isfinite(corr) else 0.0,
                "pval": float(pval) if np.isfinite(pval) else 1.0,
                "n_bins": len(lvs),
                "is_premarket": r["is_premarket"],
                "tier": r["tier"],
            })
            if corr < 0.3:
                n_low_corr_events += 1

    corr_vals = [c["corr"] for c in per_event_corrs]
    corr_arr = np.array(corr_vals) if corr_vals else np.array([])

    # Overall correlation across all bins
    if all_bins_lv:
        overall_corr, overall_pval = sp_stats.pearsonr(all_bins_lv, all_bins_dm)
    else:
        overall_corr, overall_pval = 0.0, 1.0

    r3 = {
        "n_events_analyzed": len(per_event_corrs),
        "n_low_corr_events": n_low_corr_events,
        "pct_low_corr": round(n_low_corr_events / max(len(per_event_corrs), 1) * 100, 1),
        "overall_pooled_corr": round(float(overall_corr), 4),
        "overall_pooled_pval": float(overall_pval),
        "per_event_corr_stats": {
            "median": round(float(np.median(corr_arr)), 4) if len(corr_arr) else None,
            "mean": round(float(np.mean(corr_arr)), 4) if len(corr_arr) else None,
            "p25": round(float(np.percentile(corr_arr, 25)), 4) if len(corr_arr) else None,
            "p75": round(float(np.percentile(corr_arr, 75)), 4) if len(corr_arr) else None,
            "pct_positive": round(float(np.mean(corr_arr > 0) * 100), 1) if len(corr_arr) else None,
        },
        "total_bins": total_bins,
        "per_event_details": per_event_corrs,
    }

    log.info(
        f"  Overall pooled corr: {overall_corr:.4f}, "
        f"per-event median: {np.median(corr_arr):.4f}, "
        f"low-corr events: {n_low_corr_events}/{len(per_event_corrs)}"
    )

    return r3


def analyze_r4(events: list[dict], results: list[dict]) -> dict:
    """R4 -- Identify continuation events (same ticker on consecutive days)."""
    log.info("Analyzing R4: continuation events")
    success_by_key = {(r["ticker"], r["date"]): r for r in results if r["status"] == "success"}

    # Group events by ticker
    by_ticker = defaultdict(list)
    for e in events:
        by_ticker[e["ticker"]].append(e)

    continuation_pairs = []
    for ticker, evts in by_ticker.items():
        sorted_evts = sorted(evts, key=lambda e: e["date"])
        for i in range(1, len(sorted_evts)):
            d1 = sorted_evts[i - 1]["date"]
            d2 = sorted_evts[i]["date"]
            dt1 = datetime.strptime(d1, "%Y-%m-%d")
            dt2 = datetime.strptime(d2, "%Y-%m-%d")
            gap_days = (dt2 - dt1).days
            if gap_days <= 3:  # consecutive trading days (allowing weekends)
                r1_data = success_by_key.get((ticker, d1))
                r2_data = success_by_key.get((ticker, d2))
                if r1_data and r2_data:
                    # Check if day2 has a quick crossing
                    day2_crossings = r2_data.get("crossings", {})
                    pair = {
                        "ticker": ticker,
                        "day1_date": d1,
                        "day2_date": d2,
                        "gap_days": gap_days,
                        "day2_is_premarket": r2_data.get("is_premarket", False),
                        "day2_crossings": {},
                    }
                    for k in K_VALUES:
                        c = day2_crossings.get(k)
                        if isinstance(c, dict):
                            pair["day2_crossings"][str(k)] = {
                                "has_crossing": True,
                                "crossing_time_sec": c["crossing_time_sec"],
                                "within_60s": c["crossing_time_sec"] <= 60.0,
                            }
                        else:
                            pair["day2_crossings"][str(k)] = {
                                "has_crossing": False,
                            }
                    continuation_pairs.append(pair)

    # Summary
    n_pairs = len(continuation_pairs)
    r4 = {
        "n_continuation_pairs": n_pairs,
        "crossing_rates_by_k": {},
    }

    for k in K_VALUES:
        n_with = sum(1 for p in continuation_pairs
                     if p["day2_crossings"].get(str(k), {}).get("has_crossing", False))
        n_within_60s = sum(1 for p in continuation_pairs
                          if p["day2_crossings"].get(str(k), {}).get("within_60s", False))
        r4["crossing_rates_by_k"][str(k)] = {
            "has_crossing_rate": round(n_with / max(n_pairs, 1), 4),
            "within_60s_rate": round(n_within_60s / max(n_pairs, 1), 4),
            "n_with_crossing": n_with,
            "n_within_60s": n_within_60s,
        }

    r4["pairs"] = continuation_pairs

    log.info(f"  Found {n_pairs} continuation pairs")
    for k in K_VALUES:
        stats = r4["crossing_rates_by_k"][str(k)]
        log.info(
            f"  k={k}: crossing_rate={stats['has_crossing_rate']:.1%}, "
            f"within_60s={stats['within_60s_rate']:.1%}"
        )

    return r4


def analyze_r5(results: list[dict]) -> dict:
    """R5 -- Pre-market viability check (subset of R1-R3 on pre-market events)."""
    log.info("Analyzing R5: pre-market viability")
    premarket = [r for r in results if r["status"] == "success" and r["is_premarket"]]
    regular = [r for r in results if r["status"] == "success" and not r["is_premarket"]]

    log.info(f"  Pre-market events: {len(premarket)}, Regular: {len(regular)}")

    r5 = {
        "n_premarket": len(premarket),
        "n_regular": len(regular),
        "premarket_crossing_rates": {},
        "regular_crossing_rates": {},
    }

    for subset_name, subset in [("premarket", premarket), ("regular", regular)]:
        for k in K_VALUES:
            n_with = sum(1 for r in subset
                         if isinstance(r["crossings"].get(k), dict))
            rate = n_with / max(len(subset), 1)
            r5[f"{subset_name}_crossing_rates"][str(k)] = {
                "rate": round(rate, 4),
                "n_with_crossing": n_with,
                "n_total": len(subset),
            }

    # Pre-market decay comparison (running peak: first_fail and pass_frac)
    r5["premarket_r2_summary"] = {}
    r5["regular_r2_summary"] = {}
    for tau in HALF_LIVES_SEC:
        for subset_name, subset in [("premarket", premarket), ("regular", regular)]:
            first_fail_65 = []
            pass_frac_65 = []
            for r in subset:
                lv = r["lambda_v_data"].get(str(tau))
                if lv is not None:
                    ff = lv["first_fail"].get("0.65")
                    if ff is not None:
                        first_fail_65.append(ff)
                    pd_data = lv["pass_duration"].get("0.65")
                    if pd_data is not None:
                        pass_frac_65.append(pd_data["pass_frac"])
            summary = {}
            if first_fail_65:
                summary["median_first_fail_65pct"] = round(float(np.median(first_fail_65)), 1)
                summary["mean_first_fail_65pct"] = round(float(np.mean(first_fail_65)), 1)
                summary["n_with_fail"] = len(first_fail_65)
            if pass_frac_65:
                summary["median_pass_frac_65pct"] = round(float(np.median(pass_frac_65)), 4)
                summary["n_total"] = len(pass_frac_65)
            if summary:
                r5[f"{subset_name}_r2_summary"][str(tau)] = summary

    for k in K_VALUES:
        pm = r5["premarket_crossing_rates"].get(str(k), {})
        rg = r5["regular_crossing_rates"].get(str(k), {})
        log.info(
            f"  k={k}: premarket={pm.get('rate', 0):.1%} "
            f"({pm.get('n_with_crossing', 0)}/{pm.get('n_total', 0)}), "
            f"regular={rg.get('rate', 0):.1%} "
            f"({rg.get('n_with_crossing', 0)}/{rg.get('n_total', 0)})"
        )

    return r5


# ══════════════════════════════════════════════════════════════════════
#  PLOTTING
# ══════════════════════════════════════════════════════════════════════


def plot_r1_crossing_scatter(r1_data: dict, results: list[dict]) -> None:
    """R1: crossing time vs gap magnitude scatter at each k."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    tier_colors = {"tight": "#2196F3", "medium": "#FF9800", "wide": "#F44336"}

    for ax, k in zip(axes.flat, K_VALUES):
        for tier in ["tight", "medium", "wide"]:
            times = []
            gaps = []
            for r in results:
                if r["status"] != "success" or r["tier"] != tier:
                    continue
                c = r["crossings"].get(k)
                if isinstance(c, dict) and c["gap_pct_at_crossing"] is not None:
                    times.append(c["crossing_time_sec"])
                    gaps.append(c["gap_pct_at_crossing"])
            if times:
                ax.scatter(times, gaps, alpha=0.3, s=8,
                           color=tier_colors[tier], label=tier)

        rate = r1_data[str(k)].get("crossing_rate", 0)
        ax.set_title(f"k = {k}  (crossing rate: {rate:.1%})")
        ax.set_xlabel("Crossing time from first tick (sec)")
        ax.set_ylabel("Gap magnitude at crossing (%)")
        ax.legend(fontsize=8)
        ax.set_xlim(left=0)

    fig.suptitle("R1: lambda_hat Crossing Time vs Gap Magnitude", fontsize=14)
    plt.tight_layout()
    out = RESULTS_DIR / "r1_crossing_scatter.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log.info(f"  Saved R1 chart: {out}")


def plot_r2_decay_curves(r2_data: dict, results: list[dict]) -> None:
    """R2: first-fail time and pass fraction (running peak, causal)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left panel: median first-fail time at each threshold/half-life
    ax = axes[0]
    for tau, color in zip(HALF_LIVES_SEC, ["#2196F3", "#FF9800", "#F44336"]):
        tk = str(tau)
        data = r2_data["all"].get(tk, {})
        ff = data.get("first_fail", {})
        thresholds = []
        fail_times = []
        for p in PEAK_THRESHOLDS:
            d = ff.get(str(p), {})
            if d.get("median") is not None:
                thresholds.append(f"{int(p*100)}%")
                fail_times.append(d["median"])

        if fail_times:
            x = np.arange(len(thresholds))
            width = 0.25
            offset = (HALF_LIVES_SEC.index(tau) - 1) * width
            ax.bar(x + offset, fail_times, width, label=f"tau={tau}s",
                   color=color, alpha=0.7)

    ax.set_xlabel("Threshold (% of running peak)")
    ax.set_ylabel("Median time to first fail (sec)")
    ax.set_title("First Fail Time (All Events)")
    ax.set_xticks(np.arange(len(PEAK_THRESHOLDS)))
    ax.set_xticklabels([f"{int(p*100)}%" for p in PEAK_THRESHOLDS])
    ax.legend()

    # Right panel: median pass fraction at each threshold/half-life
    ax = axes[1]
    for tau, color in zip(HALF_LIVES_SEC, ["#2196F3", "#FF9800", "#F44336"]):
        tk = str(tau)
        data = r2_data["all"].get(tk, {})
        pf = data.get("pass_fraction", {})
        thresholds = []
        fracs = []
        for p in PEAK_THRESHOLDS:
            d = pf.get(str(p), {})
            if d.get("median") is not None:
                thresholds.append(f"{int(p*100)}%")
                fracs.append(d["median"] * 100)  # convert to percentage

        if fracs:
            x = np.arange(len(thresholds))
            width = 0.25
            offset = (HALF_LIVES_SEC.index(tau) - 1) * width
            ax.bar(x + offset, fracs, width, label=f"tau={tau}s",
                   color=color, alpha=0.7)

    ax.set_xlabel("Threshold (% of running peak)")
    ax.set_ylabel("Median pass fraction (%)")
    ax.set_title("Time in PASS State (All Events)")
    ax.set_xticks(np.arange(len(PEAK_THRESHOLDS)))
    ax.set_xticklabels([f"{int(p*100)}%" for p in PEAK_THRESHOLDS])
    ax.legend()

    fig.suptitle("R2: Dollar Volume Intensity — Running Peak (Causal)", fontsize=14)
    plt.tight_layout()
    out = RESULTS_DIR / "r2_decay_curves.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log.info(f"  Saved R2 chart: {out}")


def plot_r3_correlation(r3_data: dict) -> None:
    """R3: histogram of per-event Pearson correlation."""
    corrs = [c["corr"] for c in r3_data.get("per_event_details", [])]
    if not corrs:
        log.warning("  No R3 correlation data to plot")
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(corrs, bins=50, edgecolor="black", alpha=0.7, color="#2196F3")
    ax.axvline(0.3, color="red", linestyle="--", linewidth=2, label="Threshold (0.3)")
    ax.axvline(float(np.median(corrs)), color="orange", linestyle="-",
               linewidth=2, label=f"Median ({np.median(corrs):.3f})")
    ax.set_xlabel("Pearson Correlation (lambda_V vs |delta_mid|)")
    ax.set_ylabel("Count")
    ax.set_title(
        f"R3: Per-Event Correlation Distribution\n"
        f"({r3_data['pct_low_corr']:.1f}% below 0.3, "
        f"pooled corr = {r3_data['overall_pooled_corr']:.4f})"
    )
    ax.legend()
    plt.tight_layout()
    out = RESULTS_DIR / "r3_correlation_histogram.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log.info(f"  Saved R3 chart: {out}")


def plot_r4_continuation(r4_data: dict) -> None:
    """R4: crossing rates for continuation vs non-continuation."""
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(K_VALUES))
    width = 0.35

    rates = [r4_data["crossing_rates_by_k"].get(str(k), {}).get("has_crossing_rate", 0)
             for k in K_VALUES]
    rates_60s = [r4_data["crossing_rates_by_k"].get(str(k), {}).get("within_60s_rate", 0)
                 for k in K_VALUES]

    ax.bar(x - width/2, rates, width, label="Any crossing", color="#2196F3", alpha=0.7)
    ax.bar(x + width/2, rates_60s, width, label="Within 60s", color="#FF9800", alpha=0.7)
    ax.set_xlabel("k multiplier")
    ax.set_ylabel("Crossing rate")
    ax.set_title(f"R4: Continuation Events (n={r4_data['n_continuation_pairs']})\n"
                 f"Day-2 lambda_hat Crossing Rates")
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in K_VALUES])
    ax.legend()
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    out = RESULTS_DIR / "r4_continuation_events.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log.info(f"  Saved R4 chart: {out}")


def plot_r5_premarket(r5_data: dict) -> None:
    """R5: pre-market vs regular crossing rates."""
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(K_VALUES))
    width = 0.35

    pm_rates = [r5_data["premarket_crossing_rates"].get(str(k), {}).get("rate", 0)
                for k in K_VALUES]
    rg_rates = [r5_data["regular_crossing_rates"].get(str(k), {}).get("rate", 0)
                for k in K_VALUES]

    ax.bar(x - width/2, pm_rates, width, label="Pre-market", color="#9C27B0", alpha=0.7)
    ax.bar(x + width/2, rg_rates, width, label="Regular hours", color="#4CAF50", alpha=0.7)
    ax.set_xlabel("k multiplier")
    ax.set_ylabel("Crossing rate")
    ax.set_title(f"R5: Pre-Market vs Regular Hours Crossing Rates\n"
                 f"(Pre-market: n={r5_data['n_premarket']}, "
                 f"Regular: n={r5_data['n_regular']})")
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in K_VALUES])
    ax.axhline(0.5, color="red", linestyle="--", alpha=0.5, label="50% threshold")
    ax.legend()
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    out = RESULTS_DIR / "r5_premarket_viability.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log.info(f"  Saved R5 chart: {out}")


def plot_participation_windows(results: list[dict]) -> None:
    """10 candlestick charts showing EPG participation windows."""
    chart_dir = RESULTS_DIR / "participation_windows_charts"
    chart_dir.mkdir(parents=True, exist_ok=True)

    # Select 10 events sorted by gap magnitude at k=5
    candidates = []
    for r in results:
        if r["status"] != "success" or r.get("chart_data") is None:
            continue
        c5 = r["crossings"].get(5)
        gap = c5["gap_pct_at_crossing"] if isinstance(c5, dict) and c5.get("gap_pct_at_crossing") is not None else 0.0
        candidates.append((abs(gap), r))

    if not candidates:
        log.warning("  No events with chart data for participation windows")
        return

    candidates.sort(key=lambda x: x[0])
    step = max(1, len(candidates) // 10)
    selected = [candidates[i][1] for i in range(0, len(candidates), step)][:10]

    p_threshold = 0.65  # provisional peak threshold
    warmup_sec = 300.0  # 5 minutes

    for idx, r in enumerate(selected):
        cd = r["chart_data"]
        candles = cd["candles"]
        lv_vals = cd["lv_at_candles"]
        lv_rp = cd.get("lv_running_peak_at_candles", [])

        if not candles:
            continue

        fig, ax1 = plt.subplots(figsize=(16, 8))

        # Plot candles
        t_vals = [c["t_sec"] / 60.0 for c in candles]  # minutes from T_event
        for i, c in enumerate(candles):
            t_min = c["t_sec"] / 60.0
            color = "#4CAF50" if c["close"] >= c["open"] else "#F44336"
            # Body
            body_low = min(c["open"], c["close"])
            body_high = max(c["open"], c["close"])
            body_h = max(body_high - body_low, 0.001)
            ax1.add_patch(Rectangle(
                (t_min - 0.4, body_low), 0.8, body_h,
                facecolor=color, edgecolor="black", linewidth=0.5,
            ))
            # Wicks
            ax1.plot([t_min, t_min], [c["low"], body_low], color="black", linewidth=0.5)
            ax1.plot([t_min, t_min], [body_high, c["high"]], color="black", linewidth=0.5)

        # T_event line
        ax1.axvline(0, color="blue", linewidth=2, linestyle="-", label="T0 (T_event)")

        # WARMUP shading (0 to 5 min)
        if t_vals:
            y_lo, y_hi = ax1.get_ylim()
            ax1.axvspan(0, warmup_sec / 60.0, alpha=0.15, color="gray", label="WARMUP")

            # EPG PASS/FAIL zones (using running peak threshold per candle)
            for i, c in enumerate(candles):
                t_min = c["t_sec"] / 60.0
                if t_min < 0:
                    continue  # pre-T_event
                if t_min < warmup_sec / 60.0:
                    continue  # in warmup
                lv_here = lv_vals[i] if i < len(lv_vals) else 0
                rp_here = lv_rp[i] if i < len(lv_rp) else 0
                threshold_val = p_threshold * rp_here
                if lv_here >= threshold_val:
                    ax1.axvspan(t_min - 0.5, t_min + 0.5, alpha=0.08,
                                color="green", zorder=0)
                else:
                    ax1.axvspan(t_min - 0.5, t_min + 0.5, alpha=0.08,
                                color="red", zorder=0)

        ax1.set_xlabel("Minutes from T_event")
        ax1.set_ylabel("Price ($)")
        ax1.set_title(
            f"{r['ticker']} {r['date']} ({r['tier']}) | "
            f"{'Pre-market' if r['is_premarket'] else 'Regular'} | "
            f"lambda_ref={r['lambda_ref']:.2f}"
        )

        # Secondary axis: lambda_V and running peak threshold
        ax2 = ax1.twinx()
        if lv_vals and t_vals:
            ax2.plot(t_vals[:len(lv_vals)], lv_vals, color="purple",
                     alpha=0.6, linewidth=1.5, label="lambda_V (5m)")
            # Plot running peak threshold line (causal)
            if lv_rp:
                thresh_line = [p_threshold * rp for rp in lv_rp]
                ax2.plot(t_vals[:len(thresh_line)], thresh_line, color="purple",
                         linestyle="--", alpha=0.5, linewidth=1,
                         label=f"{int(p_threshold*100)}% running peak")
            ax2.set_ylabel("lambda_V ($/sec)", color="purple")

        # Legend
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)

        plt.tight_layout()
        out = chart_dir / f"event_{idx+1:02d}_{r['ticker']}_{r['date']}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)

    log.info(f"  Saved {len(selected)} participation window charts to {chart_dir}")


# ══════════════════════════════════════════════════════════════════════
#  RESEARCH SUMMARY
# ══════════════════════════════════════════════════════════════════════


def write_research_summary(r1, r2, r3, r4, r5) -> None:
    """Generate research_summary.md with recommended parameter values."""
    lines = [
        "# Phase R -- Event Participation Gate Research Summary",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]

    # R1 Summary
    lines.append("## R1: lambda_hat Crossing Distribution")
    lines.append("")
    lines.append("| k | Crossing Rate | Median Time (s) | P25 | P75 | P95 | Median Gap (%) |")
    lines.append("|---|--------------|-----------------|-----|-----|-----|----------------|")
    for k in K_VALUES:
        d = r1.get(str(k), {})
        ct = d.get("crossing_time", {})
        gp = d.get("gap_pct_at_crossing", {})
        lines.append(
            f"| {k} | {d.get('crossing_rate', 0):.1%} "
            f"| {ct.get('median', 'N/A')} "
            f"| {ct.get('p25', 'N/A')} "
            f"| {ct.get('p75', 'N/A')} "
            f"| {ct.get('p95', 'N/A')} "
            f"| {gp.get('median', 'N/A')} |"
        )
    lines.append("")

    # R2 Summary
    lines.append("## R2: Dollar Volume Intensity Decay (Running Peak)")
    lines.append("")
    lines.append("### Median time to first fail (seconds from T_event, all events)")
    lines.append("")
    lines.append("| Half-life | 80% peak | 65% peak | 50% peak |")
    lines.append("|-----------|----------|----------|----------|")
    for tau in HALF_LIVES_SEC:
        ff = r2.get("all", {}).get(str(tau), {}).get("first_fail", {})
        ff80 = ff.get("0.8", {}).get("median", "N/A")
        ff65 = ff.get("0.65", {}).get("median", "N/A")
        ff50 = ff.get("0.5", {}).get("median", "N/A")
        lines.append(f"| {tau}s ({tau//60}m) | {ff80} | {ff65} | {ff50} |")
    lines.append("")

    lines.append("### Median pass fraction (% of session in PASS state, all events)")
    lines.append("")
    lines.append("| Half-life | 80% peak | 65% peak | 50% peak |")
    lines.append("|-----------|----------|----------|----------|")
    for tau in HALF_LIVES_SEC:
        pf = r2.get("all", {}).get(str(tau), {}).get("pass_fraction", {})
        pf80 = pf.get("0.8", {}).get("median", "N/A")
        pf65 = pf.get("0.65", {}).get("median", "N/A")
        pf50 = pf.get("0.5", {}).get("median", "N/A")
        if isinstance(pf80, float): pf80 = f"{pf80:.1%}"
        if isinstance(pf65, float): pf65 = f"{pf65:.1%}"
        if isinstance(pf50, float): pf50 = f"{pf50:.1%}"
        lines.append(f"| {tau}s ({tau//60}m) | {pf80} | {pf65} | {pf50} |")
    lines.append("")

    lines.append("### Events that never fail (% of events, all events)")
    lines.append("")
    lines.append("| Half-life | 80% peak | 65% peak | 50% peak |")
    lines.append("|-----------|----------|----------|----------|")
    for tau in HALF_LIVES_SEC:
        ff = r2.get("all", {}).get(str(tau), {}).get("first_fail", {})
        nf80 = ff.get("0.8", {}).get("pct_never_fail", "N/A")
        nf65 = ff.get("0.65", {}).get("pct_never_fail", "N/A")
        nf50 = ff.get("0.5", {}).get("pct_never_fail", "N/A")
        if isinstance(nf80, (int, float)): nf80 = f"{nf80:.1f}%"
        if isinstance(nf65, (int, float)): nf65 = f"{nf65:.1f}%"
        if isinstance(nf50, (int, float)): nf50 = f"{nf50:.1f}%"
        lines.append(f"| {tau}s ({tau//60}m) | {nf80} | {nf65} | {nf50} |")
    lines.append("")

    lines.append("### Pre-market vs Regular (65% threshold, first fail)")
    lines.append("")
    lines.append("| Half-life | Pre-market median (s) | Regular median (s) |")
    lines.append("|-----------|----------------------|-------------------|")
    for tau in HALF_LIVES_SEC:
        pm = r5.get("premarket_r2_summary", {}).get(str(tau), {}).get("median_first_fail_65pct", "N/A")
        rg = r5.get("regular_r2_summary", {}).get(str(tau), {}).get("median_first_fail_65pct", "N/A")
        lines.append(f"| {tau}s ({tau//60}m) | {pm} | {rg} |")
    lines.append("")

    # R3 Summary
    lines.append("## R3: Correlation Analysis (lambda_V vs |delta_mid|)")
    lines.append("")
    cs = r3.get("per_event_corr_stats", {})
    lines.append(f"- Overall pooled correlation: **{r3.get('overall_pooled_corr', 'N/A')}**")
    lines.append(f"- Per-event median correlation: **{cs.get('median', 'N/A')}**")
    lines.append(f"- Events with correlation < 0.3: **{r3.get('pct_low_corr', 'N/A')}%**")
    lines.append(f"- Events analyzed: {r3.get('n_events_analyzed', 0)}")
    lines.append("")

    # R4 Summary
    lines.append("## R4: Continuation Events")
    lines.append("")
    lines.append(f"- Continuation pairs found: **{r4.get('n_continuation_pairs', 0)}**")
    lines.append("")
    lines.append("| k | Crossing Rate | Within 60s |")
    lines.append("|---|--------------|------------|")
    for k in K_VALUES:
        d = r4.get("crossing_rates_by_k", {}).get(str(k), {})
        lines.append(
            f"| {k} | {d.get('has_crossing_rate', 0):.1%} "
            f"| {d.get('within_60s_rate', 0):.1%} |"
        )
    lines.append("")

    # R5 Summary
    lines.append("## R5: Pre-Market Viability")
    lines.append("")
    lines.append(f"- Pre-market events: {r5.get('n_premarket', 0)}")
    lines.append(f"- Regular hours events: {r5.get('n_regular', 0)}")
    lines.append("")
    lines.append("| k | Pre-market Rate | Regular Rate |")
    lines.append("|---|----------------|--------------|")
    for k in K_VALUES:
        pm = r5.get("premarket_crossing_rates", {}).get(str(k), {}).get("rate", 0)
        rg = r5.get("regular_crossing_rates", {}).get(str(k), {}).get("rate", 0)
        lines.append(f"| {k} | {pm:.1%} | {rg:.1%} |")
    lines.append("")

    # Escalation flags
    lines.append("## Escalation Flags")
    lines.append("")
    flags = []

    # Check R1 escalation
    for k in K_VALUES:
        rate = r1.get(str(k), {}).get("crossing_rate", 0)
        if rate >= 0.70:
            break
    else:
        flags.append(
            "**R1 ESCALATION**: No k value achieves >= 70% crossing rate. "
            "Highest: " + ", ".join(
                f"k={k}: {r1.get(str(k), {}).get('crossing_rate', 0):.1%}"
                for k in K_VALUES
            )
        )

    # Check R3 escalation
    pooled = r3.get("overall_pooled_corr", 0)
    if pooled < 0.3:
        flags.append(
            f"**R3 ESCALATION**: Pooled correlation = {pooled:.4f} < 0.3. "
            f"Gate may have limited discriminating power."
        )

    # Check R5 escalation
    for k in K_VALUES:
        pm_rate = r5.get("premarket_crossing_rates", {}).get(str(k), {}).get("rate", 0)
        if pm_rate >= 0.50:
            break
    else:
        flags.append(
            "**R5 ESCALATION**: Pre-market events have < 50% crossing rate at all k values."
        )

    if flags:
        for f in flags:
            lines.append(f"- {f}")
    else:
        lines.append("- None. All escalation conditions passed.")
    lines.append("")

    # Recommendations
    lines.append("## Recommendations")
    lines.append("")
    lines.append("Based on the data above, recommended parameter values:")
    lines.append("")
    lines.append("- **k (crossing multiplier)**: _[to be determined from R1 results]_")
    lines.append("- **half-life tau**: _[to be determined from R2 results]_")
    lines.append("- **peak threshold p**: _[to be determined from R2 results]_")
    lines.append("- **Pre-market different params**: _[to be determined from R5 results]_")
    lines.append("- **Continuation handling**: _[to be determined from R4 results]_")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("**Owner must approve this summary before Phase I implementation begins.**")

    summary_text = "\n".join(lines)
    out = RESULTS_DIR / "research_summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        f.write(summary_text)
    log.info(f"  Written research summary: {out}")


# ══════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════


def parse_args():
    parser = argparse.ArgumentParser(description="Phase R -- EPG Research")
    parser.add_argument("--max-events", type=int, default=None,
                        help="Limit to N events for smoke testing")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from latest checkpoint")
    parser.add_argument("--workers", type=int, default=8,
                        help="Number of parallel workers (default: 8)")
    return parser.parse_args()


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load event catalog ─────────────────────────────────────
    all_events = list_events(min_mom=50.0, require_date=True)
    log.info(f"Total events in catalog: {len(all_events)}")

    # Filter to training split only
    holdout_path = CONFIG_DIR / "holdout_boundary.json"
    with open(holdout_path) as f:
        boundary = json.load(f)
    train_end = boundary["train_end_date"]
    events = [e for e in all_events if e["date"] < train_end]
    assert_test_split_not_touched([e["date"] for e in events])
    log.info(f"Training events: {len(events)} (before {train_end})")

    if args.max_events:
        events = events[:args.max_events]
        log.info(f"Limited to {len(events)} events (--max-events)")

    # ── Load Phase C results for metadata ──────────────────────
    phase_c_path = (
        Path(__file__).resolve().parent.parent
        / "results" / "phase_c" / "phase_c_full_results.json"
    )
    phase_c_by_key = {}
    if phase_c_path.exists():
        phase_c_results = load_phase_c_results(phase_c_path)
        for r in phase_c_results:
            if r.get("status") == "success":
                key = (r["ticker"], r["date"])
                phase_c_by_key[key] = r
        log.info(f"Loaded {len(phase_c_by_key)} Phase C results")

    # ── Load Hawkes parameters ─────────────────────────────────
    hawkes_path = CONFIG_DIR / "hawkes_params.json"
    with open(hawkes_path) as f:
        hawkes_median = json.load(f)
    log.info(f"Loaded median Hawkes params: beta={hawkes_median['beta']:.1f}")

    phase_a_path = (
        Path(__file__).resolve().parent.parent
        / "results" / "phase_a" / "production_fit_results.json"
    )
    per_event_params = {}
    if phase_a_path.exists():
        with open(phase_a_path) as f:
            phase_a_results = json.load(f)
        for r in phase_a_results:
            if r.get("status") == "success" and "final_params" in r:
                key = (r["ticker"], r["date"])
                per_event_params[key] = r
        log.info(f"Loaded {len(per_event_params)} per-event Hawkes params")

    # ── Load Q_bar tiers ───────────────────────────────────────
    qbar_path = CONFIG_DIR / "q_bar_tiers.json"
    with open(qbar_path) as f:
        q_bar_cfg = json.load(f)

    # ── Select events for candlestick charts ───────────────────
    # Sort by mom_pct (proxy for gap magnitude), take every ~N/10
    sorted_events = sorted(events, key=lambda e: e["mom_pct"])
    chart_step = max(1, len(sorted_events) // 10)
    chart_events = set()
    for i in range(0, len(sorted_events), chart_step):
        if len(chart_events) < 10:
            e = sorted_events[i]
            chart_events.add((e["ticker"], e["date"]))
    log.info(f"Selected {len(chart_events)} events for participation window charts")

    # ── Build work items ───────────────────────────────────────
    work_items = []
    n_with_per_event = 0
    for i, ev in enumerate(events):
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
            "phase_c_meta": phase_c_by_key.get(key),
            "save_chart_data": key in chart_events,
        })
    log.info(
        f"Work items: {len(work_items)}, "
        f"{n_with_per_event} with per-event Hawkes params"
    )

    # ── Resume from checkpoint ─────────────────────────────────
    completed_results = []
    start_idx = 0
    if args.resume:
        ckpt = load_latest_checkpoint()
        if ckpt is not None:
            start_idx, state = ckpt
            completed_results = state["results"]
            log.info(f"Resumed: {len(completed_results)} results from checkpoint")

    # ── Parallel processing ────────────────────────────────────
    t0 = time.time()
    remaining_items = work_items[start_idx:]
    n_success = sum(1 for r in completed_results if r.get("status") == "success")
    n_skip = sum(1 for r in completed_results if r.get("status") == "skipped")
    n_err = sum(1 for r in completed_results if r.get("status") == "error")

    log.info(f"Processing {len(remaining_items)} remaining events with {args.workers} workers")

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(_process_event, item): item
            for item in remaining_items
        }
        for future in as_completed(futures):
            item = futures[future]
            try:
                result = future.result()
            except Exception as e:
                log.error(f"Worker exception for {item['ticker']} {item['date']}: {e}")
                result = {
                    "ticker": item["ticker"], "date": item["date"],
                    "event_idx": item["event_idx"],
                    "status": "error", "error": str(e),
                }

            completed_results.append(result)
            total_done = len(completed_results)

            if result["status"] == "success":
                n_success += 1
            elif result["status"] == "skipped":
                n_skip += 1
            else:
                n_err += 1
                log.error(f"Error: {result.get('ticker')} {result.get('date')}: "
                          f"{result.get('error', 'unknown')}")

            if total_done % CHECKPOINT_INTERVAL == 0:
                save_checkpoint(total_done, {"results": completed_results})
                elapsed = time.time() - t0
                rate = total_done / elapsed if elapsed > 0 else 0
                eta = (len(work_items) - total_done) / rate if rate > 0 else 0
                log.info(
                    f"Progress: {total_done}/{len(work_items)} "
                    f"({100*total_done/len(work_items):.1f}%) | "
                    f"Rate: {rate:.1f}/s | ETA: {eta:.0f}s | "
                    f"success={n_success} skip={n_skip} err={n_err}"
                )

    elapsed = time.time() - t0
    log.info(
        f"Processing complete: {len(completed_results)} events in {elapsed:.1f}s | "
        f"success={n_success}, skipped={n_skip}, errors={n_err}"
    )

    # ── Post-processing ────────────────────────────────────────
    log.info("Starting post-processing analysis...")

    r1 = analyze_r1(completed_results)
    write_json_atomic(r1, RESULTS_DIR / "r1_crossing_distribution.json")

    r2 = analyze_r2(completed_results)
    write_json_atomic(r2, RESULTS_DIR / "r2_decay_curves.json")

    r3 = analyze_r3(completed_results)
    # Save R3 without per-event details (too large)
    r3_save = {k: v for k, v in r3.items() if k != "per_event_details"}
    write_json_atomic(r3_save, RESULTS_DIR / "r3_correlation_analysis.json")

    r4 = analyze_r4(events, completed_results)
    r4_save = {k: v for k, v in r4.items() if k != "pairs"}
    write_json_atomic(r4_save, RESULTS_DIR / "r4_continuation_events.json")

    r5 = analyze_r5(completed_results)
    write_json_atomic(r5, RESULTS_DIR / "r5_premarket_viability.json")

    # ── Plotting ───────────────────────────────────────────────
    log.info("Generating charts...")

    plot_r1_crossing_scatter(r1, completed_results)
    plot_r2_decay_curves(r2, completed_results)
    plot_r3_correlation(r3)
    plot_r4_continuation(r4)
    plot_r5_premarket(r5)
    plot_participation_windows(completed_results)

    # ── Research summary ───────────────────────────────────────
    write_research_summary(r1, r2, r3, r4, r5)

    # ── Cleanup ────────────────────────────────────────────────
    cleanup_checkpoints()
    log.info("Phase R complete.")


if __name__ == "__main__":
    main()
