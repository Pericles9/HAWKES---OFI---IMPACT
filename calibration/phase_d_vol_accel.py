"""
Phase D -- Volume Acceleration Validation

Validates compute_vol_accel() on training+validation data and analyzes
EXIT 3 behavior across p_exit3 thresholds.

Steps:
  1. Load Phase C per-event results for burst metadata
  2. For each event: load trades + quotes, replay Hawkes, compute vol_accel,
     simulate EXIT 3 at p_exit3 = {0.5, 0.6, 0.7, 0.8}
  3. Aggregate statistics
  4. Generate visual deliverables

Writes to:
  results/phase_d/phase_d_summary.json
  results/phase_d/phase_d_full_results.json
  results/phase_d/vol_accel_trace.png
  results/phase_d/exit3_timing_analysis.png
  results/phase_d/exit3_threshold_calibration.png

Usage:
    cd d:\\Trading Research\\hawkes-ofi-impact
    python -m calibration.phase_d_vol_accel
    python -m calibration.phase_d_vol_accel --max-events 20
    python -m calibration.phase_d_vol_accel --resume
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
from core.hawkes.engine import hawkes_replay_fixed_beta
from core.ofi.trade_ofi import compute_trade_ofi
from core.features.volume_acceleration import (
    compute_vol_accel,
    compute_vol_accel_series,
)

# ── Constants ──────────────────────────────────────────────────────────

PHASE_NAME = "phase_d_vol_accel"
CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "checkpoints"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "phase_d"
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"

# Spread tier boundaries (same as Phase C)
TIER_TIGHT_MAX = 0.005
TIER_MEDIUM_MAX = 0.02

# EXIT 3 p_exit3 candidates
P_EXIT3_CANDIDATES = [0.5, 0.6, 0.7, 0.8]

# EXIT 4 hard max hold time in seconds
EXIT4_MAX_HOLD_SEC = 90.0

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
    """Find mid price at or after target timestamp."""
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


def load_phase_c_results(results_path: Path) -> list[dict]:
    """Load Phase C per-event results (handles NaN in JSON)."""
    with open(results_path) as f:
        txt = f.read()
    txt = re.sub(r": NaN", ": null", txt)
    data = json.loads(txt)
    log.info(f"Loaded {len(data)} events from {results_path}")
    return data


# ── Per-event worker ───────────────────────────────────────────────────


def _process_event(args: dict) -> dict:
    """Process a single event: compute vol_accel, replay Hawkes, simulate EXIT 3.

    Returns a dict with vol_accel statistics and EXIT 3 simulation results.
    """
    ticker = args["ticker"]
    date = args["date"]
    mom_pct = args["mom_pct"]
    event_idx = args.get("event_idx", -1)
    hawkes_cfg = args["hawkes_cfg"]
    hawkes_median = args["hawkes_median"]
    q_bar_cfg = args["q_bar_cfg"]
    phase_c_meta = args.get("phase_c_meta")  # burst info from Phase C
    save_trace = args.get("save_trace", False)  # save full time series for visuals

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

        N = td.n_trades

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

        # ── OFI for sides ─────────────────────────────────────────
        tier_cfg = q_bar_cfg.get(tier, {})
        q_bar_fallback = tier_cfg.get("fallback", 200.0)
        q_bar_cap = tier_cfg.get("cap", 700.0)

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

        # ── Hawkes replay for E(t) trajectory ─────────────────────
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

        # ── Volume acceleration series ────────────────────────────
        va_series = compute_vol_accel_series(
            td.timestamps, td.sizes.astype(np.float64),
            window_sec=5, min_trades=10,
        )

        # ── Burst detection ───────────────────────────────────────
        # Use Phase C burst info if available, otherwise find it
        if phase_c_meta and "burst_trade_idx" in phase_c_meta:
            burst_trade_idx = int(phase_c_meta["burst_trade_idx"])
            burst_trade_idx = min(burst_trade_idx, N - 1)
        else:
            # Fallback: use E(t) peak (approximate)
            burst_trade_idx = int(np.argmax(E_out))

        burst_t_sec = td.t_sec[burst_trade_idx]
        burst_t_ns = td.timestamps[burst_trade_idx]

        # Ensure burst is at least 15s into the session
        # (need 15s of history for vol_accel baseline window)
        min_burst_sec = 15.0
        if burst_t_sec < min_burst_sec:
            shifted_idx = int(np.searchsorted(td.t_sec, min_burst_sec, side="left"))
            if shifted_idx < N:
                burst_trade_idx = shifted_idx
                burst_t_sec = td.t_sec[burst_trade_idx]
                burst_t_ns = td.timestamps[burst_trade_idx]

        # ── Vol_accel at burst ────────────────────────────────────
        va_at_burst = float(va_series[burst_trade_idx]) if burst_trade_idx < len(va_series) else np.nan
        E_at_burst = float(E_out[burst_trade_idx])

        # Vol_accel statistics in post-burst window
        va_valid_after = va_series[burst_trade_idx:]
        va_valid_after = va_valid_after[np.isfinite(va_valid_after)]

        # Time to first negative vol_accel after burst
        time_to_neg_va = np.nan
        for i in range(burst_trade_idx + 1, N):
            if np.isfinite(va_series[i]) and va_series[i] < 0:
                time_to_neg_va = td.t_sec[i] - burst_t_sec
                break

        # Mid-price at burst
        mid_at_burst = find_mid_at_time(
            qd.timestamps, qd.bid_prices, qd.ask_prices, burst_t_ns,
        )
        # Direction of the momentum event
        mid_at_5s = find_mid_at_time(
            qd.timestamps, qd.bid_prices, qd.ask_prices,
            burst_t_ns + 5 * NS_PER_SECOND,
        )
        delta_mid_5s = mid_at_5s - mid_at_burst if (
            np.isfinite(mid_at_5s) and np.isfinite(mid_at_burst)
        ) else np.nan
        direction = 1 if delta_mid_5s > 0 else -1  # +1 buy, -1 sell

        # Mid at 60s for reference PnL
        mid_at_60s = find_mid_at_time(
            qd.timestamps, qd.bid_prices, qd.ask_prices,
            burst_t_ns + 60 * NS_PER_SECOND,
        )
        pnl_60s = direction * (mid_at_60s - mid_at_burst) if (
            np.isfinite(mid_at_60s) and np.isfinite(mid_at_burst)
        ) else np.nan

        # ── EXIT 3 simulation at multiple p_exit3 values ──────────
        exit3_results = {}
        for p_exit3 in P_EXIT3_CANDIDATES:
            e_peak_entry = E_at_burst
            exit_type = "END_OF_DATA"
            exit_idx = N - 1
            exit_time_sec = np.nan

            for i in range(burst_trade_idx + 1, N):
                e_peak_entry = max(e_peak_entry, E_out[i])
                time_since = td.t_sec[i] - burst_t_sec

                # EXIT 4 always checked first
                if time_since > EXIT4_MAX_HOLD_SEC:
                    exit_type = "EXIT_4"
                    exit_idx = i
                    exit_time_sec = time_since
                    break

                # EXIT 3: vol_accel < 0 AND E < p_exit3 * E_peak_entry
                va_i = va_series[i]
                if (not np.isnan(va_i) and va_i < 0
                        and E_out[i] < p_exit3 * e_peak_entry):
                    exit_type = "EXIT_3"
                    exit_idx = i
                    exit_time_sec = time_since
                    break

            # PnL at exit
            exit_t_ns = td.timestamps[exit_idx]
            mid_at_exit = find_mid_at_time(
                qd.timestamps, qd.bid_prices, qd.ask_prices, exit_t_ns,
            )
            pnl_exit = direction * (mid_at_exit - mid_at_burst) if (
                np.isfinite(mid_at_exit) and np.isfinite(mid_at_burst)
            ) else np.nan

            exit3_results[str(p_exit3)] = {
                "exit_type": exit_type,
                "exit_time_sec": float(exit_time_sec) if np.isfinite(exit_time_sec) else None,
                "exit_idx": int(exit_idx),
                "pnl_at_exit": float(pnl_exit) if np.isfinite(pnl_exit) else None,
                "e_peak_entry": float(e_peak_entry),
            }

        # ── Sanity checks ─────────────────────────────────────────
        flags = []
        if np.isfinite(va_at_burst) and abs(va_at_burst) > 1e8:
            flags.append(f"Extreme vol_accel at burst: {va_at_burst:.0f}")
        if not np.isfinite(mid_at_burst):
            flags.append("mid_at_burst is NaN")

        result = {
            "ticker": ticker,
            "date": date,
            "event_idx": event_idx,
            "status": "success",
            "n_trades": td.n_trades,
            "tier": tier,
            # Vol_accel
            "va_at_burst": float(va_at_burst) if np.isfinite(va_at_burst) else None,
            "va_positive_at_burst": bool(np.isfinite(va_at_burst) and va_at_burst > 0),
            "va_nan_at_burst": bool(np.isnan(va_at_burst)),
            "time_to_neg_va_sec": float(time_to_neg_va) if np.isfinite(time_to_neg_va) else None,
            "va_post_burst_mean": float(np.mean(va_valid_after)) if len(va_valid_after) > 0 else None,
            "va_post_burst_median": float(np.median(va_valid_after)) if len(va_valid_after) > 0 else None,
            # EXIT 3 simulation
            "direction": direction,
            "mid_at_burst": float(mid_at_burst) if np.isfinite(mid_at_burst) else None,
            "delta_mid_5s": float(delta_mid_5s) if np.isfinite(delta_mid_5s) else None,
            "pnl_60s": float(pnl_60s) if np.isfinite(pnl_60s) else None,
            "exit3_results": exit3_results,
            "E_at_burst": float(E_at_burst),
            # Sanity
            "sanity_flags": flags,
            "sanity_ok": len(flags) == 0,
        }

        # Save full time series for selected events (visual deliverables)
        if save_trace:
            result["_trace"] = {
                "t_sec": td.t_sec.tolist(),
                "sizes": td.sizes.astype(float).tolist(),
                "va_series": [float(v) if np.isfinite(v) else None for v in va_series],
                "E_series": E_out.tolist(),
                "burst_trade_idx": burst_trade_idx,
                # Mid-price at trade timestamps (sample every 10th for size)
                "mid_at_trades": [],
            }
            # Compute mid at each trade for price trace
            step = max(1, N // 500)  # cap at ~500 points
            mid_samples = []
            for k in range(0, N, step):
                m = find_mid_at_time(
                    qd.timestamps, qd.bid_prices, qd.ask_prices,
                    td.timestamps[k],
                )
                mid_samples.append((float(td.t_sec[k]), float(m) if np.isfinite(m) else None))
            result["_trace"]["mid_samples"] = mid_samples

        return result

    except Exception as e:
        return {
            "ticker": ticker, "date": date, "event_idx": event_idx,
            "status": "error", "error": str(e),
            "traceback": tb_module.format_exc(),
        }


# ══════════════════════════════════════════════════════════════════════
# Visual deliverables
# ══════════════════════════════════════════════════════════════════════


def plot_vol_accel_traces(trace_results: list[dict], output_path: Path) -> None:
    """Visual 1: Volume acceleration trace for 3-5 representative bursts.

    Shows cumulative volume, V_ddot(t), and mid-price on shared time axis.
    """
    n_plots = min(5, len(trace_results))
    if n_plots == 0:
        log.warning("No trace results for vol_accel_trace plot")
        return

    fig, axes = plt.subplots(n_plots, 3, figsize=(18, 4 * n_plots))
    if n_plots == 1:
        axes = axes.reshape(1, -1)

    for row, r in enumerate(trace_results[:n_plots]):
        trace = r["_trace"]
        t = np.array(trace["t_sec"])
        sizes = np.array(trace["sizes"])
        va = np.array([v if v is not None else np.nan for v in trace["va_series"]])
        burst_idx = trace["burst_trade_idx"]
        burst_t = t[burst_idx]

        # Center time on burst
        t_rel = t - burst_t

        # Limit to [-30s, +90s] around burst for readability
        mask = (t_rel >= -30) & (t_rel <= 90)
        if np.sum(mask) < 10:
            mask = np.ones(len(t), dtype=bool)

        # Panel 1: Cumulative volume
        cumvol = np.cumsum(sizes)
        axes[row, 0].plot(t_rel[mask], cumvol[mask], color="steelblue", linewidth=0.5)
        axes[row, 0].axvline(0, color="red", linestyle="--", alpha=0.7, label="burst")
        axes[row, 0].set_ylabel("Cumulative shares")
        axes[row, 0].set_title(f"{r['ticker']} {r['date']} ({r['tier']})")
        axes[row, 0].legend(fontsize=8)

        # Panel 2: Vol accel
        va_mask = mask & np.isfinite(va)
        if np.any(va_mask):
            colors = np.where(va[va_mask] >= 0, "green", "red")
            axes[row, 1].scatter(t_rel[va_mask], va[va_mask], c=colors,
                                 s=1, alpha=0.5)
            axes[row, 1].axhline(0, color="gray", linewidth=0.5)
            axes[row, 1].axvline(0, color="red", linestyle="--", alpha=0.7)
        axes[row, 1].set_ylabel("V_ddot (shares/sec)")
        axes[row, 1].set_title("Volume acceleration")

        # Panel 3: Mid-price
        mid_samples = trace.get("mid_samples", [])
        if mid_samples:
            mt = np.array([s[0] for s in mid_samples if s[1] is not None])
            mp = np.array([s[1] for s in mid_samples if s[1] is not None])
            mt_rel = mt - burst_t
            pm = (mt_rel >= -30) & (mt_rel <= 90)
            if np.any(pm):
                axes[row, 2].plot(mt_rel[pm], mp[pm], color="navy", linewidth=0.8)
                axes[row, 2].axvline(0, color="red", linestyle="--", alpha=0.7)
        axes[row, 2].set_ylabel("Mid price ($)")
        axes[row, 2].set_title("Price")

    for ax in axes[-1, :]:
        ax.set_xlabel("Time relative to burst (sec)")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Written: {output_path}")


def plot_exit3_timing(results: list[dict], output_path: Path) -> None:
    """Visual 2: EXIT 3 timing analysis.

    Top row: time-to-exit distributions for each p_exit3.
    Bottom row: PnL at EXIT 3 vs PnL at 60s scatter.
    """
    p_values = P_EXIT3_CANDIDATES
    fig, axes = plt.subplots(2, len(p_values), figsize=(5 * len(p_values), 8))

    for col, p in enumerate(p_values):
        pk = str(p)
        exit3_times = []
        exit3_pnl = []
        pnl_60s_vals = []
        exit_types = {"EXIT_3": 0, "EXIT_4": 0, "END_OF_DATA": 0}

        for r in results:
            if r.get("status") != "success":
                continue
            e3 = r.get("exit3_results", {}).get(pk, {})
            et = e3.get("exit_type", "END_OF_DATA")
            exit_types[et] = exit_types.get(et, 0) + 1

            pnl_e = e3.get("pnl_at_exit")
            pnl_ref = r.get("pnl_60s")
            t_exit = e3.get("exit_time_sec")

            if et == "EXIT_3" and t_exit is not None:
                exit3_times.append(t_exit)
            if pnl_e is not None:
                exit3_pnl.append(pnl_e)
            if pnl_ref is not None:
                pnl_60s_vals.append(pnl_ref)

        # Top: time-to-exit histogram
        if exit3_times:
            axes[0, col].hist(exit3_times, bins=30, color="steelblue",
                              edgecolor="white", alpha=0.8)
        n_total = sum(exit_types.values())
        exit3_rate = exit_types["EXIT_3"] / n_total * 100 if n_total > 0 else 0
        exit4_rate = exit_types["EXIT_4"] / n_total * 100 if n_total > 0 else 0
        axes[0, col].set_title(
            f"p_exit3={p}\n"
            f"EXIT3: {exit3_rate:.0f}% | EXIT4: {exit4_rate:.0f}%"
        )
        axes[0, col].set_xlabel("Time to EXIT 3 (sec)")
        axes[0, col].set_ylabel("Count")

        # Bottom: PnL at exit vs PnL at 60s
        n_pairs = min(len(exit3_pnl), len(pnl_60s_vals))
        if n_pairs > 0:
            x = np.array(pnl_60s_vals[:n_pairs])
            y = np.array(exit3_pnl[:n_pairs])
            axes[1, col].scatter(x, y, s=3, alpha=0.3, color="steelblue")
            lim = max(abs(x).max(), abs(y).max()) * 1.1 if len(x) > 0 else 1
            axes[1, col].plot([-lim, lim], [-lim, lim], "r--", linewidth=0.5,
                              label="y=x")
            axes[1, col].set_xlim(-lim, lim)
            axes[1, col].set_ylim(-lim, lim)
            axes[1, col].legend(fontsize=8)
            # Mean PnL comparison
            mean_exit = np.mean(y)
            mean_60 = np.mean(x)
            axes[1, col].set_xlabel(
                f"PnL at 60s (mean ${mean_60:.3f})"
            )
            axes[1, col].set_ylabel(
                f"PnL at exit (mean ${mean_exit:.3f})"
            )

    fig.suptitle("EXIT 3 Timing Analysis", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Written: {output_path}")


def plot_exit3_threshold_calibration(results: list[dict], output_path: Path) -> None:
    """Visual 3: EXIT 3 threshold calibration.

    Compares PnL captured across p_exit3 values and by tier.
    """
    tiers = ["tight", "medium", "wide"]
    p_values = P_EXIT3_CANDIDATES

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Panel 1: Mean PnL at exit vs p_exit3
    mean_pnl_by_p = []
    median_pnl_by_p = []
    exit3_rate_by_p = []
    for p in p_values:
        pk = str(p)
        pnls = []
        n_exit3 = 0
        n_total = 0
        for r in results:
            if r.get("status") != "success":
                continue
            e3 = r.get("exit3_results", {}).get(pk, {})
            pnl = e3.get("pnl_at_exit")
            if pnl is not None:
                pnls.append(pnl)
                n_total += 1
                if e3.get("exit_type") == "EXIT_3":
                    n_exit3 += 1
        mean_pnl_by_p.append(np.mean(pnls) if pnls else 0)
        median_pnl_by_p.append(np.median(pnls) if pnls else 0)
        exit3_rate_by_p.append(n_exit3 / n_total * 100 if n_total > 0 else 0)

    axes[0].bar(range(len(p_values)), mean_pnl_by_p, color="steelblue",
                tick_label=[str(p) for p in p_values])
    axes[0].set_xlabel("p_exit3")
    axes[0].set_ylabel("Mean PnL at exit ($)")
    axes[0].set_title("Mean PnL vs p_exit3")
    ax0_twin = axes[0].twinx()
    ax0_twin.plot(range(len(p_values)), exit3_rate_by_p, "ro-", markersize=5)
    ax0_twin.set_ylabel("EXIT 3 fire rate (%)", color="red")

    # Panel 2: PnL captured / PnL available (capture ratio)
    capture_by_p = {str(p): [] for p in p_values}
    for r in results:
        if r.get("status") != "success":
            continue
        pnl_60 = r.get("pnl_60s")
        if pnl_60 is None or abs(pnl_60) < 1e-6:
            continue
        for p in p_values:
            pk = str(p)
            e3 = r.get("exit3_results", {}).get(pk, {})
            pnl_e = e3.get("pnl_at_exit")
            if pnl_e is not None:
                capture_by_p[pk].append(pnl_e / pnl_60)

    capture_medians = []
    for p in p_values:
        pk = str(p)
        arr = np.array(capture_by_p[pk])
        arr = arr[np.isfinite(arr)]
        capture_medians.append(np.median(arr) if len(arr) > 0 else 0)

    axes[1].bar(range(len(p_values)), capture_medians, color="seagreen",
                tick_label=[str(p) for p in p_values])
    axes[1].axhline(1.0, color="gray", linestyle="--", linewidth=0.5)
    axes[1].set_xlabel("p_exit3")
    axes[1].set_ylabel("Median PnL capture ratio")
    axes[1].set_title("PnL captured vs available (60s)")

    # Panel 3: By tier at p_exit3=0.7 (middle candidate)
    ref_p = "0.7"
    tier_means = []
    tier_exit3_rates = []
    for t in tiers:
        pnls = []
        n_exit3 = 0
        n_total = 0
        for r in results:
            if r.get("status") != "success" or r.get("tier") != t:
                continue
            e3 = r.get("exit3_results", {}).get(ref_p, {})
            pnl = e3.get("pnl_at_exit")
            if pnl is not None:
                pnls.append(pnl)
                n_total += 1
                if e3.get("exit_type") == "EXIT_3":
                    n_exit3 += 1
        tier_means.append(np.mean(pnls) if pnls else 0)
        tier_exit3_rates.append(n_exit3 / n_total * 100 if n_total > 0 else 0)

    x = range(len(tiers))
    axes[2].bar(x, tier_means, color="coral", tick_label=tiers)
    axes[2].set_xlabel("Spread tier")
    axes[2].set_ylabel("Mean PnL at exit ($)")
    axes[2].set_title(f"PnL by tier (p_exit3={ref_p})")
    ax2_twin = axes[2].twinx()
    ax2_twin.plot(x, tier_exit3_rates, "bo-", markersize=5)
    ax2_twin.set_ylabel("EXIT 3 fire rate (%)", color="blue")

    fig.suptitle("EXIT 3 Threshold Calibration", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Written: {output_path}")


# ══════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(description="Phase D: Volume Acceleration")
    parser.add_argument("--max-events", type=int, default=None,
                        help="Limit to N events for testing")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from latest checkpoint")
    parser.add_argument("--workers", type=int, default=8,
                        help="Number of parallel workers")
    args = parser.parse_args()

    log.info("=" * 70)
    log.info("Phase D -- Volume Acceleration Validation")
    log.info("=" * 70)

    # ── Load event catalog ────────────────────────────────────────
    all_events = list_events(min_mom=50.0, require_date=True)
    log.info(f"Total events in catalog: {len(all_events)}")

    # Test split enforcement
    holdout_path = CONFIG_DIR / "holdout_boundary.json"
    with open(holdout_path) as f:
        holdout = json.load(f)
    test_start = holdout["test_split_start_date"]
    val_start = holdout.get("val_split_start_date", "2023-11-17")

    events = [e for e in all_events if e["date"] < test_start]
    assert_test_split_not_touched([e["date"] for e in events])
    log.info(f"Events for Phase D: {len(events)} (train+val, before {test_start})")

    if args.max_events:
        events = events[:args.max_events]
        log.info(f"Limited to {len(events)} events (--max-events)")

    # ── Load Phase C per-event results for burst metadata ─────────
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
        log.info(f"Loaded {len(phase_c_by_key)} Phase C results for burst metadata")
    else:
        log.warning("Phase C results not found. Will use E(t) peak for burst detection.")

    # ── Load Hawkes parameters ────────────────────────────────────
    hawkes_path = CONFIG_DIR / "hawkes_params.json"
    if not hawkes_path.exists():
        log.error("config/hawkes_params.json not found. Run Phase A first.")
        sys.exit(1)
    with open(hawkes_path) as f:
        hawkes_median = json.load(f)
    log.info(f"Loaded median Hawkes params: beta={hawkes_median['beta']:.1f}")

    # Per-event Phase A fitted params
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
        log.info(f"Loaded {len(per_event_params)} per-event Hawkes params from Phase A")
    else:
        log.warning("Phase A per-event results not found. Using median params.")

    # Load Q_bar tiers
    qbar_path = CONFIG_DIR / "q_bar_tiers.json"
    if not qbar_path.exists():
        log.error("config/q_bar_tiers.json not found. Run Phase B first.")
        sys.exit(1)
    with open(qbar_path) as f:
        q_bar_cfg = json.load(f)

    # ── Select trace events (for visual 1) ────────────────────────
    # Pick 5 events with the most trades from different tiers
    sorted_by_trades = sorted(
        [e for e in events if (e["ticker"], e["date"]) in phase_c_by_key],
        key=lambda e: phase_c_by_key.get(
            (e["ticker"], e["date"]), {}
        ).get("n_trades", 0),
        reverse=True,
    )
    trace_events = set()
    tier_counts = {"tight": 0, "medium": 0, "wide": 0}
    for e in sorted_by_trades:
        key = (e["ticker"], e["date"])
        t = phase_c_by_key.get(key, {}).get("tier", "medium")
        if tier_counts.get(t, 0) < 2 and len(trace_events) < 5:
            trace_events.add(key)
            tier_counts[t] = tier_counts.get(t, 0) + 1

    log.info(f"Selected {len(trace_events)} events for trace visualization")

    # ── Build work items ──────────────────────────────────────────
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
            "save_trace": key in trace_events,
        })
    log.info(
        f"Work items: {len(work_items)}, "
        f"{n_with_per_event} with per-event Hawkes params"
    )

    # ── Resume from checkpoint ────────────────────────────────────
    completed_results = []
    start_idx = 0
    if args.resume:
        ckpt = load_latest_checkpoint()
        if ckpt is not None:
            start_idx, state = ckpt
            completed_results = state.get("results", [])
            log.info(f"Resuming from event {start_idx} with {len(completed_results)} results")

    # ── Process events ────────────────────────────────────────────
    remaining_items = work_items[start_idx:]
    log.info(f"Processing {len(remaining_items)} events with {args.workers} workers")
    t_start = time.time()
    n_completed = len(completed_results)
    n_errors = 0
    n_skipped = 0

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(_process_event, item): item
            for item in remaining_items
        }

        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as e:
                item = futures[future]
                log.error(
                    f"Worker exception for {item['ticker']} {item['date']}: {e}",
                    exc_info=True,
                )
                result = {
                    "ticker": item["ticker"], "date": item["date"],
                    "event_idx": item["event_idx"],
                    "status": "error", "error": str(e),
                }

            completed_results.append(result)
            n_completed += 1

            if result.get("status") == "error":
                n_errors += 1
                log.error(
                    f"Event {result.get('event_idx')} {result.get('ticker')} "
                    f"{result.get('date')}: {result.get('error')}"
                )
            elif result.get("status") == "skipped":
                n_skipped += 1
            else:
                if not result.get("sanity_ok", True):
                    log.warning(
                        f"Sanity flags for {result['ticker']} {result['date']}: "
                        f"{result['sanity_flags']}"
                    )

            if n_completed % CHECKPOINT_INTERVAL == 0:
                save_checkpoint(n_completed, {"results": completed_results})
                log_progress(n_completed, len(work_items), t_start)

    elapsed = time.time() - t_start
    n_success = sum(1 for r in completed_results if r.get("status") == "success")
    log.info(
        f"Processing complete: {n_success} success, {n_skipped} skipped, "
        f"{n_errors} errors in {elapsed / 60:.1f}min"
    )

    # ── Save full results ─────────────────────────────────────────
    # Strip trace data from full results (too large) but keep summary
    results_for_json = []
    trace_results = []
    for r in completed_results:
        if "_trace" in r:
            trace_results.append(r)
            r_copy = {k: v for k, v in r.items() if k != "_trace"}
            results_for_json.append(r_copy)
        else:
            results_for_json.append(r)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_json_atomic(results_for_json, RESULTS_DIR / "phase_d_full_results.json")

    # ── Aggregate statistics ──────────────────────────────────────
    success = [r for r in completed_results if r.get("status") == "success"]

    # Vol_accel statistics
    va_at_burst_vals = [r["va_at_burst"] for r in success if r.get("va_at_burst") is not None]
    va_positive_rate = sum(1 for r in success if r.get("va_positive_at_burst")) / len(success)
    va_nan_rate = sum(1 for r in success if r.get("va_nan_at_burst")) / len(success)
    time_to_neg = [r["time_to_neg_va_sec"] for r in success if r.get("time_to_neg_va_sec") is not None]

    va_stats = {
        "n_events": len(success),
        "va_at_burst_positive_rate": round(va_positive_rate, 4),
        "va_at_burst_nan_rate": round(va_nan_rate, 4),
        "va_at_burst_mean": round(float(np.mean(va_at_burst_vals)), 2) if va_at_burst_vals else None,
        "va_at_burst_median": round(float(np.median(va_at_burst_vals)), 2) if va_at_burst_vals else None,
        "va_at_burst_std": round(float(np.std(va_at_burst_vals)), 2) if va_at_burst_vals else None,
        "time_to_neg_va_median_sec": round(float(np.median(time_to_neg)), 2) if time_to_neg else None,
        "time_to_neg_va_mean_sec": round(float(np.mean(time_to_neg)), 2) if time_to_neg else None,
        "time_to_neg_va_p25_sec": round(float(np.percentile(time_to_neg, 25)), 2) if time_to_neg else None,
        "time_to_neg_va_p75_sec": round(float(np.percentile(time_to_neg, 75)), 2) if time_to_neg else None,
    }

    # By tier
    va_by_tier = {}
    for tier in ["tight", "medium", "wide"]:
        tier_r = [r for r in success if r.get("tier") == tier]
        if not tier_r:
            continue
        n_t = len(tier_r)
        va_pos = sum(1 for r in tier_r if r.get("va_positive_at_burst")) / n_t
        va_nan = sum(1 for r in tier_r if r.get("va_nan_at_burst")) / n_t
        va_vals = [r["va_at_burst"] for r in tier_r if r.get("va_at_burst") is not None]
        va_by_tier[tier] = {
            "n_events": n_t,
            "va_positive_rate": round(va_pos, 4),
            "va_nan_rate": round(va_nan, 4),
            "va_median": round(float(np.median(va_vals)), 2) if va_vals else None,
        }

    # EXIT 3 statistics by p_exit3
    exit3_stats = {}
    for p in P_EXIT3_CANDIDATES:
        pk = str(p)
        n_exit3 = 0
        n_exit4 = 0
        n_eod = 0
        pnl_at_exit = []
        pnl_60 = []
        exit_times = []

        for r in success:
            e3 = r.get("exit3_results", {}).get(pk, {})
            et = e3.get("exit_type", "END_OF_DATA")
            if et == "EXIT_3":
                n_exit3 += 1
                t_e = e3.get("exit_time_sec")
                if t_e is not None:
                    exit_times.append(t_e)
            elif et == "EXIT_4":
                n_exit4 += 1
            else:
                n_eod += 1

            pe = e3.get("pnl_at_exit")
            if pe is not None:
                pnl_at_exit.append(pe)
            p60 = r.get("pnl_60s")
            if p60 is not None:
                pnl_60.append(p60)

        n_total = n_exit3 + n_exit4 + n_eod
        exit3_stats[pk] = {
            "exit3_rate": round(n_exit3 / n_total, 4) if n_total > 0 else 0,
            "exit4_rate": round(n_exit4 / n_total, 4) if n_total > 0 else 0,
            "eod_rate": round(n_eod / n_total, 4) if n_total > 0 else 0,
            "n_exit3": n_exit3,
            "n_exit4": n_exit4,
            "mean_pnl_at_exit": round(float(np.mean(pnl_at_exit)), 4) if pnl_at_exit else None,
            "median_pnl_at_exit": round(float(np.median(pnl_at_exit)), 4) if pnl_at_exit else None,
            "mean_pnl_60s": round(float(np.mean(pnl_60)), 4) if pnl_60 else None,
            "median_exit3_time_sec": round(float(np.median(exit_times)), 2) if exit_times else None,
        }

    summary = {
        "phase": "D",
        "description": "Volume Acceleration Validation",
        "calibration_date": time.strftime("%Y-%m-%d"),
        "n_events_processed": len(completed_results),
        "n_success": n_success,
        "n_skipped": n_skipped,
        "n_errors": n_errors,
        "elapsed_minutes": round(elapsed / 60, 1),
        "vol_accel_stats": va_stats,
        "vol_accel_by_tier": va_by_tier,
        "exit3_stats": exit3_stats,
    }

    write_json_atomic(summary, RESULTS_DIR / "phase_d_summary.json")
    log.info(f"Vol_accel positive at burst: {va_positive_rate:.1%}")
    log.info(f"Vol_accel NaN at burst: {va_nan_rate:.1%}")
    for pk, s in exit3_stats.items():
        log.info(
            f"p_exit3={pk}: EXIT3 rate={s['exit3_rate']:.1%}, "
            f"EXIT4 rate={s['exit4_rate']:.1%}, "
            f"mean PnL=${s.get('mean_pnl_at_exit', 0):.4f}"
        )

    # ── Visual deliverables ───────────────────────────────────────
    log.info("Generating visual deliverables...")

    if trace_results:
        plot_vol_accel_traces(trace_results, RESULTS_DIR / "vol_accel_trace.png")
    else:
        log.warning("No trace results available for vol_accel_trace.png")

    plot_exit3_timing(success, RESULTS_DIR / "exit3_timing_analysis.png")
    plot_exit3_threshold_calibration(success, RESULTS_DIR / "exit3_threshold_calibration.png")

    # ── Cleanup ───────────────────────────────────────────────────
    cleanup_checkpoints()

    log.info("=" * 70)
    log.info("Phase D complete.")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
