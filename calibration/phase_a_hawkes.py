"""
Phase A -- Iteration 7: K=1 Univariate Fixed-Beta Hawkes Calibration (Online Refitting)

Univariate model: cross-excitation dropped (collapsed to 1e-8 across all 2162 events
in iter 6). At beta=0.1 (7s memory), Lee-Ready classification noise corrupts buy/sell
direction — cross-excitation is not reliably identifiable from noisy trade labels.

MLE fits 4 parameters: alpha_self_buy, alpha_self_sell, mu_buy, mu_sell.
Beta is a fixed design constant (BETA_FIXED = 0.1, half-life ~6.93s).

Constant online refitting architecture:
  Step 1 (Online Calibration): For each training event, cold-start fit on the
         first ~1000 trades, then warm-start refit every 50 trades through
         the full sequence using a truncated window (W=10K).
  Step 2: Rho sweep across {0.99, 0.995, 0.999, 0.9995}.
  Step 3: Visual deliverables (n_base distribution, convergence, traces).
  Step 4: Write final median params to config/hawkes_params.json.

Preconditions:
  - Phase 0 and 0.5 must be complete
  - config/splits.json and config/holdout_boundary.json must exist
  - Test split is NEVER touched

Usage:
    cd d:\\Trading Research\\hawkes-ofi-impact
    python -m calibration.phase_a_hawkes [--max-events N] [--resume] [--workers N]
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Project imports ─────────────────────────────────────────────────────

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.schemas.mom_db import FILTERED_DIR, CONFIG_DIR
from data.loaders.trades import load_trades
from data.loaders.quotes import load_quotes
from core.hawkes.engine import (
    HawkesEngine, hawkes_replay, hawkes_log_likelihood,
    _branching_ratio_2x2_scalar,
)
from core.hawkes.forgetting import (
    fit_hawkes_forgetting, fit_online, HawkesParams,
    _weighted_log_likelihood, _weighted_ll_and_grad,
)

# ── Constants ───────────────────────────────────────────────────────────

PHASE_NAME = "phase_a_iter7"
CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "checkpoints"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "phase_a"
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"

DEFAULT_RHO = 0.99
BETA_FIXED = 0.1              # design constant: half-life = ln(2)/0.1 ~ 6.93s
RHO_SWEEP_VALUES = [0.98, 0.99, 0.995, 0.999]
DEFAULT_REFIT_INTERVAL = 50   # refit every N trades
DEFAULT_WINDOW_SIZE = 10000   # max trades in MLE window
DEFAULT_COLD_START = 1000     # initial cold-start window size

# ── Logging ─────────────────────────────────────────────────────────────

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


# ── Lee-Ready sign classification (vectorized) ─────────────────────────

from numba import njit

@njit(cache=True)
def _lee_ready_signs(trade_px, trade_ts, quote_mid, quote_ts):
    """Lee-Ready: trade price vs. prevailing mid. Returns int8 +1/-1."""
    n = len(trade_ts)
    signs = np.empty(n, dtype=np.int8)
    q_idx = 0
    last_sign = np.int8(1)
    nq = len(quote_ts)
    for i in range(n):
        while q_idx < nq - 1 and quote_ts[q_idx + 1] <= trade_ts[i]:
            q_idx += 1
        if q_idx < nq:
            mid = quote_mid[q_idx]
            if mid > 0.0:
                if trade_px[i] > mid:
                    last_sign = np.int8(1)
                elif trade_px[i] < mid:
                    last_sign = np.int8(-1)
        signs[i] = last_sign
    return signs


@njit(cache=True)
def _tick_test_signs(prices):
    """Tick test fallback when no quotes available."""
    n = len(prices)
    signs = np.empty(n, dtype=np.int8)
    signs[0] = np.int8(1)
    for i in range(1, n):
        if prices[i] > prices[i - 1]:
            signs[i] = np.int8(1)
        elif prices[i] < prices[i - 1]:
            signs[i] = np.int8(-1)
        else:
            signs[i] = signs[i - 1]
    return signs


def classify_sides(trades, quotes) -> np.ndarray:
    """Classify trade sides. Returns int8 array of +1/-1."""
    if quotes is not None and quotes.n_quotes > 0:
        mid = (quotes.bid_prices + quotes.ask_prices) / 2.0
        return _lee_ready_signs(
            trades.prices, trades.timestamps, mid, quotes.timestamps,
        )
    else:
        return _tick_test_signs(trades.prices)


# ── Assert test-split safety ────────────────────────────────────────────

def assert_test_split_not_touched(event_dates: list[str]) -> None:
    """Assert no events fall in the test split. Raises ValueError if violated."""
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


def _load_splits():
    """Load splits.json."""
    splits_path = CONFIG_DIR / "splits.json"
    if not splits_path.exists():
        raise FileNotFoundError(
            "config/splits.json not found. Run Phase 0.5 first."
        )
    with open(splits_path) as f:
        return json.load(f)


# ── Checkpointing ──────────────────────────────────────────────────────

CHECKPOINT_INTERVAL = 50  # events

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


# ── Config backup ──────────────────────────────────────────────────────

def backup_config(config_filename: str, iteration: int = 4) -> None:
    src = CONFIG_DIR / config_filename
    if not src.exists():
        return
    stem = src.stem
    backup_name = f"{stem}_phase_a_iter{iteration}.json"
    dst = src.parent / backup_name
    shutil.copy2(src, dst)
    log.info(f"Config backed up: {src} -> {dst}")


# ── Single event: load data ────────────────────────────────────────────

def _load_event_data(ticker: str, date: str):
    """Load trades and sides for a single event. Returns (t_sec, sides, lambda_ref, T, n_trades) or None."""
    try:
        candidates = list(FILTERED_DIR.glob(f"{ticker}_{date}_*"))
        if not candidates:
            return None
        mom = float(candidates[0].name.split("_")[2])
        trades = load_trades(ticker, date, mom)
    except Exception:
        return None

    if trades.n_trades < 100:
        return None

    duration = trades.t_sec[-1] if trades.n_trades > 1 else 0.0
    if duration < 1.0:
        return None
    lambda_ref = trades.n_trades / duration

    try:
        candidates = list(FILTERED_DIR.glob(f"{ticker}_{date}_*"))
        qpath = candidates[0] / "quotes.parquet" if candidates else None
        if qpath and qpath.exists():
            mom = float(candidates[0].name.split("_")[2])
            quotes = load_quotes(ticker, date, mom)
        else:
            quotes = None
    except Exception:
        quotes = None

    sides = classify_sides(trades, quotes)
    T = float(trades.t_sec[-1])

    return trades.t_sec, sides, lambda_ref, T, trades.n_trades


# ══════════════════════════════════════════════════════════════════════════
# Online refitting worker — cold start + constant warm-start refits
# ══════════════════════════════════════════════════════════════════════════

def _online_fit_worker(args: dict) -> dict:
    """Online refit calibration: cold-start then refit every N trades.

    1. Cold-start fit on first cold_start_size trades (5 restarts)
    2. Warm-start refit every refit_interval trades (1 restart = warm only)
    3. Uses truncated window of window_size for each refit
    4. Records param snapshots at ~10 points for convergence visualization
    """
    ticker = args["ticker"]
    date = args["date"]
    rho = args["rho"]
    beta_fixed = args.get("beta_fixed", BETA_FIXED)
    refit_interval = args.get("refit_interval", DEFAULT_REFIT_INTERVAL)
    window_size = args.get("window_size", DEFAULT_WINDOW_SIZE)
    cold_start_size = args.get("cold_start_size", DEFAULT_COLD_START)

    try:
        data = _load_event_data(ticker, date)
        if data is None:
            return {
                "ticker": ticker, "date": date,
                "status": "skipped", "reason": "load failed or too few trades",
            }

        t_sec, sides, lambda_ref, T, n_trades = data

        # Ensure cold start doesn't exceed event length
        cold_end = min(cold_start_size, n_trades)
        if cold_end < 100:
            return {
                "ticker": ticker, "date": date,
                "status": "skipped", "reason": f"too few trades for cold start ({cold_end})",
            }

        t_total_start = time.perf_counter()

        # ── 1. Cold-start fit (5 restarts) ──
        t0 = time.perf_counter()
        params = fit_hawkes_forgetting(
            t_sec=t_sec[:cold_end],
            sides=sides[:cold_end],
            rho=rho,
            lambda_ref=lambda_ref,
            T=float(t_sec[cold_end - 1]),
            n_restarts=5,
            beta_fixed=beta_fixed,
        )
        cold_start_ms = (time.perf_counter() - t0) * 1000

        # ── 2. Constant online refitting ──
        refit_points = list(range(
            cold_end + refit_interval,
            n_trades + 1,
            refit_interval,
        ))
        # Include final point if not aligned
        if refit_points and refit_points[-1] < n_trades:
            refit_points.append(n_trades)
        elif not refit_points and n_trades > cold_end:
            refit_points = [n_trades]

        n_total_refits = len(refit_points)
        # Record param snapshots at ~10 evenly-spaced points
        snapshot_interval = max(n_total_refits // 10, 1)

        refit_times = []
        snapshots = []
        refit_count = 0

        for end_idx in refit_points:
            w_start = max(0, end_idx - window_size)

            t_refit = time.perf_counter()
            params = fit_online(
                t_sec=t_sec[w_start:end_idx],
                sides=sides[w_start:end_idx],
                rho=rho,
                lambda_ref=lambda_ref,
                prev_params=params,
                T=float(t_sec[end_idx - 1]),
                n_restarts=1,  # warm start only for speed
                beta_fixed=beta_fixed,
            )
            refit_ms = (time.perf_counter() - t_refit) * 1000
            refit_times.append(refit_ms)
            refit_count += 1

            # Record snapshot at intervals and always at the final refit
            if refit_count % snapshot_interval == 0 or end_idx == refit_points[-1]:
                n_base_snap = max(params.alpha_buy_self, params.alpha_sell_self) / params.beta
                snapshots.append({
                    "event_idx": end_idx,
                    "alpha_buy_self": params.alpha_buy_self,
                    "alpha_sell_self": params.alpha_sell_self,
                    "mu_buy": params.mu_buy,
                    "mu_sell": params.mu_sell,
                    "n_base": n_base_snap,
                    "refit_ms": refit_ms,
                })

        total_ms = (time.perf_counter() - t_total_start) * 1000

        # ── 3. Final metrics ──
        n_base = max(params.alpha_buy_self, params.alpha_sell_self) / params.beta

        alpha_upper = 0.90 * beta_fixed
        alpha_at_upper = bool(any(
            a > alpha_upper - 0.001
            for a in [params.alpha_buy_self, params.alpha_sell_self]
        ))

        return {
            "ticker": ticker, "date": date,
            "status": "success",
            "n_trades": n_trades,
            "lambda_ref": lambda_ref,
            "total_ms": total_ms,
            "cold_start_ms": cold_start_ms,
            "n_refits": refit_count,
            "median_refit_ms": float(np.median(refit_times)) if refit_times else 0,
            "max_refit_ms": float(np.max(refit_times)) if refit_times else 0,
            "final_params": {
                "alpha_buy_self": params.alpha_buy_self,
                "alpha_sell_self": params.alpha_sell_self,
                "mu_buy": params.mu_buy,
                "mu_sell": params.mu_sell,
                "beta": params.beta,
            },
            "log_likelihood": params.log_likelihood,
            "n_base": n_base,
            "beta_fixed": beta_fixed,
            "alpha_at_upper_bound": alpha_at_upper,
            "param_snapshots": snapshots,
        }

    except Exception as e:
        return {
            "ticker": ticker, "date": date,
            "status": "error",
            "error": str(e),
            "traceback": traceback.format_exc(),
        }


# ══════════════════════════════════════════════════════════════════════════
# Visual deliverables
# ══════════════════════════════════════════════════════════════════════════

def _plot_beta_distribution(results: list[dict]) -> None:
    """Beta is fixed — show n_base distribution instead."""
    n_bases = [
        r["n_base"]
        for r in results if r.get("status") == "success"
    ]
    if len(n_bases) < 3:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(n_bases, bins=30, color="steelblue", edgecolor="black", alpha=0.8)
    ax.axvline(np.median(n_bases), color="red", ls="--", label=f"Median={np.median(n_bases):.3f}")
    ax.axvline(0.90, color="orange", ls="--", alpha=0.7, label="n_base ceiling (0.90)")
    ax.set_xlabel("n_base (branching ratio)")
    ax.set_ylabel("Count")
    ax.set_title(f"n_base Distribution (K=1, univariate, beta_fixed={BETA_FIXED})")
    ax.legend()

    above_090 = sum(1 for n in n_bases if n > 0.90)
    ax.text(
        0.95, 0.95,
        f"n_base > 0.90: {above_090}/{len(n_bases)} ({above_090/len(n_bases):.1%})\n"
        f"beta_fixed = {BETA_FIXED} (half-life = {np.log(2)/BETA_FIXED:.2f}s)",
        transform=ax.transAxes, ha="right", va="top",
        fontsize=9, bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    out = RESULTS_DIR / "n_base_distribution.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out}")


def _plot_rho_validation(rho_results: dict) -> None:
    """Bar chart comparing LL and n_base across rho values."""
    rho_vals = sorted(rho_results.keys(), key=float)
    if len(rho_vals) < 2:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    median_lls = [rho_results[r]["median_ll"] for r in rho_vals]
    median_nbases = [rho_results[r]["median_n_base"] for r in rho_vals]
    median_times = [rho_results[r].get("median_total_ms", 0) for r in rho_vals]

    rho_labels = [str(r) for r in rho_vals]

    axes[0].bar(rho_labels, median_lls, color="steelblue")
    axes[0].set_xlabel("rho")
    axes[0].set_ylabel("Median Log-Likelihood")
    axes[0].set_title("LL by Forgetting Rate")

    axes[1].bar(rho_labels, median_nbases, color="coral")
    axes[1].set_xlabel("rho")
    axes[1].set_ylabel("Median n_base")
    axes[1].set_title("Branching Ratio by rho")
    axes[1].axhline(1.0, color="gray", ls="--", alpha=0.5)

    axes[2].bar(rho_labels, median_times, color="seagreen")
    axes[2].set_xlabel("rho")
    axes[2].set_ylabel("Median Fit Time (ms)")
    axes[2].set_title("Fit Time by rho")

    plt.tight_layout()
    out = RESULTS_DIR / "rho_validation.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out}")


def _plot_convergence(results: list[dict]) -> None:
    """Plot refit timing distribution and parameter convergence from snapshots."""
    # Collect all refit times across events
    all_refit_times = []
    for r in results:
        if r.get("status") == "success":
            for snap in r.get("param_snapshots", []):
                all_refit_times.append(snap["refit_ms"])

    if len(all_refit_times) < 5:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel 1: Refit time histogram
    axes[0].hist(all_refit_times, bins=40, color="steelblue", edgecolor="black", alpha=0.8)
    median_rt = np.median(all_refit_times)
    axes[0].axvline(median_rt, color="red", ls="--", label=f"Median={median_rt:.0f}ms")
    axes[0].axvline(500, color="orange", ls="--", label="500ms budget")
    axes[0].set_xlabel("Refit Time (ms)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Online Refit Convergence Speed")
    axes[0].legend()

    # Panel 2: n_base trajectory for first event with enough snapshots
    for r in results:
        if r.get("status") == "success" and len(r.get("param_snapshots", [])) > 3:
            snaps = r["param_snapshots"]
            event_idxs = [s["event_idx"] for s in snaps]
            n_bases = [s["n_base"] for s in snaps]

            axes[1].plot(event_idxs, n_bases, "o-", markersize=3, label="n_base", color="blue")
            axes[1].axhline(0.90, color="orange", ls="--", alpha=0.5, label="ceiling (0.90)")
            axes[1].set_xlabel("Trades Processed")
            axes[1].set_ylabel("n_base")
            axes[1].set_title(f"n_base Trajectory: {r['ticker']} {r['date']} (beta={BETA_FIXED})")
            axes[1].legend(fontsize=8)
            break

    plt.tight_layout()
    out = RESULTS_DIR / "convergence.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out}")


def _plot_example_traces(results: list[dict]) -> None:
    """Plot E(t), lambda(t) for 3 example events using final params.

    Selects events from the top quartile by n_trades to show meaningful
    activity (not low-volume stocks).
    """
    successful = [r for r in results if r.get("status") == "success"]
    if len(successful) < 1:
        return

    # Pick from top quartile by n_trades
    successful_sorted = sorted(successful, key=lambda r: r["n_trades"], reverse=True)
    top_quartile = successful_sorted[:max(1, len(successful_sorted) // 4)]
    # Pick 3 evenly spaced from top quartile for variety
    if len(top_quartile) >= 3:
        step = len(top_quartile) // 3
        candidates = [top_quartile[0], top_quartile[step], top_quartile[2 * step]]
    else:
        candidates = top_quartile

    n_examples = min(3, len(candidates))
    fig, axes = plt.subplots(3, n_examples, figsize=(6 * n_examples, 12))
    if n_examples == 1:
        axes = axes.reshape(-1, 1)
    fig.suptitle("Hawkes Traces (K=1, Online Refit)", fontsize=14, y=0.98)

    for col, r in enumerate(candidates[:n_examples]):
        ticker = r["ticker"]
        date = r["date"]
        fp = r["final_params"]

        data = _load_event_data(ticker, date)
        if data is None:
            continue
        t_sec, sides, lambda_ref, T, n_trades = data

        N = len(t_sec)
        out_lb = np.empty(N, dtype=np.float64)
        out_ls = np.empty(N, dtype=np.float64)
        out_E = np.empty(N, dtype=np.float64)
        out_Ed = np.empty(N, dtype=np.float64)
        out_lh = np.empty(N, dtype=np.float64)
        out_nb = np.empty(N, dtype=np.float64)

        hawkes_replay(
            t_sec, sides,
            fp["alpha_buy_self"], 0.0,
            fp["alpha_sell_self"], 0.0,
            fp["mu_buy"], fp["mu_sell"],
            fp["beta"], lambda_ref, 0.98, 0.01, 0.1,
            out_lb, out_ls, out_E, out_Ed, out_lh, out_nb,
        )

        t_min = t_sec / 60.0

        # Row 0: E(t) and Edot(t)
        ax = axes[0, col]
        ax.plot(t_min, out_E, linewidth=0.5, color="blue", label="E(t)")
        ax.set_title(f"{ticker} {date}", fontsize=10)
        ax.set_ylabel("E(t)")
        ax.tick_params(labelsize=8)
        ax2 = ax.twinx()
        ax2.plot(t_min, out_Ed, linewidth=0.5, color="red", alpha=0.7)
        ax2.set_ylabel("Edot", color="red")
        ax2.tick_params(labelsize=8)

        # Row 1: lambda_hat(t)
        ax = axes[1, col]
        ax.plot(t_min, out_lh, linewidth=0.5, color="green")
        ax.axhline(lambda_ref, color="gray", ls="--", alpha=0.5, label=f"lam_ref={lambda_ref:.1f}")
        ax.set_ylabel("lambda_hat")
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=8)

        # Row 2: lambda_buy and lambda_sell
        ax = axes[2, col]
        ax.plot(t_min, out_lb, linewidth=0.5, color="green", alpha=0.7, label="lam_buy")
        ax.plot(t_min, out_ls, linewidth=0.5, color="red", alpha=0.7, label="lam_sell")
        ax.set_ylabel("lambda(t)")
        ax.set_xlabel("Time (min)")
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=8)

    plt.tight_layout()
    out = RESULTS_DIR / "hawkes_traces.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out}")


# ── Numba warmup ────────────────────────────────────────────────────────

def _warmup_numba():
    """Warmup all JIT-compiled functions before forking."""
    log.info("Warming up Numba JIT...")
    t_dummy = np.linspace(0, 10, 200, dtype=np.float64)
    s_dummy = np.ones(200, dtype=np.int8)
    s_dummy[::2] = -1

    _weighted_log_likelihood(
        t_dummy, s_dummy,
        0.1, 0.1,
        1.0, 1.0,
        50.0, 10.0, 0.999,
    )

    _weighted_ll_and_grad(
        t_dummy, s_dummy,
        0.1, 0.1,
        1.0, 1.0,
        50.0, 10.0, 0.999,
    )

    out = np.empty(200, dtype=np.float64)
    hawkes_replay(
        t_dummy, s_dummy,
        0.1, 0.05, 0.1, 0.05,
        1.0, 1.0,
        50.0, 10.0, 0.98, 0.01, 0.1,
        out, out.copy(), out.copy(), out.copy(), out.copy(), out.copy(),
    )

    hawkes_log_likelihood(
        t_dummy, s_dummy,
        0.1, 0.05, 0.1, 0.05,
        1.0, 1.0, 50.0, 10.0,
    )

    _branching_ratio_2x2_scalar(0.1, 0.05, 0.1, 0.05, 50.0)

    px_d = np.random.uniform(10, 11, 200).astype(np.float64)
    mid_d = np.full(200, 10.5, dtype=np.float64)
    ts_d = np.arange(200, dtype=np.int64)
    _lee_ready_signs(px_d, ts_d, mid_d, ts_d)
    _tick_test_signs(px_d)

    log.info("Numba warm-up complete.")


# ── Sanity checks ──────────────────────────────────────────────────────

def _check_sanity(result: dict) -> dict:
    """Add sanity flags to a calibration result."""
    if result.get("status") != "success":
        return result

    flags = []

    n_base = result.get("n_base", 0)
    if n_base > 5.0:
        flags.append(f"n_base={n_base:.2f} > 5.0")
        log.warning(f"SANITY: {flags[-1]} for {result['ticker']} {result['date']}")

    if result.get("alpha_at_upper_bound"):
        alpha_upper = 0.90 * BETA_FIXED
        flags.append(f"alpha at upper bound ({alpha_upper:.3f})")
        log.warning(f"SANITY: alpha saturated for {result['ticker']} {result['date']}")

    result["sanity_flags"] = flags
    result["sanity_ok"] = len(flags) == 0
    return result


def _log_progress(completed: int, total: int, start_time: float) -> None:
    elapsed = time.time() - start_time
    rate = completed / elapsed if elapsed > 0 else 0
    remaining = (total - completed) / rate if rate > 0 else float("inf")
    log.info(
        f"Progress: {completed}/{total} events "
        f"({100*completed/total:.1f}%) | "
        f"Rate: {rate:.2f} events/sec | "
        f"ETA: {remaining/60:.1f}min"
    )


# ── Write results atomically ───────────────────────────────────────────

def _write_json_atomic(data, output_path: Path) -> None:
    import os
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".tmp")
    with open(tmp_path, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(str(tmp_path), str(output_path))  # works on Windows unlike Path.rename
    log.info(f"Written: {output_path}")


# ── Main ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Phase A Iteration 7: K=1 Univariate Fixed-Beta Hawkes (Online Refitting)",
    )
    parser.add_argument(
        "--max-events", type=int, default=None,
        help="Limit to N training events for smoke testing (default: all)",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from latest checkpoint if available",
    )
    parser.add_argument(
        "--workers", type=int, default=10,
        help="Number of parallel workers (default: 10)",
    )
    parser.add_argument(
        "--rho", type=float, default=DEFAULT_RHO,
        help=f"Forgetting rate (default: {DEFAULT_RHO})",
    )
    parser.add_argument(
        "--refit-interval", type=int, default=DEFAULT_REFIT_INTERVAL,
        help=f"Refit every N trades (default: {DEFAULT_REFIT_INTERVAL})",
    )
    parser.add_argument(
        "--window-size", type=int, default=DEFAULT_WINDOW_SIZE,
        help=f"Max trades in MLE window (default: {DEFAULT_WINDOW_SIZE})",
    )
    parser.add_argument(
        "--cold-start", type=int, default=DEFAULT_COLD_START,
        help=f"Initial cold-start window size (default: {DEFAULT_COLD_START})",
    )
    parser.add_argument(
        "--skip-rho-sweep", action="store_true",
        help="Skip the rho sweep validation step",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    wall_start = time.time()
    log.info("=" * 60)
    log.info("Phase A -- Iteration 7: Univariate Fixed-Beta Online Refitting Calibration")
    log.info(f"K=1, beta_fixed={BETA_FIXED} (half-life={np.log(2)/BETA_FIXED:.2f}s), "
             f"rho={args.rho}, refit_interval={args.refit_interval}, "
             f"window={args.window_size}, cold_start={args.cold_start}")
    log.info("=" * 60)

    # ── Load splits and assert test-split safety ─────────────────────
    splits = _load_splits()
    train_events = splits["train"]
    val_events = splits["validation"]

    event_dates = [e["date"] for e in train_events + val_events]
    assert_test_split_not_touched(event_dates)

    if args.max_events is not None and args.max_events > 0:
        train_events = train_events[:args.max_events]
        val_events = val_events[:min(args.max_events // 3, len(val_events))]

    log.info(f"Train events: {len(train_events)}")
    log.info(f"Validation events: {len(val_events)}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Warmup ───────────────────────────────────────────────────────
    _warmup_numba()

    # ── Config backup ────────────────────────────────────────────────
    backup_config("hawkes_params.json", iteration=7)

    # ══════════════════════════════════════════════════════════════════
    # Step 1: Online calibration — cold start + constant refitting
    # ══════════════════════════════════════════════════════════════════
    log.info("=" * 60)
    log.info("Step 1: Online calibration (cold start + constant refitting)")
    log.info(f"  refit_interval={args.refit_interval}, "
             f"window={args.window_size}, cold_start={args.cold_start}")
    log.info("=" * 60)

    all_results = []
    start_idx = 0
    if args.resume:
        ckpt = load_latest_checkpoint()
        if ckpt is not None:
            start_idx, state = ckpt
            all_results = state.get("results", [])
            log.info(f"Resumed with {len(all_results)} completed results")

    remaining_events = train_events[start_idx:]
    if remaining_events:
        fit_args = [
            {
                "ticker": e["ticker"],
                "date": e["date"],
                "rho": args.rho,
                "beta_fixed": BETA_FIXED,
                "refit_interval": args.refit_interval,
                "window_size": args.window_size,
                "cold_start_size": args.cold_start,
            }
            for e in remaining_events
        ]

        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(_online_fit_worker, a): (start_idx + i, a)
                for i, a in enumerate(fit_args)
            }

            for future in as_completed(futures):
                idx, a = futures[future]
                try:
                    result = future.result()
                except Exception as e:
                    log.error(
                        f"Worker exception for {a['ticker']} {a['date']}: {e}",
                        exc_info=True,
                    )
                    result = {
                        "ticker": a["ticker"], "date": a["date"],
                        "status": "error", "error": str(e),
                    }

                result = _check_sanity(result)
                all_results.append(result)

                if result.get("status") == "success":
                    log.info(
                        f"Event {len(all_results)}/{len(train_events)} | "
                        f"{result['ticker']} {result['date']} | "
                        f"n_trades={result['n_trades']} | "
                        f"n_base={result['n_base']:.4f} | "
                        f"refits={result['n_refits']} | "
                        f"total={result['total_ms']:.0f}ms | "
                        f"refit_med={result['median_refit_ms']:.0f}ms | "
                        f"LL={result['log_likelihood']:.1f}"
                    )
                elif result.get("status") == "error":
                    log.error(
                        f"Event {len(all_results)}/{len(train_events)} | "
                        f"{result['ticker']} {result['date']} | "
                        f"ERROR: {result.get('error', 'unknown')}"
                    )

                if len(all_results) % CHECKPOINT_INTERVAL == 0:
                    save_checkpoint(len(all_results), {"results": all_results})
                    _log_progress(len(all_results), len(train_events), wall_start)

    successful = [r for r in all_results if r.get("status") == "success"]
    skipped = [r for r in all_results if r.get("status") == "skipped"]
    errors = [r for r in all_results if r.get("status") == "error"]
    log.info(
        f"Step 1 complete: {len(successful)} success, "
        f"{len(skipped)} skipped, {len(errors)} errors"
    )

    if not successful:
        log.error("No successful fits. Cannot proceed.")
        return

    # Strip snapshots for the main results file (save space)
    results_slim = []
    for r in all_results:
        r_copy = {k: v for k, v in r.items() if k != "param_snapshots"}
        results_slim.append(r_copy)
    _write_json_atomic(results_slim, RESULTS_DIR / "production_fit_results.json")

    # Save full results with snapshots separately (for convergence viz)
    snapshot_data = []
    for r in all_results:
        if r.get("status") == "success" and r.get("param_snapshots"):
            snapshot_data.append({
                "ticker": r["ticker"],
                "date": r["date"],
                "n_trades": r["n_trades"],
                "param_snapshots": r["param_snapshots"],
            })
    _write_json_atomic(snapshot_data, RESULTS_DIR / "param_snapshots.json")

    # ══════════════════════════════════════════════════════════════════
    # Step 2: Rho sweep
    # ══════════════════════════════════════════════════════════════════
    rho_results = {}
    if not args.skip_rho_sweep:
        log.info("=" * 60)
        log.info(f"Step 2: Rho sweep validation across {RHO_SWEEP_VALUES}")
        log.info("=" * 60)

        sweep_events = train_events[:min(50, len(train_events))]

        for rho_val in RHO_SWEEP_VALUES:
            log.info(f"--- rho={rho_val} ---")
            sweep_args = [
                {
                    "ticker": e["ticker"],
                    "date": e["date"],
                    "rho": rho_val,
                    "beta_fixed": BETA_FIXED,
                    "refit_interval": args.refit_interval,
                    "window_size": args.window_size,
                    "cold_start_size": args.cold_start,
                }
                for e in sweep_events
            ]

            rho_fits = []
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                futures = {
                    executor.submit(_online_fit_worker, a): a
                    for a in sweep_args
                }
                for future in as_completed(futures):
                    try:
                        result = future.result()
                        if result.get("status") == "success":
                            rho_fits.append(result)
                    except Exception:
                        pass

            if rho_fits:
                lls = [r["log_likelihood"] for r in rho_fits]
                nbases = [r["n_base"] for r in rho_fits]
                r_total_ms = [r["total_ms"] for r in rho_fits]
                rho_results[rho_val] = {
                    "n_fits": len(rho_fits),
                    "median_ll": float(np.median(lls)),
                    "mean_ll": float(np.mean(lls)),
                    "median_n_base": float(np.median(nbases)),
                    "beta_fixed": BETA_FIXED,
                    "median_total_ms": float(np.median(r_total_ms)),
                }
                log.info(
                    f"rho={rho_val}: {len(rho_fits)} fits, "
                    f"median LL={np.median(lls):.1f}, "
                    f"median n_base={np.median(nbases):.4f}, "
                    f"median time={np.median(r_total_ms):.0f}ms"
                )

        _write_json_atomic(rho_results, RESULTS_DIR / "rho_sweep.json")

    # ══════════════════════════════════════════════════════════════════
    # Step 3: Visual deliverables
    # ══════════════════════════════════════════════════════════════════
    log.info("=" * 60)
    log.info("Step 3: Visual deliverables")
    log.info("=" * 60)

    _plot_beta_distribution(all_results)
    _plot_convergence(all_results)
    _plot_example_traces(all_results)
    if rho_results:
        _plot_rho_validation(rho_results)

    # ══════════════════════════════════════════════════════════════════
    # Step 4: Aggregate and write final config
    # ══════════════════════════════════════════════════════════════════
    log.info("=" * 60)
    log.info("Step 4: Aggregate and write final config")
    log.info("=" * 60)

    n_bases = [r["n_base"] for r in successful]
    mu_buys = [r["final_params"]["mu_buy"] for r in successful]
    mu_sells = [r["final_params"]["mu_sell"] for r in successful]
    alpha_bs = [r["final_params"]["alpha_buy_self"] for r in successful]
    alpha_ss = [r["final_params"]["alpha_sell_self"] for r in successful]
    total_times = [r["total_ms"] for r in successful]
    refit_times_med = [r["median_refit_ms"] for r in successful]

    stats = {
        "n_events_total": len(train_events),
        "n_success": len(successful),
        "n_skipped": len(skipped),
        "n_errors": len(errors),
        "architecture": {
            "refit_interval": args.refit_interval,
            "window_size": args.window_size,
            "cold_start_size": args.cold_start,
            "beta_fixed": BETA_FIXED,
            "beta_half_life_sec": float(np.log(2) / BETA_FIXED),
        },
        "n_base": {
            "median": float(np.median(n_bases)),
            "mean": float(np.mean(n_bases)),
            "std": float(np.std(n_bases)),
            "min": float(np.min(n_bases)),
            "max": float(np.max(n_bases)),
            "frac_lt_1": float(np.mean(np.array(n_bases) < 1.0)),
            "frac_1_to_2": float(np.mean((np.array(n_bases) >= 1.0) & (np.array(n_bases) < 2.0))),
            "frac_ge_2": float(np.mean(np.array(n_bases) >= 2.0)),
        },
        "alpha_saturation": {
            "count": sum(1 for r in successful if r.get("alpha_at_upper_bound")),
            "rate": float(np.mean([r.get("alpha_at_upper_bound", False) for r in successful])),
            "alpha_upper_bound": float(0.90 * BETA_FIXED),
        },
        "mu": {
            "median_buy": float(np.median(mu_buys)),
            "median_sell": float(np.median(mu_sells)),
        },
        "timing": {
            "median_total_ms": float(np.median(total_times)),
            "p95_total_ms": float(np.percentile(total_times, 95)),
            "max_total_ms": float(np.max(total_times)),
            "median_refit_ms": float(np.median(refit_times_med)),
            "median_n_refits": float(np.median([r["n_refits"] for r in successful])),
        },
        "sanity": {
            "frac_ok": float(np.mean([r.get("sanity_ok", False) for r in successful])),
            "n_flagged": sum(1 for r in successful if not r.get("sanity_ok", True)),
        },
    }

    log.info(f"n_base: median={stats['n_base']['median']:.4f}, "
             f"mean={stats['n_base']['mean']:.4f}, "
             f"<1: {stats['n_base']['frac_lt_1']:.1%}, "
             f"1-2: {stats['n_base']['frac_1_to_2']:.1%}, "
             f">=2: {stats['n_base']['frac_ge_2']:.1%}")
    log.info(f"beta_fixed={BETA_FIXED} (half-life={np.log(2)/BETA_FIXED:.2f}s)")
    log.info(f"alpha saturation: {stats['alpha_saturation']['rate']:.1%} "
             f"(upper bound={0.90*BETA_FIXED:.3f})")
    log.info(f"timing: median_total={stats['timing']['median_total_ms']:.0f}ms, "
             f"median_refit={stats['timing']['median_refit_ms']:.0f}ms, "
             f"median_n_refits={stats['timing']['median_n_refits']:.0f}")

    _write_json_atomic(stats, RESULTS_DIR / "aggregate_stats.json")

    # Final config: median params (beta is fixed, not median of fits)
    final_config = {
        "K": 1,
        "model": "univariate",
        "beta": BETA_FIXED,
        "beta_is_fitted": False,
        "beta_fixed": BETA_FIXED,
        "mu_buy": float(np.median(mu_buys)),
        "mu_sell": float(np.median(mu_sells)),
        "alpha_buy_self": float(np.median(alpha_bs)),
        "alpha_sell_self": float(np.median(alpha_ss)),
        "rho": args.rho,
        "refit_interval_events": args.refit_interval,
        "window_size": args.window_size,
        "cold_start_size": args.cold_start,
        "n_training_events": len(successful),
        "median_n_base": float(np.median(n_bases)),
        "phase": "A",
        "iteration": 7,
    }

    config_path = CONFIG_DIR / "hawkes_params.json"
    _write_json_atomic(final_config, config_path)

    # ── Phase summary ────────────────────────────────────────────────
    elapsed = time.perf_counter() - t_start
    summary = {
        "phase": "A",
        "iteration": 7,
        "architecture": f"K=1, univariate, fixed beta={BETA_FIXED}, constant online refitting",
        "rho": args.rho,
        "refit_interval": args.refit_interval,
        "window_size": args.window_size,
        "cold_start_size": args.cold_start,
        "n_training_events": len(train_events),
        "n_success": len(successful),
        "n_skipped": len(skipped),
        "n_errors": len(errors),
        "aggregate_stats": stats,
        "rho_sweep": rho_results if rho_results else "skipped",
        "final_config_path": str(config_path),
        "elapsed_sec": round(elapsed, 1),
        "visual_deliverables": [
            "results/phase_a/n_base_distribution.png",
            "results/phase_a/convergence.png",
            "results/phase_a/hawkes_traces.png",
            "results/phase_a/rho_validation.png",
        ],
    }

    _write_json_atomic(summary, RESULTS_DIR / "phase_a_summary.json")

    cleanup_checkpoints()

    log.info("=" * 60)
    log.info(f"Phase A Iteration 7 complete in {elapsed:.1f}s")
    log.info(f"Successful fits: {len(successful)}/{len(train_events)}")
    log.info(f"Median n_base: {stats['n_base']['median']:.4f}")
    log.info(f"Beta fixed: {BETA_FIXED} (half-life={np.log(2)/BETA_FIXED:.2f}s)")
    log.info(f"Median total time: {stats['timing']['median_total_ms']:.0f}ms")
    log.info(f"Median refit time: {stats['timing']['median_refit_ms']:.0f}ms")
    log.info(f"Config written: {config_path}")
    log.info(f"Summary: {RESULTS_DIR / 'phase_a_summary.json'}")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
