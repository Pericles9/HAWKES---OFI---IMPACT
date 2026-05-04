"""
Phase A — Beta/Decay Diagnostic: Three-Patch Comparison

Investigates the beta=1352 / 0.5ms half-life issue by comparing three
approaches to get E(t) to show meaningful burst-level buildup:
  Patch 1: Dynamic beta bounds derived from per-event burst duration
  Patch 2: Custom loss function that penalizes low E(t) variance in bursts
  Patch 3: Two-stage — empirical beta from burst analysis, MLE for alpha/mu only

Runs on ~20 representative training events. Generates comparison charts
and summary stats across all patches.

Usage:
    cd d:\\Trading Research\\hawkes-ofi-impact
    python -m calibration.phase_a_beta_diagnostic [--max-events 20] [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import logging
import math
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
from data.loaders.trades import load_trades, list_events
from data.loaders.quotes import load_quotes
from core.hawkes.engine import (
    hawkes_replay_fixed_beta, hawkes_log_likelihood,
    _branching_ratio_2x2_scalar,
)
from core.hawkes.forgetting import fit_hawkes_forgetting, HawkesParams

# ── Constants ───────────────────────────────────────────────────────────

PHASE_NAME = "phase_a_beta_diagnostic"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "phase_a" / "beta_diagnostic"
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LN2 = math.log(2)

# Patch 1 multipliers
K_MULTIPLIERS = [1, 2, 5]

# Patch 2 lambda_reg sweep
LAMBDA_REG_VALUES = [0.01, 0.1, 1.0, 10.0]

# Baseline config for comparison
BASELINE_BETA_BOUNDS = (1.0, 10000.0)

DEFAULT_RHO = 0.9999
DEFAULT_N_RESTARTS = 5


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


# ── Test-split assertion ────────────────────────────────────────────────

def assert_test_split_not_touched(event_dates: list[str]) -> None:
    holdout_path = CONFIG_DIR / "holdout_boundary.json"
    if not holdout_path.exists():
        raise FileNotFoundError("config/holdout_boundary.json not found.")
    with open(holdout_path) as f:
        boundary = json.load(f)
    boundary_date = boundary["test_split_start_date"]
    violations = [d for d in event_dates if d >= boundary_date]
    if violations:
        raise ValueError(
            f"TEST SPLIT VIOLATION: {len(violations)} events at or after "
            f"{boundary_date}. First: {violations[0]}"
        )


# ── Lee-Ready sign classification (from phase_a_hawkes) ────────────────

from numba import njit


@njit(cache=True)
def _lee_ready_signs(trade_px, trade_ts, quote_mid, quote_ts):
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
    if quotes is not None and quotes.n_quotes > 0:
        mid = (quotes.bid_prices + quotes.ask_prices) / 2.0
        return _lee_ready_signs(
            trades.prices, trades.timestamps, mid, quotes.timestamps,
        )
    else:
        return _tick_test_signs(trades.prices)


# ── Data loading ────────────────────────────────────────────────────────

def _load_event_data(ticker: str, date: str):
    """Load trades and sides for a single event.
    Returns (t_sec, sides, lambda_ref, T, n_trades) or None.
    """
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

    # Cap at 50K trades for diagnostic speed — sufficient to characterize bursts
    MAX_DIAG_TRADES = 50000
    if trades.n_trades > MAX_DIAG_TRADES:
        t_sec_capped = trades.t_sec[:MAX_DIAG_TRADES]
        sides = sides[:MAX_DIAG_TRADES]
        T = float(t_sec_capped[-1])
        return t_sec_capped, sides, lambda_ref, T, MAX_DIAG_TRADES
    else:
        T = float(trades.t_sec[-1])
        return trades.t_sec, sides, lambda_ref, T, trades.n_trades


# ══════════════════════════════════════════════════════════════════════════
# Shared: compute_burst_beta (used by Patch 1 and Patch 3)
# ══════════════════════════════════════════════════════════════════════════

def compute_burst_beta(t_sec: np.ndarray) -> tuple[float, str]:
    """Compute empirical beta from burst duration analysis.

    Returns (burst_beta, detection_status) where detection_status is
    'ok' or 'fallback'.
    """
    if len(t_sec) < 10:
        return 100.0, "fallback"

    # Step 1: inter-arrival times
    dt = np.diff(t_sec)
    dt = dt[dt > 0]  # remove zero dt
    if len(dt) < 10:
        return 100.0, "fallback"

    # Step 2: burst threshold = P75 of inter-arrival times
    burst_threshold = np.percentile(dt, 75)

    # Step 3: identify burst clusters (consecutive dt < threshold)
    in_burst = dt < burst_threshold
    clusters = []
    i = 0
    while i < len(in_burst):
        if in_burst[i]:
            start = i
            while i < len(in_burst) and in_burst[i]:
                i += 1
            # Cluster duration: sum of dt values in this cluster
            cluster_duration = np.sum(dt[start:i])
            if cluster_duration > 0:
                clusters.append(cluster_duration)
        else:
            i += 1

    # Step 4: check minimum cluster count
    if len(clusters) < 3:
        return 100.0, "fallback"

    # Step 5: compute burst_beta from median burst duration
    median_burst_duration = float(np.median(clusters))
    if median_burst_duration <= 0:
        return 100.0, "fallback"

    # half-life = half the median burst duration
    burst_beta = LN2 / (median_burst_duration * 0.5)

    # Clamp to reasonable range
    burst_beta = max(1.0, min(burst_beta, 10000.0))

    return burst_beta, "ok"


# ══════════════════════════════════════════════════════════════════════════
# E(t) metrics computation
# ══════════════════════════════════════════════════════════════════════════

def _compute_e_metrics(E_out: np.ndarray) -> dict:
    """Compute E(t) diagnostic metrics from a replay."""
    N = len(E_out)
    if N == 0:
        return {"max_E": 0, "mean_E": 0, "frac_above_1_5": 0,
                "frac_above_2_0": 0, "max_sustained_E": 0}

    max_E = float(np.max(E_out))
    mean_E = float(np.mean(E_out))
    frac_above_1_5 = float(np.mean(E_out > 1.5))
    frac_above_2_0 = float(np.mean(E_out > 2.0))

    # Rolling 50-trade mean for sustained buildup detection
    if N >= 50:
        kernel = np.ones(50) / 50.0
        rolling = np.convolve(E_out, kernel, mode="valid")
        max_sustained_E = float(np.max(rolling))
    else:
        max_sustained_E = mean_E

    return {
        "max_E": max_E,
        "mean_E": mean_E,
        "frac_above_1_5": frac_above_1_5,
        "frac_above_2_0": frac_above_2_0,
        "max_sustained_E": max_sustained_E,
    }


def _fit_and_replay(t_sec, sides, lambda_ref, T, beta_bounds, rho_E=0.98):
    """Fit Hawkes with given beta_bounds, replay, return params + E(t) metrics."""
    params = fit_hawkes_forgetting(
        t_sec=t_sec,
        sides=sides,
        rho=DEFAULT_RHO,
        lambda_ref=lambda_ref,
        T=T,
        n_restarts=DEFAULT_N_RESTARTS,
        beta_bounds=beta_bounds,
    )

    N = len(t_sec)
    lam_buy_out = np.empty(N, dtype=np.float64)
    lam_sell_out = np.empty(N, dtype=np.float64)
    E_out = np.empty(N, dtype=np.float64)
    Edot_out = np.empty(N, dtype=np.float64)

    hawkes_replay_fixed_beta(
        t_sec, sides.astype(np.int8),
        params.alpha_buy_self, params.alpha_buy_cross,
        params.alpha_sell_self, params.alpha_sell_cross,
        params.mu_buy, params.mu_sell,
        params.beta,
        rho_E,
        lam_buy_out, lam_sell_out, E_out, Edot_out,
    )

    n_base = float(_branching_ratio_2x2_scalar(
        params.alpha_buy_self, params.alpha_buy_cross,
        params.alpha_sell_self, params.alpha_sell_cross,
        params.beta,
    ))

    # Compute raw LL (unweighted)
    raw_ll = float(hawkes_log_likelihood(
        t_sec, sides.astype(np.int8),
        params.alpha_buy_self, params.alpha_buy_cross,
        params.alpha_sell_self, params.alpha_sell_cross,
        params.mu_buy, params.mu_sell,
        params.beta, T,
    ))

    metrics = _compute_e_metrics(E_out)

    return {
        "alpha_buy_self": params.alpha_buy_self,
        "alpha_buy_cross": params.alpha_buy_cross,
        "alpha_sell_self": params.alpha_sell_self,
        "alpha_sell_cross": params.alpha_sell_cross,
        "mu_buy": params.mu_buy,
        "mu_sell": params.mu_sell,
        "beta": params.beta,
        "n_base": n_base,
        "log_likelihood": params.log_likelihood,
        "raw_ll": raw_ll,
        **metrics,
    }, E_out


# ══════════════════════════════════════════════════════════════════════════
# Patch 2: Custom loss with burst penalty
# ══════════════════════════════════════════════════════════════════════════

def _identify_burst_windows(t_sec: np.ndarray, mu_total: float) -> list[tuple[int, int]]:
    """Identify burst windows: rolling 50-trade arrival rate > 2 * mu.

    Returns list of (start_idx, end_idx) pairs.
    Pre-computed from inter-arrival times — no Hawkes params needed.
    """
    N = len(t_sec)
    if N < 50:
        return []

    windows = []
    in_burst = False
    burst_start = 0

    for i in range(49, N):
        # Rolling 50-trade window: rate = 50 / (t[i] - t[i-49])
        dt_window = t_sec[i] - t_sec[i - 49]
        if dt_window <= 0:
            rate = 1e6
        else:
            rate = 50.0 / dt_window

        if rate > 2.0 * mu_total:
            if not in_burst:
                burst_start = i - 49
                in_burst = True
        else:
            if in_burst:
                windows.append((burst_start, i))
                in_burst = False

    if in_burst:
        windows.append((burst_start, N))

    return windows


def _burst_penalty(E_out: np.ndarray, burst_windows: list[tuple[int, int]]) -> float:
    """Penalize low E(t) variance during burst windows.

    Returns a penalty that is LOWER (more negative) when E(t) shows
    more variance/buildup in burst windows. We negate this so subtracting
    it from the objective encourages higher E(t) variance.
    """
    if not burst_windows:
        return 0.0

    total_var = 0.0
    n_points = 0

    for start, end in burst_windows:
        if end - start < 5:
            continue
        segment = E_out[start:end]
        # Use variance of E(t) in this window
        total_var += np.var(segment) * len(segment)
        n_points += len(segment)

    if n_points == 0:
        return 0.0

    mean_var = total_var / n_points

    # Penalty: negative of variance (so subtracting encourages high variance)
    # Normalized to be on similar scale to LL
    return -mean_var


def _fit_with_burst_penalty(t_sec, sides, lambda_ref, T, lambda_reg,
                            burst_windows, rho_E=0.98):
    """Fit Hawkes with modified loss: L_MLE - lambda_reg * burst_penalty."""
    from scipy.optimize import minimize
    from core.hawkes.forgetting import _weighted_ll_and_grad, _branching_penalty_and_grad

    sides_f = sides.astype(np.int8)
    # Limit replay to first 2000 trades for burst penalty eval (speed)
    replay_limit = min(len(t_sec), 2000)

    # Adjusted burst windows for replay limit
    adj_windows = [(max(s, 0), min(e, replay_limit))
                   for s, e in burst_windows if s < replay_limit]

    alpha_max = max(BASELINE_BETA_BOUNDS[1], 500.0)
    mu_lower = max(lambda_ref * 0.05, 0.1)
    bounds = (
        [(1e-8, alpha_max)] * 4 +   # 4 alpha
        [(mu_lower, 1000.0)] * 2 +   # mu_buy, mu_sell
        [BASELINE_BETA_BOUNDS]        # beta — full range, penalty guides it
    )

    best_ll = -np.inf
    best_x = None

    for restart in range(DEFAULT_N_RESTARTS):
        rng = np.random.RandomState(42 + restart)
        x0 = np.concatenate([
            rng.uniform(0.01, 1.0, 4),
            rng.uniform(1.0, max(lambda_ref * 0.5, 2.0), 2),
            [rng.uniform(1.0, 100.0)],  # start beta low to explore
        ])

        def objective(x7):
            # MLE part (with gradient)
            ll, g_ll = _weighted_ll_and_grad(
                t_sec, sides_f,
                x7[0], x7[1], x7[2], x7[3],
                x7[4], x7[5], x7[6],
                T, DEFAULT_RHO,
            )
            penalty, g_pen = _branching_penalty_and_grad(x7)

            # Burst penalty part (no gradient — numerical only)
            # Quick replay to get E(t)
            N_rep = replay_limit
            lb = np.empty(N_rep, dtype=np.float64)
            ls = np.empty(N_rep, dtype=np.float64)
            E = np.empty(N_rep, dtype=np.float64)
            Ed = np.empty(N_rep, dtype=np.float64)

            hawkes_replay_fixed_beta(
                t_sec[:N_rep], sides_f[:N_rep],
                x7[0], x7[1], x7[2], x7[3],
                x7[4], x7[5], x7[6],
                rho_E,
                lb, ls, E, Ed,
            )

            bp = _burst_penalty(E, adj_windows)
            burst_cost = lambda_reg * bp  # bp is negative when good

            # Return negative LL + penalties (minimize)
            # burst_cost is negative when E(t) has high variance (good),
            # so subtracting it increases the objective (bad for minimizer),
            # meaning we need to ADD it to reward high variance
            val = -ll + penalty + burst_cost
            grad = -g_ll + g_pen  # no gradient for burst penalty

            return val, grad

        try:
            result = minimize(
                objective, x0,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": 500, "ftol": 1e-8},
            )
            # Recover raw LL
            from core.hawkes.forgetting import _weighted_log_likelihood
            raw_ll = _weighted_log_likelihood(
                t_sec, sides_f,
                result.x[0], result.x[1], result.x[2], result.x[3],
                result.x[4], result.x[5], result.x[6],
                T, DEFAULT_RHO,
            )
            if raw_ll > best_ll:
                best_ll = raw_ll
                best_x = result.x.copy()
        except Exception:
            continue

    if best_x is None:
        best_x = np.array([0.1, 0.1, 0.1, 0.1,
                           max(lambda_ref * 0.3, 1.0),
                           max(lambda_ref * 0.3, 1.0), 50.0])
        best_ll = -np.inf

    return HawkesParams(
        alpha_buy_self=best_x[0],
        alpha_buy_cross=best_x[1],
        alpha_sell_self=best_x[2],
        alpha_sell_cross=best_x[3],
        mu_buy=best_x[4],
        mu_sell=best_x[5],
        beta=best_x[6],
        log_likelihood=best_ll,
        n_events_used=len(t_sec),
    )


# ══════════════════════════════════════════════════════════════════════════
# Per-event worker
# ══════════════════════════════════════════════════════════════════════════

def _process_event(args: dict) -> dict:
    """Process a single event across all patches."""
    ticker = args["ticker"]
    date = args["date"]
    event_idx = args["event_idx"]

    try:
        data = _load_event_data(ticker, date)
        if data is None:
            return {
                "ticker": ticker, "date": date, "event_idx": event_idx,
                "status": "skipped", "reason": "load failed or too few trades",
            }

        t_sec, sides, lambda_ref, T, n_trades = data
        mu_total_est = lambda_ref  # rough estimate for burst window detection

        result = {
            "ticker": ticker, "date": date, "event_idx": event_idx,
            "status": "success", "n_trades": n_trades, "lambda_ref": lambda_ref,
        }

        # ── Baseline: current config (1, 10000) ──
        t0 = time.perf_counter()
        baseline_res, baseline_E = _fit_and_replay(
            t_sec, sides, lambda_ref, T, BASELINE_BETA_BOUNDS,
        )
        result["baseline"] = baseline_res
        result["baseline"]["fit_ms"] = (time.perf_counter() - t0) * 1000

        # ── Shared: compute burst_beta ──
        burst_beta, burst_status = compute_burst_beta(t_sec)
        result["burst_beta"] = burst_beta
        result["burst_detection"] = burst_status

        # ── Patch 1: Dynamic beta bounds (k1, k2, k5) ──
        result["patch1"] = {}
        for k in K_MULTIPLIERS:
            config_name = f"k{k}"
            upper_bound = max(burst_beta * k, 1.1)  # ensure > lower bound
            bounds = (1.0, upper_bound)
            t0 = time.perf_counter()
            p1_res, _ = _fit_and_replay(t_sec, sides, lambda_ref, T, bounds)
            p1_res["fit_ms"] = (time.perf_counter() - t0) * 1000
            p1_res["beta_bounds"] = list(bounds)
            p1_res["ll_delta"] = p1_res["raw_ll"] - baseline_res["raw_ll"]
            result["patch1"][config_name] = p1_res

        # ── Patch 2: Custom loss function (lambda_reg sweep) ──
        burst_windows = _identify_burst_windows(t_sec, mu_total_est)
        result["patch2"] = {}
        result["n_burst_windows"] = len(burst_windows)

        for lr in LAMBDA_REG_VALUES:
            config_name = f"lr_{lr}"
            t0 = time.perf_counter()
            p2_params = _fit_with_burst_penalty(
                t_sec, sides, lambda_ref, T, lr, burst_windows,
            )

            # Replay with fitted params
            N = len(t_sec)
            lb = np.empty(N, dtype=np.float64)
            ls = np.empty(N, dtype=np.float64)
            E_out = np.empty(N, dtype=np.float64)
            Ed = np.empty(N, dtype=np.float64)

            hawkes_replay_fixed_beta(
                t_sec, sides.astype(np.int8),
                p2_params.alpha_buy_self, p2_params.alpha_buy_cross,
                p2_params.alpha_sell_self, p2_params.alpha_sell_cross,
                p2_params.mu_buy, p2_params.mu_sell,
                p2_params.beta, 0.98,
                lb, ls, E_out, Ed,
            )

            n_base = float(_branching_ratio_2x2_scalar(
                p2_params.alpha_buy_self, p2_params.alpha_buy_cross,
                p2_params.alpha_sell_self, p2_params.alpha_sell_cross,
                p2_params.beta,
            ))

            raw_ll = float(hawkes_log_likelihood(
                t_sec, sides.astype(np.int8),
                p2_params.alpha_buy_self, p2_params.alpha_buy_cross,
                p2_params.alpha_sell_self, p2_params.alpha_sell_cross,
                p2_params.mu_buy, p2_params.mu_sell,
                p2_params.beta, T,
            ))

            e_metrics = _compute_e_metrics(E_out)
            p2_res = {
                "alpha_buy_self": p2_params.alpha_buy_self,
                "alpha_buy_cross": p2_params.alpha_buy_cross,
                "alpha_sell_self": p2_params.alpha_sell_self,
                "alpha_sell_cross": p2_params.alpha_sell_cross,
                "mu_buy": p2_params.mu_buy,
                "mu_sell": p2_params.mu_sell,
                "beta": p2_params.beta,
                "n_base": n_base,
                "log_likelihood": p2_params.log_likelihood,
                "raw_ll": raw_ll,
                "fit_ms": (time.perf_counter() - t0) * 1000,
                "ll_delta": raw_ll - baseline_res["raw_ll"],
                **e_metrics,
            }
            result["patch2"][config_name] = p2_res

        # ── Patch 3: Two-stage — empirical beta, MLE for alpha/mu ──
        t0 = time.perf_counter()
        fixed_bounds = (burst_beta, burst_beta + 0.001)  # fix beta
        p3_res, _ = _fit_and_replay(t_sec, sides, lambda_ref, T, fixed_bounds)
        p3_res["fit_ms"] = (time.perf_counter() - t0) * 1000
        p3_res["empirical_beta"] = burst_beta
        p3_res["ll_delta"] = p3_res["raw_ll"] - baseline_res["raw_ll"]
        result["patch3"] = p3_res

        log.info(
            f"Event {event_idx}: {ticker} {date} | n_trades={n_trades} | "
            f"burst_beta={burst_beta:.1f} ({burst_status}) | "
            f"baseline max_E={baseline_res['max_E']:.2f} | "
            f"P1-k1 max_E={result['patch1']['k1']['max_E']:.2f} | "
            f"P3 max_E={p3_res['max_E']:.2f}"
        )

        return result

    except Exception as e:
        log.error(f"Event {event_idx}: {ticker} {date} FAILED: {e}", exc_info=True)
        return {
            "ticker": ticker, "date": date, "event_idx": event_idx,
            "status": "error", "error": str(e), "traceback": traceback.format_exc(),
        }


# ══════════════════════════════════════════════════════════════════════════
# Event selection
# ══════════════════════════════════════════════════════════════════════════

def select_diagnostic_events(max_events: int) -> list[dict]:
    """Select representative training events for diagnostic."""
    # Load holdout boundary to get training cutoff
    holdout_path = CONFIG_DIR / "holdout_boundary.json"
    with open(holdout_path) as f:
        boundary = json.load(f)
    val_start = boundary["val_split_start_date"]

    # All training events
    all_events = list_events(min_mom=50.0)
    train_events = [e for e in all_events if e["date"] < val_start]
    train_events.sort(key=lambda e: (e["date"], e["ticker"]))

    log.info(f"Total training events: {len(train_events)}")

    # Try to include highest-n_trades events from Phase A results
    top_n_trades_events = []
    phase_a_results_path = Path(__file__).resolve().parent.parent / "results" / "phase_a" / "production_fit_results.json"
    if phase_a_results_path.exists():
        with open(phase_a_results_path) as f:
            pa_results = json.load(f)
        # Filter to successful training events
        pa_success = [r for r in pa_results if r.get("status") == "success"]
        pa_success.sort(key=lambda r: r.get("n_trades", 0), reverse=True)
        top_n_trades_events = pa_success[:3]
        log.info(
            f"Top 3 by n_trades: "
            + ", ".join(f"{r['ticker']} {r['date']} ({r['n_trades']})" for r in top_n_trades_events)
        )

    # Evenly spaced selection
    n_even = max(max_events - len(top_n_trades_events), 0)
    if n_even > 0 and len(train_events) > 0:
        indices = np.linspace(0, len(train_events) - 1, n_even, dtype=int)
        evenly_spaced = [train_events[i] for i in indices]
    else:
        evenly_spaced = []

    # Combine, dedup by (ticker, date)
    seen = set()
    selected = []

    for r in top_n_trades_events:
        key = (r["ticker"], r["date"])
        if key not in seen:
            seen.add(key)
            selected.append({"ticker": r["ticker"], "date": r["date"]})

    for e in evenly_spaced:
        key = (e["ticker"], e["date"])
        if key not in seen:
            seen.add(key)
            selected.append({"ticker": e["ticker"], "date": e["date"]})

    selected = selected[:max_events]
    log.info(f"Selected {len(selected)} events for diagnostic")
    return selected


# ══════════════════════════════════════════════════════════════════════════
# Aggregation
# ══════════════════════════════════════════════════════════════════════════

def _aggregate(results: list[dict]) -> dict:
    """Aggregate metrics across all events for each patch config."""
    success = [r for r in results if r.get("status") == "success"]
    n_success = len(success)
    if n_success == 0:
        return {"error": "no successful events"}

    # Count fallbacks
    n_fallback = sum(1 for r in success if r.get("burst_detection") == "fallback")

    agg = {
        "n_events": n_success,
        "n_fallback": n_fallback,
        "fallback_escalation": n_fallback > 3,
    }

    # Baseline
    bl_vals = {k: [] for k in ["max_E", "mean_E", "max_sustained_E", "n_base", "beta", "raw_ll"]}
    for r in success:
        bl = r["baseline"]
        for k in bl_vals:
            bl_vals[k].append(bl[k])
    agg["baseline"] = {
        k: {"median": float(np.median(v)), "mean": float(np.mean(v)),
            "p25": float(np.percentile(v, 25)), "p75": float(np.percentile(v, 75))}
        for k, v in bl_vals.items()
    }

    # Patch 1
    agg["patch1"] = {}
    for kname in [f"k{k}" for k in K_MULTIPLIERS]:
        vals = {k: [] for k in ["max_E", "mean_E", "max_sustained_E", "n_base", "beta", "raw_ll", "ll_delta"]}
        for r in success:
            p1 = r["patch1"][kname]
            for k in vals:
                vals[k].append(p1[k])
        n_above_90 = sum(1 for v in vals["n_base"] if v > 0.90)
        agg["patch1"][kname] = {
            k: {"median": float(np.median(v)), "mean": float(np.mean(v))}
            for k, v in vals.items()
        }
        agg["patch1"][kname]["n_base_above_0_90"] = n_above_90
        agg["patch1"][kname]["disqualified"] = n_above_90 > int(0.05 * n_success)

    # Patch 2
    agg["patch2"] = {}
    for lr in LAMBDA_REG_VALUES:
        lrname = f"lr_{lr}"
        vals = {k: [] for k in ["max_E", "mean_E", "max_sustained_E", "n_base", "beta", "raw_ll", "ll_delta"]}
        for r in success:
            p2 = r["patch2"][lrname]
            for k in vals:
                vals[k].append(p2[k])
        n_above_90 = sum(1 for v in vals["n_base"] if v > 0.90)
        agg["patch2"][lrname] = {
            k: {"median": float(np.median(v)), "mean": float(np.mean(v))}
            for k, v in vals.items()
        }
        agg["patch2"][lrname]["n_base_above_0_90"] = n_above_90
        agg["patch2"][lrname]["disqualified"] = n_above_90 > int(0.05 * n_success)

    # Patch 3
    vals = {k: [] for k in ["max_E", "mean_E", "max_sustained_E", "n_base", "beta", "raw_ll", "ll_delta"]}
    for r in success:
        p3 = r["patch3"]
        for k in vals:
            vals[k].append(p3[k])
    n_above_90 = sum(1 for v in vals["n_base"] if v > 0.90)
    agg["patch3"] = {
        k: {"median": float(np.median(v)), "mean": float(np.mean(v))}
        for k, v in vals.items()
    }
    agg["patch3"]["n_base_above_0_90"] = n_above_90
    agg["patch3"]["disqualified"] = n_above_90 > int(0.05 * n_success)

    return agg


# ══════════════════════════════════════════════════════════════════════════
# Plotting
# ══════════════════════════════════════════════════════════════════════════

def _plot_e_traces(results: list[dict]) -> None:
    """Plot E(t) overlay per event (baseline + best from each patch)."""
    success = [r for r in results if r.get("status") == "success"]

    for r in success:
        ticker, date = r["ticker"], r["date"]

        # Reload data and replay each config for E(t) arrays
        data = _load_event_data(ticker, date)
        if data is None:
            continue
        t_sec, sides, lambda_ref, T, n_trades = data

        configs = {}

        # Baseline
        bl = r["baseline"]
        _, E_bl = _replay_for_plot(t_sec, sides, bl)
        configs["baseline (β={:.0f})".format(bl["beta"])] = (t_sec, E_bl, "gray")

        # Patch 1 — k1 (tightest)
        p1_k1 = r["patch1"]["k1"]
        _, E_p1 = _replay_for_plot(t_sec, sides, p1_k1)
        configs["P1-k1 (β={:.1f})".format(p1_k1["beta"])] = (t_sec, E_p1, "blue")

        # Patch 1 — k2
        p1_k2 = r["patch1"]["k2"]
        _, E_p1k2 = _replay_for_plot(t_sec, sides, p1_k2)
        configs["P1-k2 (β={:.1f})".format(p1_k2["beta"])] = (t_sec, E_p1k2, "cyan")

        # Patch 2 — best lambda_reg (highest max_sustained_E)
        best_p2_name = max(r["patch2"].keys(),
                           key=lambda k: r["patch2"][k]["max_sustained_E"])
        p2_best = r["patch2"][best_p2_name]
        _, E_p2 = _replay_for_plot(t_sec, sides, p2_best)
        configs[f"P2-{best_p2_name} (β={p2_best['beta']:.1f})"] = (t_sec, E_p2, "orange")

        # Patch 3
        p3 = r["patch3"]
        _, E_p3 = _replay_for_plot(t_sec, sides, p3)
        configs["P3 (β={:.1f})".format(p3["beta"])] = (t_sec, E_p3, "red")

        # Plot
        fig, ax = plt.subplots(figsize=(14, 6))
        for label, (ts, E, color) in configs.items():
            # Subsample for readability if many trades
            step = max(1, len(ts) // 5000)
            ax.plot(ts[::step], E[::step], color=color, alpha=0.7, linewidth=0.8, label=label)

        ax.axhline(1.0, color="black", ls=":", alpha=0.3, label="E=1 (baseline)")
        ax.axhline(1.5, color="green", ls="--", alpha=0.3, label="E=1.5")
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("E(t)")
        ax.set_title(f"{ticker} {date} | n={n_trades} | burst_β={r['burst_beta']:.1f} ({r['burst_detection']})")
        ax.legend(fontsize=7, loc="upper right")
        ax.set_ylim(0, max(5, ax.get_ylim()[1]))

        out = RESULTS_DIR / f"E_trace_{ticker}_{date}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        log.info(f"Saved {out}")


def _replay_for_plot(t_sec, sides, params_dict):
    """Quick replay to get E(t) from a params dict."""
    N = len(t_sec)
    lb = np.empty(N, dtype=np.float64)
    ls = np.empty(N, dtype=np.float64)
    E = np.empty(N, dtype=np.float64)
    Ed = np.empty(N, dtype=np.float64)

    hawkes_replay_fixed_beta(
        t_sec, sides.astype(np.int8),
        params_dict["alpha_buy_self"], params_dict["alpha_buy_cross"],
        params_dict["alpha_sell_self"], params_dict["alpha_sell_cross"],
        params_dict["mu_buy"], params_dict["mu_sell"],
        params_dict["beta"], 0.98,
        lb, ls, E, Ed,
    )
    return t_sec, E


def _plot_ll_tradeoff(agg: dict) -> None:
    """Scatter: median LL vs median max_sustained_E per config."""
    fig, ax = plt.subplots(figsize=(10, 7))

    # Baseline
    bl = agg["baseline"]
    ax.scatter(bl["raw_ll"]["median"], bl["max_sustained_E"]["median"],
               s=120, c="gray", marker="s", zorder=5, label="Baseline")

    # Patch 1
    colors_p1 = {"k1": "blue", "k2": "cyan", "k5": "purple"}
    for kname in [f"k{k}" for k in K_MULTIPLIERS]:
        p1 = agg["patch1"][kname]
        marker = "x" if p1.get("disqualified") else "o"
        ax.scatter(p1["raw_ll"]["median"], p1["max_sustained_E"]["median"],
                   s=100, c=colors_p1[kname], marker=marker, zorder=5,
                   label=f"P1-{kname}" + (" (DQ)" if p1.get("disqualified") else ""))

    # Patch 2 — best
    best_p2 = max(agg["patch2"].items(),
                  key=lambda kv: kv[1]["max_sustained_E"]["median"])
    p2 = best_p2[1]
    marker = "x" if p2.get("disqualified") else "D"
    ax.scatter(p2["raw_ll"]["median"], p2["max_sustained_E"]["median"],
               s=100, c="orange", marker=marker, zorder=5,
               label=f"P2-{best_p2[0]}" + (" (DQ)" if p2.get("disqualified") else ""))

    # Patch 3
    p3 = agg["patch3"]
    marker = "x" if p3.get("disqualified") else "^"
    ax.scatter(p3["raw_ll"]["median"], p3["max_sustained_E"]["median"],
               s=100, c="red", marker=marker, zorder=5,
               label="P3" + (" (DQ)" if p3.get("disqualified") else ""))

    ax.set_xlabel("Median Raw LL")
    ax.set_ylabel("Median Max Sustained E(t)")
    ax.set_title("LL vs E(t) Buildup Tradeoff")
    ax.legend()
    ax.grid(True, alpha=0.3)

    out = RESULTS_DIR / "ll_tradeoff.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out}")


def _plot_ll_delta_histograms(results: list[dict]) -> None:
    """Histogram of per-event LL delta for key configs."""
    success = [r for r in results if r.get("status") == "success"]
    if len(success) < 3:
        return

    configs_to_plot = {
        "P1-k1": [r["patch1"]["k1"]["ll_delta"] for r in success],
        "P1-k2": [r["patch1"]["k2"]["ll_delta"] for r in success],
        "P3": [r["patch3"]["ll_delta"] for r in success],
    }

    # Add best P2
    best_p2_name = None
    best_p2_med = -np.inf
    for lr in LAMBDA_REG_VALUES:
        lrname = f"lr_{lr}"
        vals = [r["patch2"][lrname]["ll_delta"] for r in success]
        med_sust = np.median([r["patch2"][lrname]["max_sustained_E"] for r in success])
        if med_sust > best_p2_med:
            best_p2_med = med_sust
            best_p2_name = lrname
    if best_p2_name:
        configs_to_plot[f"P2-{best_p2_name}"] = [
            r["patch2"][best_p2_name]["ll_delta"] for r in success
        ]

    n_plots = len(configs_to_plot)
    fig, axes = plt.subplots(1, n_plots, figsize=(4 * n_plots, 4), sharey=True)
    if n_plots == 1:
        axes = [axes]

    colors = {"P1-k1": "blue", "P1-k2": "cyan", "P3": "red"}

    for ax, (name, deltas) in zip(axes, configs_to_plot.items()):
        color = colors.get(name, "orange")
        ax.hist(deltas, bins=15, color=color, edgecolor="black", alpha=0.7)
        ax.axvline(0, color="black", ls="--", alpha=0.5)
        ax.axvline(np.median(deltas), color="red", ls="-",
                   label=f"Median={np.median(deltas):.0f}")
        ax.set_xlabel("LL Delta (patch - baseline)")
        ax.set_title(name)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Count")
    fig.suptitle("Per-Event LL Sacrifice by Patch", fontsize=12)
    fig.tight_layout()

    out = RESULTS_DIR / "ll_delta_distribution.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out}")


def _plot_n_base_distribution(results: list[dict]) -> None:
    """Bar chart of n_base distributions per config."""
    success = [r for r in results if r.get("status") == "success"]
    if len(success) < 3:
        return

    configs = {}
    configs["baseline"] = [r["baseline"]["n_base"] for r in success]
    for kname in [f"k{k}" for k in K_MULTIPLIERS]:
        configs[f"P1-{kname}"] = [r["patch1"][kname]["n_base"] for r in success]
    configs["P3"] = [r["patch3"]["n_base"] for r in success]

    fig, ax = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(configs))
    medians = [np.median(v) for v in configs.values()]
    p25 = [np.percentile(v, 25) for v in configs.values()]
    p75 = [np.percentile(v, 75) for v in configs.values()]

    ax.bar(positions, medians, color="steelblue", alpha=0.7, edgecolor="black")
    ax.errorbar(positions, medians,
                yerr=[np.array(medians) - np.array(p25),
                      np.array(p75) - np.array(medians)],
                fmt="none", color="black", capsize=4)
    ax.axhline(0.90, color="red", ls="--", label="n_base ceiling (0.90)")
    ax.set_xticks(positions)
    ax.set_xticklabels(list(configs.keys()), rotation=30, ha="right")
    ax.set_ylabel("n_base")
    ax.set_title("Branching Ratio by Config")
    ax.legend()

    out = RESULTS_DIR / "n_base_distribution.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out}")


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Phase A Beta/Decay Diagnostic")
    parser.add_argument("--max-events", type=int, default=20,
                        help="Number of events to diagnose (default: 20)")
    parser.add_argument("--workers", type=int, default=4,
                        help="Parallel workers (default: 4)")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Select events
    selected = select_diagnostic_events(args.max_events)

    # Assert test split safety
    event_dates = [e["date"] for e in selected]
    assert_test_split_not_touched(event_dates)

    # Build work items
    work_items = [
        {"ticker": e["ticker"], "date": e["date"], "event_idx": i}
        for i, e in enumerate(selected)
    ]

    # Numba warmup
    log.info("Numba warmup...")
    _warmup_numba()
    log.info("Warmup done.")

    # Process events
    log.info(f"Processing {len(work_items)} events with {args.workers} workers...")
    t_start = time.time()

    results = []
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
                log.error(f"Worker exception for {item['ticker']} {item['date']}: {e}")
                result = {
                    "ticker": item["ticker"], "date": item["date"],
                    "event_idx": item["event_idx"],
                    "status": "error", "error": str(e),
                }
            results.append(result)

    elapsed = time.time() - t_start
    n_success = sum(1 for r in results if r.get("status") == "success")
    n_error = sum(1 for r in results if r.get("status") == "error")
    log.info(f"Completed: {n_success} success, {n_error} errors in {elapsed:.1f}s")

    # Check fallback escalation
    n_fallback = sum(1 for r in results
                     if r.get("status") == "success" and r.get("burst_detection") == "fallback")
    if n_fallback > 3:
        log.warning(
            f"FALLBACK ESCALATION: {n_fallback}/{n_success} events hit burst detection fallback. "
            f"Patch 1 dynamic bounds may not be trustworthy."
        )

    # Save full results
    _write_json(results, RESULTS_DIR / "diagnostic_full_results.json")

    # Aggregate
    agg = _aggregate(results)
    _write_json(agg, RESULTS_DIR / "diagnostic_summary.json")

    # Print summary table
    _print_summary(agg)

    # Plots
    log.info("Generating plots...")
    _plot_e_traces(results)
    _plot_ll_tradeoff(agg)
    _plot_ll_delta_histograms(results)
    _plot_n_base_distribution(results)

    log.info(f"All outputs saved to {RESULTS_DIR}")


def _warmup_numba():
    """Warm up Numba JIT compilation."""
    t = np.array([0.0, 0.01, 0.02, 0.03, 0.04], dtype=np.float64)
    s = np.array([1, -1, 1, -1, 1], dtype=np.int8)
    lb = np.empty(5, dtype=np.float64)
    ls = np.empty(5, dtype=np.float64)
    E = np.empty(5, dtype=np.float64)
    Ed = np.empty(5, dtype=np.float64)
    hawkes_replay_fixed_beta(t, s, 0.1, 0.1, 0.1, 0.1, 0.5, 0.5, 50.0, 0.98, lb, ls, E, Ed)
    hawkes_log_likelihood(t, s, 0.1, 0.1, 0.1, 0.1, 0.5, 0.5, 50.0, 0.05)
    _branching_ratio_2x2_scalar(0.1, 0.1, 0.1, 0.1, 50.0)
    # Warmup Lee-Ready
    _lee_ready_signs(
        np.array([10.0, 10.1], dtype=np.float64),
        np.array([0, 1], dtype=np.int64),
        np.array([10.05], dtype=np.float64),
        np.array([0], dtype=np.int64),
    )
    _tick_test_signs(np.array([10.0, 10.1], dtype=np.float64))


def _write_json(data, path: Path):
    """Write JSON atomically."""
    import tempfile
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, suffix=".tmp", delete=False
    ) as f:
        json.dump(data, f, indent=2, default=_json_default)
        tmp = Path(f.name)
    import os as _os
    _os.replace(str(tmp), str(path))
    log.info(f"Written: {path}")


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def _print_summary(agg: dict):
    """Print a quick summary table to stdout."""
    print("\n" + "=" * 80)
    print("BETA DIAGNOSTIC SUMMARY")
    print("=" * 80)

    if agg.get("fallback_escalation"):
        print(f"\n*** FALLBACK ESCALATION: {agg['n_fallback']}/{agg['n_events']} events ***")

    print(f"\nEvents: {agg['n_events']} (fallbacks: {agg['n_fallback']})")

    print(f"\n{'Config':<20} {'Med beta':>8} {'Med n_base':>10} {'Med max_sust_E':>15} "
          f"{'Med LL delta':>13} {'DQ?':>4}")
    print("-" * 80)

    # Baseline
    bl = agg["baseline"]
    print(f"{'Baseline':<20} {bl['beta']['median']:>8.1f} {bl['n_base']['median']:>10.3f} "
          f"{bl['max_sustained_E']['median']:>15.3f} {'—':>13} {'':>4}")

    # Patch 1
    for kname in [f"k{k}" for k in K_MULTIPLIERS]:
        p = agg["patch1"][kname]
        dq = "YES" if p.get("disqualified") else ""
        print(f"{'P1-' + kname:<20} {p['beta']['median']:>8.1f} {p['n_base']['median']:>10.3f} "
              f"{p['max_sustained_E']['median']:>15.3f} {p['ll_delta']['median']:>13.0f} {dq:>4}")

    # Patch 2 — best
    best_p2_name, best_p2_val = max(
        agg["patch2"].items(),
        key=lambda kv: kv[1]["max_sustained_E"]["median"],
    )
    p = best_p2_val
    dq = "YES" if p.get("disqualified") else ""
    print(f"{'P2-' + best_p2_name:<20} {p['beta']['median']:>8.1f} {p['n_base']['median']:>10.3f} "
          f"{p['max_sustained_E']['median']:>15.3f} {p['ll_delta']['median']:>13.0f} {dq:>4}")

    # Patch 3
    p = agg["patch3"]
    dq = "YES" if p.get("disqualified") else ""
    print(f"{'P3':<20} {p['beta']['median']:>8.1f} {p['n_base']['median']:>10.3f} "
          f"{p['max_sustained_E']['median']:>15.3f} {p['ll_delta']['median']:>13.0f} {dq:>4}")

    print("=" * 80)


if __name__ == "__main__":
    main()
