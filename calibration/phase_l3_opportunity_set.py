#!/usr/bin/env python3
"""
Phase L3-0 -- Raw Opportunity Set Within EPG PASS Windows
==========================================================
Builds the raw opportunity set for entry gate stack research:
  - Training split only (2,162 events), holdout_boundary.json enforced
  - Replays Hawkes with extended parameter capture per trade
  - Replays EPG, extracts PASS windows, samples every 5s (skip first 10s/window)
  - Computes 17 features + MFE/MAE/return targets per sample point
  - Writes results/phase_l3/opportunity_set.parquet

Hard stops (reported to console, script aborts):
  < 500,000 samples total
  > 5% replay errors across events
  > 25% null rate for any individual feature
  > 10% null rate for MFE target

Usage:
    python -m calibration.phase_l3_opportunity_set                     # full run
    python -m calibration.phase_l3_opportunity_set --max-events 20    # smoke test
    python -m calibration.phase_l3_opportunity_set --resume            # resume checkpoint
    python -m calibration.phase_l3_opportunity_set --workers 6
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import pickle
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loaders.trades import load_trades, list_events, compute_lambda_ref_per_event
from data.loaders.quotes import load_quotes
from data.schemas.mom_db import CONFIG_DIR, NS_PER_SECOND
from core.hawkes.forgetting import (
    fit_hawkes_forgetting, fit_online, HawkesParams, _weighted_log_likelihood,
)
from core.hawkes.engine import hawkes_replay_fixed_beta
from core.ofi.trade_ofi import compute_trade_ofi
from core.events.event_anchor import EventAnchor
from core.events.participation_gate import ParticipationGate, GateState


# ── Constants ───────────────────────────────────────────────────────────────

PHASE_NAME   = "phase_l3_opp_set"
RESULTS_DIR  = Path(__file__).resolve().parent.parent / "results" / "phase_l3"
LOG_DIR      = Path(__file__).resolve().parent.parent / "logs"
CKPT_DIR     = Path(__file__).resolve().parent.parent / "checkpoints"

# EPG parameters (match runner.py exactly)
EPG_K        = 5
EPG_TAU      = 300.0
EPG_P        = 0.65
EPG_WARMUP   = 300.0

# Hawkes replay parameters (match runner.py exactly)
REFIT_INTERVAL  = 50
COLD_START_SIZE = 1000
REFIT_WINDOW    = 10000
BETA_FIXED      = 0.1
RHO             = 0.99
RHO_E           = 0.99

# Sampling parameters
SAMPLE_INTERVAL_SEC = 5.0   # sample every 5s within PASS windows
SKIP_FIRST_SEC      = 10.0  # skip first 10s of each PASS window

# Hard-stop thresholds
HARD_STOP_MIN_SAMPLES        = 500_000
HARD_STOP_MAX_ERROR_RATE     = 0.05
HARD_STOP_MAX_FEATURE_NULL   = 0.25
HARD_STOP_MAX_MFE_NULL       = 0.10

CHECKPOINT_INTERVAL = 50


# ── Logging ──────────────────────────────────────────────────────────────────

def setup_logging() -> logging.Logger:
    LOG_DIR.mkdir(exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"{PHASE_NAME}_{ts}.log"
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


# ── Test split assertion ─────────────────────────────────────────────────────

def assert_training_split(events: list[dict], boundary: dict) -> None:
    val_start = boundary["val_split_start_date"]
    violations = [e["date"] for e in events if e["date"] >= val_start]
    if violations:
        raise ValueError(
            f"SPLIT VIOLATION: {len(violations)} events at or after val boundary "
            f"{val_start}. First: {violations[0]}. Training split only."
        )


# ── Hawkes replay with extended parameter capture ────────────────────────────

def _hawkes_replay_extended(
    t_sec: np.ndarray,
    sides: np.ndarray,
    rho: float,
    lambda_ref: float,
    init_params_dict: dict,
    rho_E: float,
    lam_buy_out: np.ndarray,
    lam_sell_out: np.ndarray,
    E_out: np.ndarray,
    Edot_out: np.ndarray,
    n_base_out: np.ndarray,
    params_arr: np.ndarray,   # (N, 4): [alpha_buy_self, alpha_sell_self, mu_buy, mu_sell]
    cold_start_size: int = COLD_START_SIZE,
    refit_interval: int = REFIT_INTERVAL,
    window_size: int = REFIT_WINDOW,
    beta_fixed: float = BETA_FIXED,
) -> "HawkesParams | None":
    """Hawkes replay with online refitting AND per-trade parameter capture.

    Extends runner._hawkes_replay_with_refit to also fill params_arr (N, 4)
    with the currently-active fitted parameters at each trade index.
    params_arr[i] is constant within each refit chunk.

    Returns cold-start HawkesParams for lambda_ref_epg, or None if insufficient trades.
    """
    N = len(t_sec)
    if N == 0:
        return None

    cold_end = min(cold_start_size, N)

    def _fill_params_chunk(p: HawkesParams, c_start: int, c_end: int) -> None:
        params_arr[c_start:c_end, 0] = p.alpha_buy_self
        params_arr[c_start:c_end, 1] = p.alpha_sell_self
        params_arr[c_start:c_end, 2] = p.mu_buy
        params_arr[c_start:c_end, 3] = p.mu_sell

    if cold_end < 100:
        # Too few trades — fall back to config params for entire event
        _p = HawkesParams(
            alpha_buy_self=init_params_dict["alpha_buy_self"],
            alpha_buy_cross=0.0,
            alpha_sell_self=init_params_dict["alpha_sell_self"],
            alpha_sell_cross=0.0,
            mu_buy=init_params_dict["mu_buy"],
            mu_sell=init_params_dict["mu_sell"],
            beta=beta_fixed,
            log_likelihood=-np.inf,
            n_events_used=cold_end,
        )
        hawkes_replay_fixed_beta(
            t_sec, sides,
            _p.alpha_buy_self, 0.0,
            _p.alpha_sell_self, 0.0,
            _p.mu_buy, _p.mu_sell,
            beta_fixed, rho_E,
            lam_buy_out, lam_sell_out, E_out, Edot_out,
        )
        _nb = (_p.alpha_buy_self + _p.alpha_sell_self) / beta_fixed
        n_base_out[:] = _nb
        _fill_params_chunk(_p, 0, N)
        return None

    init_arr = np.array([
        init_params_dict["alpha_buy_self"],
        init_params_dict["alpha_sell_self"],
        init_params_dict["mu_buy"],
        init_params_dict["mu_sell"],
    ])

    params = fit_hawkes_forgetting(
        t_sec=t_sec[:cold_end],
        sides=sides[:cold_end],
        rho=rho,
        lambda_ref=lambda_ref,
        T=float(t_sec[cold_end - 1]),
        init_params=init_arr,
        n_restarts=5,
        beta_fixed=beta_fixed,
    )
    cold_start_params = params

    # Build chunk boundaries
    refit_points = list(range(cold_end + refit_interval, N + 1, refit_interval))
    if refit_points and refit_points[-1] < N:
        refit_points.append(N)
    elif not refit_points and N > cold_end:
        refit_points = [N]

    if refit_points:
        chunk_starts = [0, cold_end] + refit_points[:-1]
        chunk_ends   = [cold_end] + refit_points
    else:
        chunk_starts = [0, cold_end]
        chunk_ends   = [cold_end, N]

    if not refit_points:
        chunk_starts = [0]
        chunk_ends   = [N]

    R_buy  = 0.0
    R_sell = 0.0
    E_prev = 1.0
    Edot_ema = 0.0

    for chunk_idx in range(len(chunk_ends)):
        c_start = chunk_starts[chunk_idx]
        c_end   = chunk_ends[chunk_idx]
        if c_start >= c_end:
            continue

        if chunk_idx > 0:
            w_start = max(0, c_end - window_size)
            params = fit_online(
                t_sec=t_sec[w_start:c_end],
                sides=sides[w_start:c_end],
                rho=rho,
                lambda_ref=lambda_ref,
                prev_params=params,
                T=float(t_sec[c_end - 1]),
                n_restarts=1,
                beta_fixed=beta_fixed,
            )

        mu_total = params.mu_buy + params.mu_sell
        if mu_total < 1e-10:
            mu_total = 1e-10
        chunk_n_base = (params.alpha_buy_self + params.alpha_sell_self) / beta_fixed

        # Fill params_arr for entire chunk
        _fill_params_chunk(params, c_start, c_end)

        for i in range(c_start, c_end):
            n_base_out[i] = chunk_n_base

            if i == 0:
                lam_b  = params.mu_buy
                lam_s  = params.mu_sell
                lam_total = max(lam_b, 0.0) + max(lam_s, 0.0)
                E_val  = lam_total / mu_total

                lam_buy_out[0]  = max(lam_b, 0.0)
                lam_sell_out[0] = max(lam_s, 0.0)
                E_out[0]   = E_val
                Edot_out[0] = 0.0

                if sides[0] == 1:
                    R_buy = 1.0
                else:
                    R_sell = 1.0
                E_prev = E_val
            else:
                dt = t_sec[i] - t_sec[i - 1]
                if dt > 0:
                    decay  = math.exp(-params.beta * dt)
                    R_buy  *= decay
                    R_sell *= decay

                lam_b = params.mu_buy  + params.alpha_buy_self  * R_buy
                lam_s = params.mu_sell + params.alpha_sell_self * R_sell

                lam_b = max(lam_b, 0.0)
                lam_s = max(lam_s, 0.0)

                lam_total = lam_b + lam_s
                E_val     = lam_total / mu_total

                dt_capped = min(dt, 1.0) if dt > 1e-12 else 1e-12
                raw_slope = (E_val - E_prev) / dt_capped
                Edot_ema  = RHO_E * Edot_ema + (1.0 - RHO_E) * raw_slope

                lam_buy_out[i]  = lam_b
                lam_sell_out[i] = lam_s
                E_out[i]   = E_val
                Edot_out[i] = Edot_ema

                if sides[i] == 1:
                    R_buy  += 1.0
                else:
                    R_sell += 1.0

                E_prev = E_val

    return cold_start_params


# ── Feature helper functions ─────────────────────────────────────────────────

def _compute_sell_ratio_window(
    sides: np.ndarray,
    t_sec: np.ndarray,
    k: int,
    window_sec: float = 30.0,
) -> float:
    """Fraction of sells in last window_sec seconds before trade k (inclusive)."""
    t_lo = t_sec[k] - window_sec
    # Binary search for first index with t_sec >= t_lo
    lo = np.searchsorted(t_sec[:k + 1], t_lo, side='left')
    n_total = k - lo + 1
    if n_total <= 0:
        return float("nan")
    n_sell = int(np.sum(sides[lo:k + 1] == -1))
    return n_sell / n_total


def _compute_ofi_bin_consistency(
    sides: np.ndarray,
    sizes: np.ndarray,
    t_sec: np.ndarray,
    k: int,
    window_sec: float = 30.0,
    bin_sec: float = 5.0,
) -> float:
    """Fraction of 5s bins (in last 30s) where signed vol matches overall direction."""
    t_lo = t_sec[k] - window_sec
    lo = np.searchsorted(t_sec[:k + 1], t_lo, side='left')
    if k - lo < 1:
        return float("nan")

    t_window = t_sec[lo:k + 1]
    sv_window = sides[lo:k + 1].astype(np.float64) * sizes[lo:k + 1].astype(np.float64)

    t_ref = t_window[0]
    bin_indices = ((t_window - t_ref) / bin_sec).astype(int)
    n_bins = int(bin_indices[-1]) + 1
    if n_bins < 2:
        return float("nan")

    bin_sv = np.zeros(n_bins, dtype=np.float64)
    for j, b in enumerate(bin_indices):
        bin_sv[b] += sv_window[j]

    overall_dir = np.sign(np.sum(sv_window))
    if overall_dir == 0:
        return float("nan")

    n_match = int(np.sum(np.sign(bin_sv) == overall_dir))
    return n_match / n_bins


def _hawkes_ll_window(
    t_sec: np.ndarray,
    sides: np.ndarray,
    k: int,
    n_window: int,
    params_arr: np.ndarray,
    beta_fixed: float = BETA_FIXED,
    rho: float = RHO,
) -> float:
    """Normalized Hawkes log-likelihood over last n_window trades at index k."""
    w_start = max(0, k - n_window + 1)
    n_actual = k - w_start + 1
    if n_actual < 2:
        return float("nan")

    ts = t_sec[w_start:k + 1]
    ss = sides[w_start:k + 1].astype(np.int8)

    ll = _weighted_log_likelihood(
        ts, ss,
        float(params_arr[k, 0]),   # alpha_buy_self
        float(params_arr[k, 1]),   # alpha_sell_self
        float(params_arr[k, 2]),   # mu_buy
        float(params_arr[k, 3]),   # mu_sell
        beta_fixed,
        float(ts[-1]),             # T = last event in window
        rho,
    )
    if not math.isfinite(ll):
        return float("nan")
    return ll / n_actual


def _compute_cvd_slope(
    sides: np.ndarray,
    sizes: np.ndarray,
    t_sec: np.ndarray,
    T_event_idx: int,
    k: int,
    T_event_t_sec: float,
) -> float:
    """Slope of CVD (cumulative signed vol) from T_event to trade k.

    Returns (CVD[k] - CVD[T_event]) / elapsed_sec. NaN if < 2 points.
    """
    if k <= T_event_idx:
        return float("nan")
    n = k - T_event_idx + 1
    if n < 2:
        return float("nan")
    elapsed = t_sec[k] - T_event_t_sec
    if elapsed <= 0:
        return float("nan")
    sv_slice = sides[T_event_idx:k + 1].astype(np.float64) * sizes[T_event_idx:k + 1].astype(np.float64)
    cvd_end = float(np.sum(sv_slice))
    return cvd_end / elapsed


def _find_mid_at_trades(trade_ts: np.ndarray, quote_ts: np.ndarray,
                        bid: np.ndarray, ask: np.ndarray):
    """Forward-fill mid and spread from quotes at each trade timestamp."""
    n = len(trade_ts)
    mid    = np.empty(n, dtype=np.float64)
    spread = np.empty(n, dtype=np.float64)
    q_idx  = 0
    n_q    = len(quote_ts)
    for i in range(n):
        while q_idx < n_q - 1 and quote_ts[q_idx + 1] <= trade_ts[i]:
            q_idx += 1
        mid[i]    = (bid[q_idx] + ask[q_idx]) / 2.0
        spread[i] = ask[q_idx] - bid[q_idx]
    return mid, spread


def _compute_delta_mid_5s(t_sec: np.ndarray, mid: np.ndarray) -> np.ndarray:
    """Trailing 5s mid change at each trade."""
    n     = len(t_sec)
    delta = np.full(n, np.nan, dtype=np.float64)
    j     = 0
    for i in range(n):
        target = t_sec[i] - 5.0
        if target < t_sec[0]:
            continue
        while j < i - 1 and t_sec[j + 1] <= target:
            j += 1
        delta[i] = mid[i] - mid[j]
    return delta


def _compute_mfe_mae(
    trade_ts: np.ndarray,
    k: int,
    q_ts: np.ndarray,
    q_mid: np.ndarray,
    mid0: float,
    spread0: float,
    window_sec: float = 30.0,
    start_offset_sec: float = 1.0,
) -> tuple[float, float, float]:
    """Compute MFE_30s, MAE_30s, return_t20s at trade index k.

    MFE_30s = max(future_mid - mid0) / mid0 - half_spread_pct  (ceiling of net upside)
    MAE_30s = (min_future_mid - mid0) / mid0                   (adverse move, no cost adj)
    return_t20s = (mid_at_t+20s - mid0) / mid0
    """
    if mid0 <= 0 or len(q_ts) == 0:
        return float("nan"), float("nan"), float("nan")

    t0_ns    = int(trade_ts[k])
    t_lo_ns  = t0_ns + int(start_offset_sec * NS_PER_SECOND)
    t_hi_ns  = t0_ns + int(window_sec * NS_PER_SECOND)
    t20_ns   = t0_ns + int(20 * NS_PER_SECOND)

    # Session boundary guard: require full window_sec of quotes after sample point.
    # Samples near session end have truncated MFE windows -- mark as null rather
    # than computing a biased partial-window value.
    if q_ts[-1] < t_hi_ns:
        return float("nan"), float("nan"), float("nan")

    lo = int(np.searchsorted(q_ts, t_lo_ns, side='left'))
    hi = int(np.searchsorted(q_ts, t_hi_ns, side='right'))

    if lo >= hi:
        return float("nan"), float("nan"), float("nan")

    future_mids = q_mid[lo:hi]
    valid = (future_mids > 0) & np.isfinite(future_mids)
    if not valid.any():
        return float("nan"), float("nan"), float("nan")

    fm = future_mids[valid]
    half_spread_pct = (spread0 / mid0 / 2.0) if mid0 > 0 else 0.0

    mfe_30s = float(np.max(fm))   / mid0 - 1.0 - half_spread_pct
    mae_30s = float(np.min(fm))   / mid0 - 1.0

    # return_t20s: last quote at or before t+20s
    idx20 = int(np.searchsorted(q_ts, t20_ns, side='right')) - 1
    if idx20 < 0:
        return_t20s = float("nan")
    else:
        m20 = q_mid[idx20]
        return_t20s = (float(m20) / mid0 - 1.0) if m20 > 0 else float("nan")

    return mfe_30s, mae_30s, return_t20s


# ── Main worker ──────────────────────────────────────────────────────────────

def process_event(args: dict) -> dict:
    """Process one training event: replay Hawkes + EPG, extract sample points.

    Returns dict with:
        status: "ok" | "error" | "no_tevent" | "no_pass" | "skipped"
        event_id: "{ticker}_{date}"
        samples: list of sample dicts (empty on non-ok)
        error: str (on error only)
    """
    ticker    = args["ticker"]
    date      = args["date"]
    mom_pct   = args["mom_pct"]
    fp        = args["hawkes_params"]
    q_bar_cfg = args["q_bar_cfg"]

    event_id = f"{ticker}_{date}"
    base = {"event_id": event_id, "samples": []}

    try:
        # 1. Load data
        td = load_trades(ticker, date, mom_pct)
        if td is None or td.n_trades < 50:
            return {**base, "status": "skipped", "reason": "insufficient_trades"}

        qd = load_quotes(ticker, date, mom_pct)
        if qd is None or qd.n_quotes < 10:
            return {**base, "status": "skipped", "reason": "insufficient_quotes"}

        N = td.n_trades

        # 2. Classify sides with two-step OFI
        tier_qbar = q_bar_cfg.get("wide", {}).get("q_bar_fallback", 200.0)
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
        sides = ofi_result.sides  # int8: +1/-1/0

        # 3. Hawkes replay with extended parameter capture
        lam_buy_out  = np.zeros(N, dtype=np.float64)
        lam_sell_out = np.zeros(N, dtype=np.float64)
        E_out        = np.zeros(N, dtype=np.float64)
        Edot_out     = np.zeros(N, dtype=np.float64)
        n_base_out   = np.zeros(N, dtype=np.float64)
        params_arr   = np.zeros((N, 4), dtype=np.float64)  # [ab_self, as_self, mu_b, mu_s]

        global_lref = fp["mu_buy"] + fp["mu_sell"]
        per_ev_lref = compute_lambda_ref_per_event(ticker, date)
        lambda_ref  = per_ev_lref if (math.isfinite(per_ev_lref) and per_ev_lref > 0) else global_lref

        cold_start_params = _hawkes_replay_extended(
            t_sec=td.t_sec, sides=sides,
            rho=RHO, lambda_ref=lambda_ref,
            init_params_dict=fp, rho_E=RHO_E,
            lam_buy_out=lam_buy_out, lam_sell_out=lam_sell_out,
            E_out=E_out, Edot_out=Edot_out,
            n_base_out=n_base_out, params_arr=params_arr,
        )

        lambda_hat = lam_buy_out + lam_sell_out

        # 4. EPG replay (same as runner)
        global_lref_epg = fp["mu_buy"] + fp["mu_sell"]
        anchor = EventAnchor(lambda_ref=global_lref_epg, k_multiplier=EPG_K)
        if cold_start_params is not None:
            lref_epg = cold_start_params.mu_buy + cold_start_params.mu_sell
            if lref_epg > 0:
                anchor.set_lambda_ref(lref_epg)

        gate = ParticipationGate(
            half_life_seconds=EPG_TAU,
            peak_threshold_p=EPG_P,
            warmup_seconds=EPG_WARMUP,
        )

        epg_states           = []
        T_event_fired        = False
        T_event_t_sec        = None
        T_event_trade_idx    = None

        for i in range(N):
            t_ev = anchor.update(lambda_hat[i], td.t_sec[i])
            if t_ev is not None and not T_event_fired:
                gate.activate(t_ev)
                T_event_fired     = True
                T_event_t_sec     = td.t_sec[i]
                T_event_trade_idx = i
            dv = float(td.prices[i]) * float(td.sizes[i])
            gs = gate.update(dv, td.t_sec[i])
            epg_states.append(gs)

        if not T_event_fired:
            return {**base, "status": "no_tevent"}

        # 5. Running E-peak since T_event (causal)
        e_peak_since_tevent = np.full(N, np.nan)
        running_max = 0.0
        for i in range(T_event_trade_idx, N):
            if E_out[i] > running_max:
                running_max = E_out[i]
            e_peak_since_tevent[i] = running_max

        # 6. Mid/spread at each trade + delta_mid_5s
        mid_arr, spread_arr = _find_mid_at_trades(
            td.timestamps, qd.timestamps, qd.bid_prices, qd.ask_prices,
        )
        delta_mid_5s = _compute_delta_mid_5s(td.t_sec, mid_arr)

        # Pre-compute quote mids for MFE lookups
        q_mid = (qd.bid_prices + qd.ask_prices) / 2.0

        # Pre-compute cumulative signed volume for CVD
        sv_full = sides.astype(np.float64) * td.sizes.astype(np.float64)

        # 7. Find PASS windows and extract samples
        pass_windows = []
        in_pass  = False
        w_start  = None
        for i in range(N):
            is_pass = (epg_states[i] == GateState.PASS)
            if is_pass and not in_pass:
                in_pass = True
                w_start = i
            elif not is_pass and in_pass:
                pass_windows.append((w_start, i - 1))
                in_pass = False
                w_start = None
        if in_pass and w_start is not None:
            pass_windows.append((w_start, N - 1))

        if not pass_windows:
            return {**base, "status": "no_pass"}

        samples = []

        for (pw_start_idx, pw_end_idx) in pass_windows:
            t_pw_start = td.t_sec[pw_start_idx]
            t_pw_end   = td.t_sec[pw_end_idx]

            t_sample_lo = t_pw_start + SKIP_FIRST_SEC
            if t_sample_lo >= t_pw_end:
                continue  # window too short to sample from after skip

            # Generate sample times
            t_samples = np.arange(t_sample_lo, t_pw_end + 1e-9, SAMPLE_INTERVAL_SEC)

            for t_sample in t_samples:
                # Last trade at or before t_sample within this PASS window
                k = int(np.searchsorted(td.t_sec, t_sample, side='right')) - 1
                if k < pw_start_idx or k > pw_end_idx:
                    continue
                if k < T_event_trade_idx:
                    continue

                # Verify still in PASS at trade k
                if epg_states[k] != GateState.PASS:
                    continue

                mid0    = float(mid_arr[k])
                spread0 = float(spread_arr[k])
                if mid0 <= 0 or spread0 <= 0:
                    continue

                # ── Hawkes state features ──
                n_base_k   = float(n_base_out[k])
                E_val_k    = float(E_out[k])
                E_margin_k = E_val_k - 1.0   # excess above resting state (E=1 at rest)
                e_peak_k   = float(e_peak_since_tevent[k])
                e_peak_ratio_k = (E_val_k / e_peak_k) if e_peak_k > 1e-12 else float("nan")
                lambda_hat_accel_k = float(Edot_out[k])

                # ── Hawkes LL window features ──
                ll_25  = _hawkes_ll_window(td.t_sec, sides, k, 25,  params_arr)
                ll_50  = _hawkes_ll_window(td.t_sec, sides, k, 50,  params_arr)
                ll_100 = _hawkes_ll_window(td.t_sec, sides, k, 100, params_arr)
                ll_200 = _hawkes_ll_window(td.t_sec, sides, k, 200, params_arr)

                # ── OFI/flow features ──
                ofi_norm_10s_k  = float(ofi_result.ofi_norm[k])
                if not math.isfinite(ofi_norm_10s_k):
                    ofi_norm_10s_k = float("nan")

                sell_ratio_30s_k    = _compute_sell_ratio_window(sides, td.t_sec, k, 30.0)
                ofi_bin_consist_k   = _compute_ofi_bin_consistency(sides, td.sizes, td.t_sec, k, 30.0, 5.0)
                cvd_slope_since_T_k = _compute_cvd_slope(sides, td.sizes, td.t_sec,
                                                          T_event_trade_idx, k, T_event_t_sec)

                # ── Gate 3 continuous ──
                dm5 = float(delta_mid_5s[k])
                gate3_continuous_k = (dm5 / spread0) if math.isfinite(dm5) else float("nan")

                # ── Market structure features ──
                spread_pct_k = spread0 / mid0

                t_lo_10s = td.t_sec[k] - 10.0
                tr_lo    = int(np.searchsorted(td.t_sec[:k + 1], t_lo_10s, side='left'))
                trade_arr_rate_k = float(k - tr_lo + 1) / 10.0

                burst_age_k = float(td.t_sec[k] - T_event_t_sec)

                # ── Targets ──
                mfe_30s, mae_30s, return_t20s = _compute_mfe_mae(
                    td.timestamps, k, qd.timestamps, q_mid, mid0, spread0,
                )

                samples.append({
                    "event_id":             event_id,
                    "ticker":               ticker,
                    "date":                 date,
                    "sample_t_sec":         float(td.t_sec[k]),
                    "trade_idx":            k,
                    # Hawkes state
                    "n_base":               n_base_k,
                    "E_val":                E_val_k,
                    "E_margin":             E_margin_k,
                    "e_peak_ratio":         e_peak_ratio_k,
                    "lambda_hat_accel":     lambda_hat_accel_k,
                    # Hawkes LL
                    "hawkes_ll_25":         ll_25,
                    "hawkes_ll_50":         ll_50,
                    "hawkes_ll_100":        ll_100,
                    "hawkes_ll_200":        ll_200,
                    # OFI/flow
                    "ofi_norm_10s":         ofi_norm_10s_k,
                    "sell_ratio_30s":       sell_ratio_30s_k,
                    "ofi_bin_consistency":  ofi_bin_consist_k,
                    "cvd_slope_since_T":    cvd_slope_since_T_k,
                    # Gate 3
                    "gate3_continuous":     gate3_continuous_k,
                    # Market structure
                    "spread_pct":           spread_pct_k,
                    "trade_arrival_rate_10s": trade_arr_rate_k,
                    "burst_age_sec":        burst_age_k,
                    # Targets
                    "mfe_30s":              mfe_30s,
                    "mae_30s":              mae_30s,
                    "return_t20s":          return_t20s,
                })

        return {**base, "status": "ok", "samples": samples, "n_samples": len(samples)}

    except Exception as e:
        return {
            **base,
            "status":    "error",
            "error":     str(e),
            "traceback": traceback.format_exc(),
        }


# ── Checkpointing ─────────────────────────────────────────────────────────────

def _ckpt_path(idx: int) -> Path:
    CKPT_DIR.mkdir(exist_ok=True)
    return CKPT_DIR / f"{PHASE_NAME}_checkpoint_{idx}.pkl"


def _save_checkpoint(idx: int, state: dict) -> None:
    with open(_ckpt_path(idx), "wb") as f:
        pickle.dump(state, f)
    log.info(f"Checkpoint written at event {idx}")


def _load_latest_checkpoint() -> "tuple[int, dict] | None":
    ckpts = sorted(CKPT_DIR.glob(f"{PHASE_NAME}_checkpoint_*.pkl"))
    if not ckpts:
        return None
    latest = ckpts[-1]
    idx    = int(latest.stem.split("_")[-1])
    with open(latest, "rb") as f:
        state = pickle.load(f)
    log.info(f"Resuming from checkpoint event {idx}")
    return idx, state


def _cleanup_checkpoints() -> None:
    for p in CKPT_DIR.glob(f"{PHASE_NAME}_checkpoint_*.pkl"):
        p.unlink()
    log.info("Checkpoints cleaned up")


# ── Atomic write ─────────────────────────────────────────────────────────────

def _write_parquet_atomic(records: list[dict], output_path: Path) -> None:
    """Write list of dicts to parquet atomically."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    output_path.parent.mkdir(parents=True, exist_ok=True)

    table = pa.Table.from_pylist(records)
    tmp_path = output_path.with_suffix(".tmp.parquet")
    pq.write_table(table, str(tmp_path), row_group_size=100_000)
    os.replace(str(tmp_path), str(output_path))
    log.info(f"Written: {output_path} ({len(records):,} rows)")


# ── Hard stop checks ─────────────────────────────────────────────────────────

FEATURE_COLS = [
    "n_base", "E_val", "E_margin", "e_peak_ratio", "lambda_hat_accel",
    "hawkes_ll_25", "hawkes_ll_50", "hawkes_ll_100", "hawkes_ll_200",
    "ofi_norm_10s", "sell_ratio_30s", "ofi_bin_consistency", "cvd_slope_since_T",
    "gate3_continuous",
    "spread_pct", "trade_arrival_rate_10s", "burst_age_sec",
]


def _check_hard_stops(
    all_samples: list[dict],
    n_events_total: int,
    n_errors: int,
    min_samples: int = HARD_STOP_MIN_SAMPLES,
) -> list[str]:
    """Return list of hard-stop violation strings (empty = all pass).

    min_samples: full run=500K, screen run=20K.
    """
    violations = []

    n_samples = len(all_samples)
    if n_samples < min_samples:
        violations.append(
            f"HARD STOP: only {n_samples:,} samples (minimum {min_samples:,})"
        )

    error_rate = n_errors / max(n_events_total, 1)
    if error_rate > HARD_STOP_MAX_ERROR_RATE:
        violations.append(
            f"HARD STOP: error rate {error_rate:.1%} > {HARD_STOP_MAX_ERROR_RATE:.1%}"
        )

    if not all_samples:
        return violations

    for col in FEATURE_COLS:
        vals = [s[col] for s in all_samples]
        n_null = sum(1 for v in vals if v is None or (isinstance(v, float) and math.isnan(v)))
        null_rate = n_null / len(vals)
        if null_rate > HARD_STOP_MAX_FEATURE_NULL:
            violations.append(
                f"HARD STOP: feature '{col}' null rate {null_rate:.1%} > "
                f"{HARD_STOP_MAX_FEATURE_NULL:.1%}"
            )

    mfe_vals  = [s["mfe_30s"] for s in all_samples]
    n_mfe_null = sum(1 for v in mfe_vals if v is None or (isinstance(v, float) and math.isnan(v)))
    mfe_null_rate = n_mfe_null / len(mfe_vals)
    if mfe_null_rate > HARD_STOP_MAX_MFE_NULL:
        violations.append(
            f"HARD STOP: mfe_30s null rate {mfe_null_rate:.1%} > {HARD_STOP_MAX_MFE_NULL:.1%}"
        )

    return violations


# ── Main ─────────────────────────────────────────────────────────────────────

def _stratified_sample(events: list[dict], n: int, seed: int = 42) -> list[dict]:
    """Year-stratified random sample of n events from the training split.

    Groups events by calendar year, allocates n // n_years per year, then
    top-fills from the largest year if total < n. Reproducible via seed.
    """
    import random
    rng = random.Random(seed)

    by_year: dict[str, list[dict]] = {}
    for e in events:
        yr = e["date"][:4]
        by_year.setdefault(yr, []).append(e)

    years = sorted(by_year.keys())
    n_years = len(years)
    if n_years == 0:
        return []

    per_year = max(1, n // n_years)

    sampled: list[dict] = []
    for yr in years:
        pool = by_year[yr]
        k = min(per_year, len(pool))
        sampled.extend(rng.sample(pool, k))

    # Top-fill or trim to exactly n
    if len(sampled) < n:
        already = {id(e) for e in sampled}
        remaining = [e for e in events if id(e) not in already]
        rng.shuffle(remaining)
        sampled.extend(remaining[: n - len(sampled)])
    elif len(sampled) > n:
        rng.shuffle(sampled)
        sampled = sampled[:n]

    return sampled


def parse_args():
    p = argparse.ArgumentParser(description="Phase L3-0: raw opportunity set")
    p.add_argument("--max-events", type=int, default=None,
                   help="Limit to N events (smoke test)")
    p.add_argument("--sample", type=int, default=None,
                   help="Year-stratified random sample of N events (screen run)")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed for --sample stratification (default: 42)")
    p.add_argument("--output", type=str, default=None,
                   help="Output directory (default: results/phase_l3/ or results/phase_l3/screen/ with --sample)")
    p.add_argument("--features", type=str, nargs="*", default=None,
                   help="Feature columns to keep in output parquet (default: all 17); "
                        "non-feature columns (event_id, targets, etc.) always kept")
    p.add_argument("--resume", action="store_true",
                   help="Resume from latest checkpoint")
    p.add_argument("--workers", type=int, default=6,
                   help="Parallel workers (default: 6)")
    return p.parse_args()


def main():
    args = parse_args()

    # Load configs
    boundary_path = CONFIG_DIR / "holdout_boundary.json"
    if not boundary_path.exists():
        raise FileNotFoundError(f"Missing: {boundary_path}")
    with open(boundary_path) as f:
        boundary = json.load(f)

    hawkes_path = CONFIG_DIR / "hawkes_params.json"
    if not hawkes_path.exists():
        raise FileNotFoundError(f"Missing: {hawkes_path}")
    with open(hawkes_path) as f:
        hawkes_params = json.load(f)

    q_bar_path = CONFIG_DIR / "q_bar_tiers.json"
    if not q_bar_path.exists():
        raise FileNotFoundError(f"Missing: {q_bar_path}")
    with open(q_bar_path) as f:
        q_bar_cfg = json.load(f)

    # Load training events
    val_start  = boundary["val_split_start_date"]
    all_events = list_events(min_mom=50.0, require_date=True)
    events     = [e for e in all_events if e["date"] < val_start]

    assert_training_split(events, boundary)

    # Stratified sample (screen run)
    is_screen = args.sample is not None
    if is_screen:
        events = _stratified_sample(events, args.sample, seed=args.seed)
        log.info(f"Stratified sample (seed={args.seed}): {len(events)} events")
    elif args.max_events:
        events = events[:args.max_events]

    log.info(f"Training events: {len(events):,}")

    # Determine output directory and filename
    if args.output:
        out_dir = Path(args.output)
    elif is_screen:
        out_dir = RESULTS_DIR / "screen"
    else:
        out_dir = RESULTS_DIR

    out_fname = f"opportunity_set_{args.sample}.parquet" if is_screen else "opportunity_set.parquet"

    # Screen runs use a lower minimum-samples hard stop (20K vs 500K)
    min_samples = 20_000 if is_screen else HARD_STOP_MIN_SAMPLES

    # Resume or fresh start
    start_idx   = 0
    all_samples = []
    n_errors    = 0

    if args.resume:
        result = _load_latest_checkpoint()
        if result is not None:
            start_idx, state = result
            all_samples = state["all_samples"]
            n_errors    = state["n_errors"]

    # Build work items
    work_items = [
        {
            "ticker":        e["ticker"],
            "date":          e["date"],
            "mom_pct":       e["mom_pct"],
            "hawkes_params": hawkes_params,
            "q_bar_cfg":     q_bar_cfg,
        }
        for e in events[start_idx:]
    ]

    total     = len(events)
    completed = start_idx
    t_start   = time.time()

    log.info(f"Starting from event {start_idx}/{total} with {args.workers} workers")

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(process_event, item): item
            for item in work_items
        }

        for future in as_completed(futures):
            item   = futures[future]
            ev_id  = f"{item['ticker']}_{item['date']}"
            completed += 1

            try:
                result = future.result()
            except Exception as e:
                log.error(f"Worker exception for {ev_id}: {e}", exc_info=True)
                n_errors += 1
                result = {"status": "error", "event_id": ev_id, "samples": [], "error": str(e)}

            status = result.get("status", "unknown")
            n_new  = len(result.get("samples", []))

            if status == "ok":
                all_samples.extend(result["samples"])
                log.info(
                    f"[{completed}/{total}] {ev_id} | "
                    f"samples={n_new} | total={len(all_samples):,}"
                )
            elif status == "error":
                n_errors += 1
                log.error(
                    f"[{completed}/{total}] {ev_id} | ERROR: "
                    f"{result.get('error', '')} | "
                    f"{result.get('traceback', '')[:200]}"
                )
            else:
                log.info(f"[{completed}/{total}] {ev_id} | {status}")

            # Progress + checkpoint
            if completed % 100 == 0:
                elapsed = time.time() - t_start
                rate    = (completed - start_idx) / elapsed if elapsed > 0 else 0
                eta     = (total - completed) / rate / 3600.0 if rate > 0 else float("inf")
                log.info(
                    f"Progress {completed}/{total} ({100*completed/total:.1f}%) | "
                    f"samples={len(all_samples):,} | "
                    f"errors={n_errors} | ETA={eta:.1f}h"
                )

            if completed % CHECKPOINT_INTERVAL == 0:
                _save_checkpoint(completed, {"all_samples": all_samples, "n_errors": n_errors})

    # Hard stop checks
    log.info(f"Run complete. Total samples: {len(all_samples):,} | errors: {n_errors}")
    violations = _check_hard_stops(all_samples, total, n_errors, min_samples=min_samples)

    if violations:
        for v in violations:
            log.error(v)
            print(v)
        print("ESCALATION: hard stops triggered. Inspect logs before proceeding.")
        return 1

    # Write output
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / out_fname

    # Filter feature columns if --features was specified
    _BASE_COLS = {"event_id", "ticker", "date", "sample_t_sec", "trade_idx",
                  "mfe_30s", "mae_30s", "return_t20s"}
    if args.features:
        unknown_feats = [f for f in args.features if f not in FEATURE_COLS]
        if unknown_feats:
            log.error(f"--features: unknown columns: {unknown_feats}")
            return 1
        written_feature_cols = list(args.features)
        keep_cols = _BASE_COLS | set(args.features)
        all_samples = [{k: v for k, v in s.items() if k in keep_cols} for s in all_samples]
        log.info(f"Output filtered to {len(args.features)} features + base columns")
    else:
        written_feature_cols = list(FEATURE_COLS)

    _write_parquet_atomic(all_samples, output_path)

    # Summary stats
    n_total   = len(all_samples)
    n_events_ok = len(set(s["event_id"] for s in all_samples))
    mfe_vals = [s["mfe_30s"] for s in all_samples if math.isfinite(s.get("mfe_30s", float("nan")))]
    mfe_mean = float(np.mean(mfe_vals)) if mfe_vals else float("nan")
    mfe_p50  = float(np.median(mfe_vals)) if mfe_vals else float("nan")

    summary = {
        "n_samples":          n_total,
        "n_events_with_data": n_events_ok,
        "n_events_total":     total,
        "n_errors":           n_errors,
        "error_rate":         n_errors / max(total, 1),
        "mfe_30s_mean":       mfe_mean,
        "mfe_30s_median":     mfe_p50,
        "feature_cols":       written_feature_cols,
        "is_screen_run":      is_screen,
        "sample_n":           args.sample,
        "sample_seed":        args.seed if is_screen else None,
    }

    # Null rates (only for the columns actually written to parquet)
    for col in written_feature_cols + ["mfe_30s"]:
        vals = [s[col] for s in all_samples]
        n_null = sum(1 for v in vals if v is None or (isinstance(v, float) and math.isnan(v)))
        summary[f"null_rate_{col}"] = n_null / max(n_total, 1)

    summary_fname = (
        f"opportunity_set_{args.sample}_summary.json" if is_screen
        else "opportunity_set_summary.json"
    )
    summary_path = out_dir / summary_fname
    tmp = summary_path.with_suffix(".tmp.json")
    with open(tmp, "w") as f:
        json.dump(summary, f, indent=2)
    os.replace(str(tmp), str(summary_path))
    log.info(f"Summary written: {summary_path}")

    _cleanup_checkpoints()

    screen_tag = "  [SCREEN RUN]" if is_screen else ""
    print(f"\nPhase L3-0 complete{screen_tag}:")
    print(f"  Samples: {n_total:,}")
    print(f"  Events with data: {n_events_ok} / {total}")
    print(f"  Errors: {n_errors} ({n_errors/max(total,1):.1%})")
    print(f"  MFE_30s mean: {mfe_mean:.4f}  median: {mfe_p50:.4f}")
    print(f"  Output: {output_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
