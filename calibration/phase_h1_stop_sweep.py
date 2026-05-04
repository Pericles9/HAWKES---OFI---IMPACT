"""
Phase H1 -- Spread-Scaled Stop Calibration Sweep

Sweeps gamma x min_stop_pct grid (6x4 = 24 points) on a 500-event
stratified sample from the TRAINING split only.

For each event: single Hawkes replay, 24 entry/exit loops (one per grid
point), precomputed vol_accel_series for efficiency.

Stop formula (per grid point):
    stop_distance_pct = max(min_stop_pct, gamma * spread_pct_at_entry)
    EXIT_1 fires when: (entry_price - current_mid) / entry_price >= stop_distance_pct

spread_pct_at_entry = median quoted spread fraction in 10s window before entry.
Falls back to single most-recent quote if < 3 quotes in window.
Falls back to min_stop_pct if no quote data available.

Escalation criteria:
  - No grid point achieves PF > 1.3 on training split
  - All grid points violate EXIT_1 pct <= 35% constraint
  - spread_pct_at_entry is zero/NaN for > 5% of entries

Selection criteria:
  Maximize PF subject to:
    1. EXIT_1 pct of total exits <= 35%
    2. Total trades within 10% of baseline (stop not filtering entries)

Output:
  config/stop_params.json
  results/phase_h/h1_stop_sweep/stop_sweep_results.json
  results/phase_h/h1_stop_sweep/charts/01_stop_sweep_heatmap.html

Usage:
    python calibration/phase_h1_stop_sweep.py
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import random
import sys
import tempfile
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.schemas.mom_db import FILTERED_DIR, CONFIG_DIR, NS_PER_SECOND, DATA_ROOT
from data.loaders.trades import (
    load_trades, list_events, _et_offset_ns, _session_ns_bounds,
    compute_lambda_ref_per_event, get_prev_close,
)
from data.loaders.quotes import load_quotes
from core.hawkes.engine import hawkes_replay_fixed_beta
from core.hawkes.forgetting import fit_hawkes_forgetting, fit_online, HawkesParams
from core.ofi.trade_ofi import compute_trade_ofi
from core.events.event_anchor import EventAnchor
from core.events.participation_gate import ParticipationGate, GateState
from core.features.volume_acceleration import compute_vol_accel_series
from core.filters.setup_filter import run_setup_filter

# ── Grid definition ──────────────────────────────────────────────────────
GRID_GAMMA = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
GRID_MIN_STOP_PCT = [0.003, 0.005, 0.0075, 0.010]
GRID = [(g, m) for g in GRID_GAMMA for m in GRID_MIN_STOP_PCT]  # 24 points

# ── Constants ────────────────────────────────────────────────────────────
N_TRAIN_SAMPLE = 500
TRAIN_SAMPLE_SEED = 42

PHASE_NAME = "phase_h1_stop_sweep"
OUT_DIR = ROOT / "results" / "phase_h" / "h1_stop_sweep"
CHARTS_DIR = OUT_DIR / "charts"
CONFIG_STOP_PATH = CONFIG_DIR / "stop_params.json"
RESULTS_PATH = OUT_DIR / "stop_sweep_results.json"

# Backtest parameters (unchanged from Phase F v2.2 baseline)
DEFAULT_MAX_HOLD_SEC = 90.0
DEFAULT_GATE3_K = 0.25
DEFAULT_P_EXIT3 = 0.70
DEFAULT_EXIT2_THRESHOLD = 1.2
DEFAULT_EXIT2_FLOOR_SEC = 5.0   # keep baseline for H1 sweep isolation
DEFAULT_OFI_NORM_THRESHOLD = 0.0

EPG_K = 5
EPG_TAU = 300.0
EPG_P = 0.65
EPG_WARMUP = 300.0

COLD_START_SIZE = 1000
REFIT_INTERVAL = 50
REFIT_WINDOW = 10000
BETA_FIXED = 0.1
RHO_DEFAULT = 0.99

# Escalation
MAX_NULL_SPREAD_RATE = 0.05     # > 5% spread null -> escalate
EXIT1_PCT_MAX = 0.35            # EXIT_1 must be <= 35% of exits
TRADE_COUNT_TOLERANCE = 0.10    # total trades must be within 10% of baseline
MIN_PF_THRESHOLD = 1.3          # at least one grid point must exceed this


# ── Helper functions ──────────────────────────────────────────────────────

def _compute_spread_pct_window(
    entry_ts_ns: int,
    quote_ts: np.ndarray,
    bid_prices: np.ndarray,
    ask_prices: np.ndarray,
    window_sec: float = 10.0,
) -> float | None:
    """Median spread fraction in 10s window before entry.

    Returns None if no quotes available (caller should use min_stop_pct).
    Falls back to single most-recent quote when fewer than 3 in window.
    """
    window_start_ns = entry_ts_ns - int(window_sec * NS_PER_SECOND)
    lo = int(np.searchsorted(quote_ts, window_start_ns, side="left"))
    hi = int(np.searchsorted(quote_ts, entry_ts_ns, side="right"))

    if hi <= 0:
        return None

    if hi - lo < 3:
        # Use single most-recent quote
        j = min(hi, len(quote_ts)) - 1
        j = max(j, 0)
        b = float(bid_prices[j])
        a = float(ask_prices[j])
        mid = (b + a) / 2.0
        if mid <= 0:
            return None
        sp = (a - b) / mid
        return sp if sp > 0 else None

    b = bid_prices[lo:hi]
    a = ask_prices[lo:hi]
    mids = (b + a) / 2.0
    spreads = a - b
    valid_mask = (mids > 0) & (spreads > 0)
    if not valid_mask.any():
        return None
    return float(np.median(spreads[valid_mask] / mids[valid_mask]))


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


def _find_mid_at_time(ts_ns, quote_ts, bid, ask):
    j = int(np.searchsorted(quote_ts, ts_ns, side="right")) - 1
    j = max(j, 0)
    return (bid[j] + ask[j]) / 2.0, ask[j] - bid[j]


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


def _hawkes_replay(t_sec, sides, rho, lambda_ref, init_params, rho_E,
                   lam_buy_out, lam_sell_out, E_out, Edot_out, n_base_out,
                   cold_start_size=COLD_START_SIZE, refit_interval=REFIT_INTERVAL,
                   window_size=REFIT_WINDOW, beta_fixed=BETA_FIXED):
    """Online Hawkes replay with refitting. Returns cold_start_params or None."""
    N = len(t_sec)
    if N == 0:
        return None

    cold_end = min(cold_start_size, N)
    if cold_end < 100:
        hawkes_replay_fixed_beta(
            t_sec, sides,
            init_params["alpha_buy_self"], 0.0,
            init_params["alpha_sell_self"], 0.0,
            init_params["mu_buy"], init_params["mu_sell"],
            init_params["beta"], rho_E,
            lam_buy_out, lam_sell_out, E_out, Edot_out,
        )
        _nb = (init_params["alpha_buy_self"] + init_params["alpha_sell_self"]) / beta_fixed
        n_base_out[:] = _nb
        return None

    init_arr = np.array([
        init_params["alpha_buy_self"], init_params["alpha_sell_self"],
        init_params["mu_buy"], init_params["mu_sell"],
    ])
    params = fit_hawkes_forgetting(
        t_sec=t_sec[:cold_end], sides=sides[:cold_end],
        rho=rho, lambda_ref=lambda_ref,
        T=float(t_sec[cold_end - 1]),
        init_params=init_arr, n_restarts=5, beta_fixed=beta_fixed,
    )
    cold_start_params = params

    refit_points = list(range(cold_end + refit_interval, N + 1, refit_interval))
    if refit_points and refit_points[-1] < N:
        refit_points.append(N)
    elif not refit_points and N > cold_end:
        refit_points = [N]

    chunk_starts = [0, cold_end] + refit_points[:-1] if refit_points else [0, cold_end]
    chunk_ends = [cold_end] + refit_points if refit_points else [cold_end]
    if not refit_points:
        chunk_starts = [0]
        chunk_ends = [N]

    R_buy = R_sell = 0.0
    E_prev = 1.0
    Edot_ema = 0.0

    for chunk_idx in range(len(chunk_ends)):
        c_start = chunk_starts[chunk_idx]
        c_end = chunk_ends[chunk_idx]

        if chunk_idx > 0:
            w_start = max(0, c_end - window_size)
            params = fit_online(
                t_sec=t_sec[w_start:c_end], sides=sides[w_start:c_end],
                rho=rho, lambda_ref=lambda_ref, prev_params=params,
                T=float(t_sec[c_end - 1]), n_restarts=1, beta_fixed=beta_fixed,
            )

        mu_total = max(params.mu_buy + params.mu_sell, 1e-10)
        chunk_n_base = (params.alpha_buy_self + params.alpha_sell_self) / params.beta

        for i in range(c_start, c_end):
            n_base_out[i] = chunk_n_base
            if i == 0:
                lam_b = params.mu_buy
                lam_s = params.mu_sell
                lam_total = max(lam_b, 0.0) + max(lam_s, 0.0)
                E_val = lam_total / mu_total
                lam_buy_out[0] = max(lam_b, 0.0)
                lam_sell_out[0] = max(lam_s, 0.0)
                E_out[0] = E_val
                Edot_out[0] = 0.0
                R_buy = 1.0 if sides[0] == 1 else 0.0
                R_sell = 0.0 if sides[0] == 1 else 1.0
                E_prev = E_val
            else:
                dt = t_sec[i] - t_sec[i - 1]
                if dt > 0:
                    decay = np.exp(-params.beta * dt)
                    R_buy *= decay
                    R_sell *= decay
                lam_b = max(params.mu_buy + params.alpha_buy_self * R_buy, 0.0)
                lam_s = max(params.mu_sell + params.alpha_sell_self * R_sell, 0.0)
                lam_total = lam_b + lam_s
                E_val = lam_total / mu_total
                dt_capped = max(min(dt, 1.0), 1e-12)
                raw_slope = (E_val - E_prev) / dt_capped
                Edot_ema = rho_E * Edot_ema + (1.0 - rho_E) * raw_slope
                lam_buy_out[i] = lam_b
                lam_sell_out[i] = lam_s
                E_out[i] = E_val
                Edot_out[i] = Edot_ema
                if sides[i] == 1:
                    R_buy += 1.0
                else:
                    R_sell += 1.0
                E_prev = E_val

    return cold_start_params


# ── Per-grid entry/exit loop ──────────────────────────────────────────────

def _entry_exit_loop(
    td, qd, epg_states, mid_arr, spread_arr, E_out,
    lam_buy_out, lam_sell_out, Edot_out, n_base_out,
    delta_mid_5s, ofi_norms, vol_accel_arr,
    e_peak_since_tevent, t_event_ts_sec,
    base_result, gamma, min_stop_pct,
    gate3_k, ofi_norm_threshold,
    exit2_threshold, exit2_floor_sec, max_hold_sec, p_exit3,
):
    """Run full entry/exit loop for one (gamma, min_stop_pct) grid point."""
    N = td.n_trades
    all_trades = []
    search_from = 0

    while search_from < N:
        # ── Find entry ──
        entry_idx = None
        for i in range(search_from, N):
            if epg_states[i] != GateState.PASS:
                continue
            if np.isnan(delta_mid_5s[i]):
                continue
            s = spread_arr[i]
            if s <= 0:
                continue
            if abs(delta_mid_5s[i]) <= gate3_k * s:
                continue
            if delta_mid_5s[i] <= 0:
                continue
            if ofi_norms[i] <= ofi_norm_threshold:
                continue
            entry_idx = i
            break

        if entry_idx is None:
            break

        entry_mid = mid_arr[entry_idx]
        entry_t_sec = td.t_sec[entry_idx]
        entry_price = float(td.prices[entry_idx + 1]) if entry_idx + 1 < N else float(td.prices[entry_idx])

        # Compute spread_pct_at_entry from 10s quote window
        sp_pct = _compute_spread_pct_window(
            int(td.timestamps[entry_idx]),
            qd.timestamps, qd.bid_prices, qd.ask_prices,
        )
        if sp_pct is None or sp_pct <= 0:
            stop_distance_pct = min_stop_pct
            spread_null = True
        else:
            stop_distance_pct = max(min_stop_pct, gamma * sp_pct)
            spread_null = False

        e_peak_entry = E_out[entry_idx]
        trade_max_mid = entry_mid
        trade_min_mid = entry_mid
        exit_idx = None
        exit_type = None
        exit_4_mid = exit_4_spread = 0.0

        for i in range(entry_idx + 1, N):
            t_since_entry = td.t_sec[i] - entry_t_sec

            if mid_arr[i] > trade_max_mid:
                trade_max_mid = mid_arr[i]
            if mid_arr[i] < trade_min_mid:
                trade_min_mid = mid_arr[i]
            if E_out[i] > e_peak_entry:
                e_peak_entry = E_out[i]

            # EXIT 4: time stop (unconditional, first)
            if t_since_entry >= max_hold_sec:
                exit_idx = i
                exit_type = "EXIT_4"
                exit_4_ts_ns = td.timestamps[entry_idx] + int(max_hold_sec * NS_PER_SECOND)
                exit_4_mid, exit_4_spread = _find_mid_at_time(
                    exit_4_ts_ns, qd.timestamps, qd.bid_prices, qd.ask_prices
                )
                break

            # EXIT 1: spread-scaled stop (new formula)
            adverse_pct = (entry_price - mid_arr[i]) / entry_price
            if adverse_pct >= stop_distance_pct:
                exit_idx = i
                exit_type = "EXIT_1"
                break

            # EXIT 2: E decayed (with floor)
            if E_out[i] < exit2_threshold and t_since_entry > exit2_floor_sec:
                exit_idx = i
                exit_type = "EXIT_2"
                break

            # EXIT 3: vol decel + E below p_exit3 fraction
            if t_since_entry >= 10.0:
                va = vol_accel_arr[i]
                if not np.isnan(va) and va < 0 and E_out[i] < p_exit3 * e_peak_entry:
                    exit_idx = i
                    exit_type = "EXIT_3"
                    break

        if exit_idx is None:
            exit_idx = N - 1
            exit_type = "END_OF_DATA"

        if exit_type == "EXIT_4":
            exit_mid = exit_4_mid
            exit_t_sec = entry_t_sec + max_hold_sec
            if exit_4_mid > trade_max_mid:
                trade_max_mid = exit_4_mid
            if exit_4_mid < trade_min_mid:
                trade_min_mid = exit_4_mid
            exit_price = float(exit_4_mid)
        else:
            exit_mid = mid_arr[exit_idx]
            exit_t_sec = td.t_sec[exit_idx]
            exit_price = float(td.prices[exit_idx + 1]) if exit_idx + 1 < N else float(td.prices[exit_idx])

        pnl_pct = (exit_price - entry_price) / entry_price * 100
        hold_time_sec = exit_t_sec - entry_t_sec
        mfe_pct = (trade_max_mid - entry_mid) / entry_mid * 100
        mae_pct = (trade_min_mid - entry_mid) / entry_mid * 100

        all_trades.append({
            **base_result,
            "status": "trade",
            "exit_type": exit_type,
            "pnl_pct": round(float(pnl_pct), 2),
            "mfe_pct": round(float(mfe_pct), 4),
            "mae_pct": round(float(mae_pct), 4),
            "hold_time_sec": float(hold_time_sec),
            "spread_pct_at_entry": round(float(sp_pct), 6) if not spread_null else None,
            "stop_distance_pct": round(float(stop_distance_pct), 6),
            "spread_null": spread_null,
        })
        search_from = exit_idx + 1

    return all_trades


# ── Event worker ────────────────────────────────────────────────────────

def _process_event_sweep(args: dict) -> dict:
    """Process one event for all 24 grid points (single Hawkes replay).

    Returns dict: {(gamma, min_stop_pct): [trade_dicts]}
    """
    ticker = args["ticker"]
    date = args["date"]
    mom_pct = args["mom_pct"]
    fp = args["hawkes_params"]
    rho = args.get("rho", RHO_DEFAULT)
    rho_E = args.get("rho_E", RHO_DEFAULT)
    q_bar_cfg = args["q_bar_cfg"]
    gate3_k = args.get("gate3_k", DEFAULT_GATE3_K)
    ofi_norm_threshold = args.get("ofi_norm_threshold", DEFAULT_OFI_NORM_THRESHOLD)
    exit2_threshold = args.get("exit2_threshold", DEFAULT_EXIT2_THRESHOLD)
    max_hold_sec = args.get("max_hold_sec", DEFAULT_MAX_HOLD_SEC)
    p_exit3 = args.get("p_exit3", DEFAULT_P_EXIT3)
    exit2_floor_sec = args.get("exit2_floor_sec", DEFAULT_EXIT2_FLOOR_SEC)
    use_setup_filter = args.get("use_setup_filter", True)

    base_result = {"ticker": ticker, "date": date, "event_idx": args["event_idx"]}
    empty = {gp: [] for gp in GRID}

    try:
        td = load_trades(ticker, date, mom_pct)
        if td is None or td.n_trades < 30:
            return empty

        qd = load_quotes(ticker, date, mom_pct)
        if qd is None or qd.n_quotes < 10:
            return empty

        if use_setup_filter:
            start_ns, end_ns = _session_ns_bounds(date)
            sf_result = run_setup_filter(
                timestamps=td.timestamps, prices=td.prices, sizes=td.sizes,
                session_start_ns=start_ns, session_end_ns=end_ns,
            )
            if not sf_result.passes:
                return empty

        N = td.n_trades
        tier = args.get("tier", "wide")
        tier_qbar = q_bar_cfg.get(tier, {}).get("median", 250.0)
        ofi_result = compute_trade_ofi(
            trade_timestamps=td.timestamps, trade_prices=td.prices,
            trade_sizes=td.sizes.astype(np.float64),
            quote_timestamps=qd.timestamps, quote_bid_prices=qd.bid_prices,
            quote_ask_prices=qd.ask_prices,
            quote_bid_sizes=qd.bid_sizes.astype(np.float64),
            quote_ask_sizes=qd.ask_sizes.astype(np.float64),
            window_sec=10.0, q_bar_fallback=tier_qbar,
        )
        sides = ofi_result.sides

        global_lambda_ref = fp["mu_buy"] + fp["mu_sell"]
        per_event_lref = compute_lambda_ref_per_event(ticker, date)
        lambda_ref = per_event_lref if not math.isnan(per_event_lref) and per_event_lref > 0 else global_lambda_ref

        lam_buy_out = np.zeros(N)
        lam_sell_out = np.zeros(N)
        E_out = np.zeros(N)
        Edot_out = np.zeros(N)
        n_base_out = np.zeros(N)

        cold_start_params = _hawkes_replay(
            t_sec=td.t_sec, sides=sides, rho=rho, lambda_ref=lambda_ref,
            init_params=fp, rho_E=rho_E,
            lam_buy_out=lam_buy_out, lam_sell_out=lam_sell_out,
            E_out=E_out, Edot_out=Edot_out, n_base_out=n_base_out,
        )

        lambda_hat = lam_buy_out + lam_sell_out

        global_lambda_ref_epg = fp["mu_buy"] + fp["mu_sell"]
        anchor = EventAnchor(lambda_ref=global_lambda_ref_epg, k_multiplier=EPG_K)
        if cold_start_params is not None:
            lambda_ref_epg = cold_start_params.mu_buy + cold_start_params.mu_sell
            if lambda_ref_epg > 0:
                anchor.set_lambda_ref(lambda_ref_epg)

        gate = ParticipationGate(
            half_life_seconds=EPG_TAU,
            peak_threshold_p=EPG_P,
            warmup_seconds=EPG_WARMUP,
        )
        epg_states = []
        t_event_fired = False
        t_event_ts_sec = None
        t_event_trade_idx = None

        for i in range(N):
            t_ev = anchor.update(lambda_hat[i], td.t_sec[i])
            if t_ev is not None and not t_event_fired:
                gate.activate(t_ev)
                t_event_fired = True
                t_event_ts_sec = td.t_sec[i]
                t_event_trade_idx = i
            dv = float(td.prices[i]) * float(td.sizes[i])
            gs = gate.update(dv, td.t_sec[i])
            epg_states.append(gs)

        if not t_event_fired:
            return empty

        # E_peak since T_event
        e_peak_since_tevent = np.full(N, np.nan)
        if t_event_trade_idx is not None:
            running_max = 0.0
            for i in range(t_event_trade_idx, N):
                if E_out[i] > running_max:
                    running_max = E_out[i]
                e_peak_since_tevent[i] = running_max

        mid_arr, spread_arr = _find_mid_at_trades(
            td.timestamps, qd.timestamps, qd.bid_prices, qd.ask_prices
        )
        delta_mid_5s = _compute_delta_mid(td.t_sec, mid_arr, 5.0)

        # Precompute vol_accel series for all ticks (shared across all 24 loops)
        vol_accel_arr = compute_vol_accel_series(
            td.timestamps, td.sizes.astype(np.float64), window_sec=5, min_trades=10
        )

        # Run 24 entry/exit loops
        results = {}
        for (gamma, min_stop_pct) in GRID:
            trades = _entry_exit_loop(
                td=td, qd=qd, epg_states=epg_states,
                mid_arr=mid_arr, spread_arr=spread_arr,
                E_out=E_out, lam_buy_out=lam_buy_out, lam_sell_out=lam_sell_out,
                Edot_out=Edot_out, n_base_out=n_base_out,
                delta_mid_5s=delta_mid_5s, ofi_norms=ofi_result.ofi_norm,
                vol_accel_arr=vol_accel_arr,
                e_peak_since_tevent=e_peak_since_tevent,
                t_event_ts_sec=t_event_ts_sec,
                base_result=base_result,
                gamma=gamma, min_stop_pct=min_stop_pct,
                gate3_k=gate3_k, ofi_norm_threshold=ofi_norm_threshold,
                exit2_threshold=exit2_threshold,
                exit2_floor_sec=exit2_floor_sec,
                max_hold_sec=max_hold_sec, p_exit3=p_exit3,
            )
            results[(gamma, min_stop_pct)] = trades

        return results

    except Exception as e:
        tb_str = traceback.format_exc()
        print(f"  ERROR {ticker} {date}: {e}\n{tb_str[:300]}")
        return empty


# ── Metrics computation ─────────────────────────────────────────────────

def compute_grid_metrics(trades: list[dict]) -> dict:
    if not trades:
        return {"n_trades": 0, "profit_factor": 0.0, "win_rate": 0.0,
                "exit1_pct": 0.0, "mean_mae_pct": 0.0, "mean_exit1_pnl": 0.0}

    pnl = np.array([t["pnl_pct"] for t in trades])
    wins = pnl > 0
    losses = pnl < 0
    win_sum = float(np.sum(pnl[wins])) if wins.any() else 0.0
    loss_sum = float(np.abs(np.sum(pnl[losses]))) if losses.any() else 1e-10
    pf = win_sum / loss_sum

    exit_types = [t["exit_type"] for t in trades]
    n_exit1 = sum(1 for et in exit_types if et == "EXIT_1")
    exit1_pct = n_exit1 / len(trades)

    exit1_pnls = [t["pnl_pct"] for t in trades if t["exit_type"] == "EXIT_1"]
    mean_exit1_pnl = float(np.mean(exit1_pnls)) if exit1_pnls else 0.0

    mae_vals = [t["mae_pct"] for t in trades]
    mean_mae = float(np.mean(mae_vals))

    # Spread null rate
    n_null = sum(1 for t in trades if t.get("spread_null", False))
    spread_null_rate = n_null / len(trades)

    return {
        "n_trades": len(trades),
        "profit_factor": round(pf, 4),
        "win_rate": round(float(np.mean(wins)) * 100, 1),
        "exit1_pct": round(exit1_pct, 4),
        "mean_mae_pct": round(mean_mae, 4),
        "mean_exit1_pnl": round(mean_exit1_pnl, 4),
        "spread_null_rate": round(spread_null_rate, 4),
    }


# ── Selection ───────────────────────────────────────────────────────────

def select_best_params(grid_metrics: dict, baseline_n_trades: int) -> tuple | None:
    """Apply selection criteria. Returns (gamma, min_stop_pct) or None."""
    min_trade_bound = baseline_n_trades * (1.0 - TRADE_COUNT_TOLERANCE)
    max_trade_bound = baseline_n_trades * (1.0 + TRADE_COUNT_TOLERANCE)

    candidates = []
    for gp, m in grid_metrics.items():
        if m["n_trades"] == 0:
            continue
        if m["exit1_pct"] > EXIT1_PCT_MAX:
            continue
        if not (min_trade_bound <= m["n_trades"] <= max_trade_bound):
            continue
        candidates.append((gp, m["profit_factor"]))

    if not candidates:
        return None

    # Select highest PF among candidates
    candidates.sort(key=lambda x: -x[1])
    return candidates[0][0]


# ── Main ────────────────────────────────────────────────────────────────

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Phase H1 -- Spread-Scaled Stop Calibration Sweep")
    print(f"  Grid: {len(GRID)} points ({len(GRID_GAMMA)} gamma x {len(GRID_MIN_STOP_PCT)} min_stop_pct)")

    # ── Load configs ──
    holdout_path = CONFIG_DIR / "holdout_boundary.json"
    with open(holdout_path) as f:
        boundary = json.load(f)

    hawkes_path = CONFIG_DIR / "hawkes_params.json"
    with open(hawkes_path) as f:
        hawkes_median = json.load(f)

    qbar_path = CONFIG_DIR / "q_bar_tiers.json"
    with open(qbar_path) as f:
        q_bar_cfg = json.load(f)

    gate3_path = CONFIG_DIR / "price_impact_bridge_params.json"
    with open(gate3_path) as f:
        gate3_cfg = json.load(f)
    exit2_threshold = gate3_cfg.get("exit2_threshold", DEFAULT_EXIT2_THRESHOLD)

    ofi_gate_path = CONFIG_DIR / "ofi_gate_params.json"
    if ofi_gate_path.exists():
        with open(ofi_gate_path) as f:
            ofi_gate_cfg = json.load(f)
        ofi_norm_threshold = ofi_gate_cfg.get("ofi_norm_threshold", DEFAULT_OFI_NORM_THRESHOLD)
    else:
        ofi_norm_threshold = DEFAULT_OFI_NORM_THRESHOLD

    # Per-event Hawkes params (training split)
    phase_a_path = ROOT / "results" / "phase_a" / "production_fit_results.json"
    per_event_params = {}
    if phase_a_path.exists():
        with open(phase_a_path) as f:
            phase_a_results = json.load(f)
        for r in phase_a_results:
            if r.get("status") == "success" and "final_params" in r:
                per_event_params[(r["ticker"], r["date"])] = r["final_params"]

    val_start = boundary["val_split_start_date"]

    # ── Load training events ──
    all_events = list_events(min_mom=50.0, require_date=True)
    train_events = [e for e in all_events if e["date"] < val_start]
    print(f"  Training events available: {len(train_events)}")

    # Stratified sample
    rng = random.Random(TRAIN_SAMPLE_SEED)
    by_year: dict[str, list] = {}
    for e in train_events:
        y = e["date"][:4]
        by_year.setdefault(y, []).append(e)

    n_sample = min(N_TRAIN_SAMPLE, len(train_events))
    total = sum(len(v) for v in by_year.values())
    alloc = {y: int(n_sample * len(evs) / total) for y, evs in by_year.items()}
    remainder = n_sample - sum(alloc.values())
    for y in sorted(by_year, key=lambda y: len(by_year[y]), reverse=True):
        if remainder <= 0:
            break
        alloc[y] += 1
        remainder -= 1

    sampled = []
    for y in sorted(by_year):
        n_y = min(alloc[y], len(by_year[y]))
        sampled.extend(rng.sample(by_year[y], n_y))
    sampled = sorted(sampled, key=lambda e: (e["date"], e["ticker"]))
    print(f"  Training sample: {len(sampled)} events (seed={TRAIN_SAMPLE_SEED})")

    # ── Build work items ──
    work_items = []
    for i, ev in enumerate(sampled):
        key = (ev["ticker"], ev["date"])
        fp = per_event_params.get(key, hawkes_median)
        work_items.append({
            "ticker": ev["ticker"],
            "date": ev["date"],
            "mom_pct": ev["mom_pct"],
            "event_idx": i,
            "hawkes_params": fp,
            "rho": hawkes_median.get("rho", RHO_DEFAULT),
            "rho_E": hawkes_median.get("rho", RHO_DEFAULT),
            "q_bar_cfg": q_bar_cfg,
            "gate3_k": DEFAULT_GATE3_K,
            "ofi_norm_threshold": ofi_norm_threshold,
            "exit2_threshold": exit2_threshold,
            "exit2_floor_sec": DEFAULT_EXIT2_FLOOR_SEC,
            "max_hold_sec": DEFAULT_MAX_HOLD_SEC,
            "p_exit3": DEFAULT_P_EXIT3,
            "use_setup_filter": True,
        })

    # ── Run sweep in parallel ──
    print(f"\nRunning sweep on {len(work_items)} events...")
    t0 = time.time()
    # Accumulate per-grid-point trades
    grid_all_trades: dict[tuple, list] = {gp: [] for gp in GRID}
    events_done = 0
    n_workers = min(8, os.cpu_count() or 4)

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(_process_event_sweep, item): item for item in work_items}
        for future in as_completed(futures):
            try:
                result = future.result()
                for gp in GRID:
                    grid_all_trades[gp].extend(result.get(gp, []))
            except Exception as e:
                item = futures[future]
                print(f"  Worker exception {item['ticker']} {item['date']}: {e}")
            events_done += 1
            if events_done % 50 == 0:
                elapsed = time.time() - t0
                rate = events_done / elapsed if elapsed > 0 else 0
                print(f"  Progress: {events_done}/{len(work_items)} ({rate:.1f}/s)")

    elapsed = time.time() - t0
    print(f"\nSweep complete: {events_done} events in {elapsed:.1f}s")

    # ── Compute metrics per grid point ──
    grid_metrics = {}
    print("\nGrid point metrics:")
    print(f"  {'gamma':>6}  {'min_stop%':>9}  {'n_trades':>8}  {'PF':>6}  {'WIN%':>6}  {'EXIT1%':>7}  {'null_sp%':>8}")
    for (gamma, min_stop_pct) in GRID:
        gp = (gamma, min_stop_pct)
        m = compute_grid_metrics(grid_all_trades[gp])
        grid_metrics[gp] = m
        print(f"  {gamma:>6.2f}  {min_stop_pct*100:>8.3f}%  {m['n_trades']:>8}  "
              f"{m['profit_factor']:>6.4f}  {m['win_rate']:>6.1f}%  "
              f"{m['exit1_pct']*100:>7.1f}%  {m['spread_null_rate']*100:>7.1f}%")

    # ── Escalation checks ──
    baseline_n = sum(len(grid_all_trades[GRID[0]]) for _ in [None])  # grid[0] as reference
    # Use the (gamma=1.0, min_stop_pct=0.005) point as pseudo-baseline for trade count
    baseline_gp = (1.0, 0.005)
    baseline_n = grid_metrics[baseline_gp]["n_trades"] if baseline_gp in grid_metrics else max(
        m["n_trades"] for m in grid_metrics.values()
    )

    max_pf = max(m["profit_factor"] for m in grid_metrics.values())
    all_violate_exit1 = all(
        m["exit1_pct"] > EXIT1_PCT_MAX for m in grid_metrics.values() if m["n_trades"] > 0
    )
    # Spread null check across all grid points (same spread data, use any)
    first_gp_trades = grid_all_trades[GRID[0]]
    null_spread_rate = sum(1 for t in first_gp_trades if t.get("spread_null", False)) / max(len(first_gp_trades), 1)

    escalate = False
    if max_pf < MIN_PF_THRESHOLD:
        print(f"\n  ESCALATE: No grid point achieves PF > {MIN_PF_THRESHOLD}. Max PF = {max_pf:.4f}.")
        escalate = True
    if all_violate_exit1:
        print(f"\n  ESCALATE: All grid points violate EXIT_1 pct <= {EXIT1_PCT_MAX*100:.0f}% constraint.")
        escalate = True
    if null_spread_rate > MAX_NULL_SPREAD_RATE:
        print(f"\n  ESCALATE: spread_pct_at_entry null rate = {null_spread_rate*100:.1f}% > "
              f"{MAX_NULL_SPREAD_RATE*100:.0f}%.")
        escalate = True

    # ── Select best params ──
    best_gp = select_best_params(grid_metrics, baseline_n) if not escalate else None

    if best_gp is not None:
        best_gamma, best_min_stop = best_gp
        print(f"\nSelected: gamma={best_gamma}, min_stop_pct={best_min_stop}")
        print(f"  PF={grid_metrics[best_gp]['profit_factor']:.4f}, "
              f"n_trades={grid_metrics[best_gp]['n_trades']}, "
              f"EXIT_1%={grid_metrics[best_gp]['exit1_pct']*100:.1f}%")
    else:
        print("\nNo selection made (escalation or no qualifying grid point).")
        best_gamma = None
        best_min_stop = None

    # ── Save results ──
    results_dict = {
        "calibration_date": time.strftime("%Y-%m-%d"),
        "n_events": len(work_items),
        "n_events_done": events_done,
        "grid": [
            {
                "gamma": gp[0],
                "min_stop_pct": gp[1],
                **grid_metrics[gp],
            }
            for gp in GRID
        ],
        "selected": {
            "gamma": best_gamma,
            "min_stop_pct": best_min_stop,
        } if best_gp else None,
        "escalation": escalate,
        "null_spread_rate": round(null_spread_rate, 4),
    }

    results_path = OUT_DIR / "stop_sweep_results.json"
    with open(results_path, "w") as f:
        json.dump(results_dict, f, indent=2)
    print(f"\nSaved: {results_path}")

    # ── Write stop_params.json ──
    if best_gp and not escalate:
        stop_params = {
            "stop_type": "spread_scaled_pct",
            "gamma": best_gamma,
            "min_stop_pct": best_min_stop,
            "calibration_split": "train",
            "calibration_date": time.strftime("%Y-%m-%d"),
            "training_sample_n": len(work_items),
        }
        with open(CONFIG_STOP_PATH, "w") as f:
            json.dump(stop_params, f, indent=2)
        print(f"Written: {CONFIG_STOP_PATH}")
    else:
        print("Stop params not written (escalation or no qualifying point).")

    # ── Plotly heatmap ──
    _make_heatmap(grid_metrics, best_gp)


def _make_heatmap(grid_metrics: dict, best_gp: tuple | None):
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("  plotly not available, skipping chart")
        return

    # Build z matrix: rows=gamma, cols=min_stop_pct
    z = []
    text = []
    for gamma in GRID_GAMMA:
        row_z = []
        row_text = []
        for msp in GRID_MIN_STOP_PCT:
            gp = (gamma, msp)
            m = grid_metrics.get(gp, {})
            pf = m.get("profit_factor", 0.0)
            n = m.get("n_trades", 0)
            e1 = m.get("exit1_pct", 0.0) * 100
            row_z.append(pf)
            row_text.append(
                f"gamma={gamma}, min_stop={msp*100:.2f}%<br>"
                f"PF={pf:.4f}<br>n={n}<br>EXIT_1={e1:.1f}%"
            )
        z.append(row_z)
        text.append(row_text)

    x_labels = [f"{m*100:.2f}%" for m in GRID_MIN_STOP_PCT]
    y_labels = [str(g) for g in GRID_GAMMA]

    fig = go.Figure(go.Heatmap(
        z=z, x=x_labels, y=y_labels,
        colorscale="RdYlGn", zmid=1.3,
        text=[[f"{v:.4f}" for v in row] for row in z],
        texttemplate="%{text}",
        hovertext=text, hovertemplate="%{hovertext}<extra></extra>",
    ))

    # Mark selected point
    if best_gp:
        best_gamma, best_msp = best_gp
        fig.add_trace(go.Scatter(
            x=[f"{best_msp*100:.2f}%"],
            y=[str(best_gamma)],
            mode="markers",
            marker=dict(symbol="star", size=20, color="white", line=dict(color="black", width=2)),
            name="Selected",
            showlegend=True,
        ))

    fig.update_layout(
        title="H1 Stop Sweep — PF across gamma x min_stop_pct (Training Split)",
        xaxis_title="min_stop_pct",
        yaxis_title="gamma",
        template="plotly_white",
        height=500,
    )

    out_path = CHARTS_DIR / "01_stop_sweep_heatmap.html"
    fig.write_html(str(out_path), include_plotlyjs=True, full_html=True)
    print(f"  Chart: {out_path} ({out_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
