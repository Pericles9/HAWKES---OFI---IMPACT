#!/usr/bin/env python3
"""
Phase E — Backtest Runner
=========================
Wires all calibrated modules together: Setup Filter → EPG → Gate 3 → Entry → Exits.

For each event in the target split:
  1. Load trades + quotes
  2. Run setup filter
  3. Classify sides, run Hawkes replay
  4. Run EPG (T_event detection + dollar volume gate)
  5. Find entry: first trade after EPG PASS where Gate 3 fires
  6. Simulate exits: EXIT 4 (90s), EXIT 1 (hard stop), EXIT 3 (vol_accel)
  7. Compute PnL with spread-based slippage

Direction: LONG for all events (scanner requires >50% momentum).

Writes to: results/phase_e/
Reads from: specified split only (default: test)
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import tempfile
import time
import traceback as tb_module
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.schemas.mom_db import FILTERED_DIR, CONFIG_DIR, NS_PER_SECOND, DATA_ROOT
from data.loaders.trades import (
    load_trades, list_events, _et_offset_ns, _session_ns_bounds,
    compute_lambda_ref_per_event, get_prev_close,
)
from data.loaders.quotes import load_quotes
from core.hawkes.engine import hawkes_replay_fixed_beta
from core.hawkes.forgetting import fit_hawkes_forgetting, fit_online, HawkesParams
from core.ofi.trade_ofi import compute_trade_ofi, compute_post_entry_ofi_norm
from core.events.event_anchor import EventAnchor
from core.events.participation_gate import ParticipationGate, GateState
from core.features.volume_acceleration import compute_vol_accel
from core.filters.setup_filter import run_setup_filter
from core.sizing.position_sizer import PositionSizer

# ── Constants ──────────────────────────────────────────────────────────

PHASE_NAME = "phase_e_backtest"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "phase_e_v6"
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LN2 = math.log(2)

# Default parameters (overridable via config)
DEFAULT_EXIT1_STOP_BPS = 75.0     # hard stop: 75 bps adverse move
DEFAULT_MAX_HOLD_SEC = 90.0       # EXIT 4: 90 second time stop
DEFAULT_GATE3_K = 0.25            # burst magnitude multiplier
DEFAULT_GATE3_V_MIN = 0.0         # minimum dollar volume (disabled)
DEFAULT_P_EXIT3 = 0.70            # EXIT 3 E fraction (degenerate with K=1)
DEFAULT_EXIT2_THRESHOLD = 1.2     # EXIT 2: E decayed to near-equilibrium (~1/(1-n_base))
DEFAULT_OFI_NORM_THRESHOLD = 0.0  # OFI directional gate (calibrated in phase_e_ofi_gate)

# EPG parameters
EPG_K = 5
EPG_TAU = 300.0
EPG_P = 0.65
EPG_WARMUP = 300.0

# Session filter constants — seconds from 4:00 AM ET session start
RTH_START_SEC = 19800.0   # 9:30 AM ET = 5.5h from 4AM
RTH_END_SEC   = 43200.0   # 4:00 PM ET = 12h from 4AM

# Online refit parameters
REFIT_INTERVAL = 50       # refit every N trades
COLD_START_SIZE = 1000    # initial cold-start window
REFIT_WINDOW = 10000      # sliding window for refit MLE
BETA_FIXED = 0.1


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

def assert_split_valid(event_dates: list[str], split: str, boundary: dict) -> None:
    """Assert events are in the requested split."""
    test_start = boundary["test_split_start_date"]
    val_start = boundary["val_split_start_date"]

    if split == "train":
        violations = [d for d in event_dates if d >= val_start]
    elif split == "val":
        violations = [d for d in event_dates if d < val_start or d >= test_start]
    elif split == "test":
        violations = [d for d in event_dates if d < test_start]
    elif split == "trainval":
        violations = [d for d in event_dates if d >= test_start]
    else:
        violations = []

    if violations and split != "all":
        raise ValueError(
            f"SPLIT VIOLATION: {len(violations)} events outside {split} split. "
            f"First: {violations[0]}"
        )


# ── Utilities ──────────────────────────────────────────────────────────

def write_json_atomic(data, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=output_path.parent, suffix=".tmp", delete=False,
    ) as f:
        json.dump(data, f, indent=2, default=_json_default)
        tmp_path = Path(f.name)
    os.replace(str(tmp_path), str(output_path))
    log.info(f"Written: {output_path}")


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    raise TypeError(f"Not serializable: {type(obj)}")


def _find_mid_at_trades(trade_ts, quote_ts, bid, ask):
    """Find mid and spread at each trade using most recent quote."""
    n = len(trade_ts)
    mid = np.empty(n, dtype=np.float64)
    spread = np.empty(n, dtype=np.float64)
    q_idx = 0
    n_q = len(quote_ts)
    for i in range(n):
        # Advance quote index to most recent quote before trade
        while q_idx < n_q - 1 and quote_ts[q_idx + 1] <= trade_ts[i]:
            q_idx += 1
        mid[i] = (bid[q_idx] + ask[q_idx]) / 2.0
        spread[i] = ask[q_idx] - bid[q_idx]
    return mid, spread


def _find_mid_at_time(ts_ns, quote_ts, bid, ask):
    """Find mid and spread at a specific nanosecond timestamp."""
    j = int(np.searchsorted(quote_ts, ts_ns, side="right")) - 1
    j = max(j, 0)
    m = (bid[j] + ask[j]) / 2.0
    s = ask[j] - bid[j]
    return m, s


def _compute_spread_pct_window(
    entry_ts_ns: int,
    quote_ts: np.ndarray,
    bid_prices: np.ndarray,
    ask_prices: np.ndarray,
    window_sec: float = 10.0,
) -> float | None:
    """Median spread fraction in 10s window before entry.

    Returns None if no quotes available (caller uses min_stop_pct as fallback).
    Falls back to single most-recent quote when fewer than 3 in window.
    """
    window_start_ns = entry_ts_ns - int(window_sec * NS_PER_SECOND)
    lo = int(np.searchsorted(quote_ts, window_start_ns, side="left"))
    hi = int(np.searchsorted(quote_ts, entry_ts_ns, side="right"))

    if hi <= 0:
        return None

    if hi - lo < 3:
        # Use single most-recent quote before entry
        j = max(min(hi, len(quote_ts)) - 1, 0)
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


def _compute_delta_mid(t_sec, mid, window_sec=5.0):
    """Compute trailing mid change over window_sec at each trade."""
    n = len(t_sec)
    delta = np.full(n, np.nan, dtype=np.float64)
    j = 0
    for i in range(n):
        target = t_sec[i] - window_sec
        if target < t_sec[0]:
            continue
        # Find last trade at or before target
        while j < i - 1 and t_sec[j + 1] <= target:
            j += 1
        delta[i] = mid[i] - mid[j]
    return delta


def _get_prior_close_with_fallback(ticker: str, date: str, mom_pct: float, first_price: float) -> float:
    """Get prior close from daily parquet, falling back to derivation from mom_pct.

    Primary: query daily parquet via get_prev_close() in data/loaders/trades.py.
    Fallback: derive from scanner mom_pct and first trade price:
        prev_close = first_price / (1 + mom_pct / 100)
    """
    pc = get_prev_close(ticker, date)
    if not math.isnan(pc) and pc > 0:
        return pc
    # Fallback: mom_pct is the scanner's pre-market momentum (% from prior close)
    if mom_pct > 0 and first_price > 0:
        return first_price / (1.0 + mom_pct / 100.0)
    return float("nan")


# ══════════════════════════════════════════════════════════════════════
#  Hawkes replay with online refitting
# ══════════════════════════════════════════════════════════════════════


def _hawkes_replay_with_refit(
    t_sec: np.ndarray,
    sides: np.ndarray,
    rho: float,
    lambda_ref: float,
    init_params: dict,
    rho_E: float,
    lam_buy_out: np.ndarray,
    lam_sell_out: np.ndarray,
    E_out: np.ndarray,
    Edot_out: np.ndarray,
    n_base_out: np.ndarray,
    cold_start_size: int = COLD_START_SIZE,
    refit_interval: int = REFIT_INTERVAL,
    window_size: int = REFIT_WINDOW,
    beta_fixed: float = BETA_FIXED,
) -> "HawkesParams | None":
    """Replay Hawkes with online MLE refitting every refit_interval trades.

    1. Cold-start fit on first cold_start_size trades (5 restarts)
    2. Replay cold-start chunk with fitted params
    3. Every refit_interval trades: refit on sliding window, replay next chunk
    4. R_buy/R_sell state carries across chunks

    n_base_out records (alpha_buy_self + alpha_sell_self) / beta for each
    trade, reflecting the currently active refitted params.

    Returns the cold-start HawkesParams so the caller can compute
    lambda_ref_epg = (mu_buy + mu_sell) / (1 - n_base) for EventAnchor.
    Returns None if cold start did not run (< 100 trades).
    """
    N = len(t_sec)
    if N == 0:
        return None

    # --- Cold start ---
    cold_end = min(cold_start_size, N)
    if cold_end < 100:
        # Too few trades for cold start — fall back to init_params for full event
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

    # Build initial params from config as warm start (4-param univariate)
    init_arr = np.array([
        init_params["alpha_buy_self"],
        init_params["alpha_sell_self"],
        init_params["mu_buy"], init_params["mu_sell"],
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
    # Capture cold-start result for EPG lambda_ref_epg computation
    cold_start_params = params

    # --- Replay in chunks, refitting params between chunks ---
    # Build refit points
    refit_points = list(range(cold_end + refit_interval, N + 1, refit_interval))
    if refit_points and refit_points[-1] < N:
        refit_points.append(N)
    elif not refit_points and N > cold_end:
        refit_points = [N]

    # Chunk boundaries: [0, cold_end, refit_points...]
    chunk_starts = [0, cold_end] + refit_points[:-1] if refit_points else [0, cold_end]
    chunk_ends = [cold_end] + refit_points if refit_points else [cold_end]

    # If event ends before first refit, one chunk covers everything
    if not refit_points:
        chunk_starts = [0]
        chunk_ends = [N]

    # State that carries across chunks
    R_buy = 0.0
    R_sell = 0.0
    E_prev = 1.0
    Edot_ema = 0.0

    for chunk_idx in range(len(chunk_ends)):
        c_start = chunk_starts[chunk_idx]
        c_end = chunk_ends[chunk_idx]

        # Refit before this chunk (except the first cold-start chunk)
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

        # Replay this chunk with current params
        mu_total = params.mu_buy + params.mu_sell
        if mu_total < 1e-10:
            mu_total = 1e-10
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

                if sides[0] == 1:
                    R_buy = 1.0
                else:
                    R_sell = 1.0
                E_prev = E_val
            else:
                dt = t_sec[i] - t_sec[i - 1]
                if dt > 0:
                    decay = np.exp(-params.beta * dt)
                    R_buy *= decay
                    R_sell *= decay

                lam_b = params.mu_buy + params.alpha_buy_self * R_buy
                lam_s = params.mu_sell + params.alpha_sell_self * R_sell

                if lam_b < 0.0:
                    lam_b = 0.0
                if lam_s < 0.0:
                    lam_s = 0.0

                lam_total = lam_b + lam_s
                E_val = lam_total / mu_total

                dt_capped = min(dt, 1.0)
                if dt_capped < 1e-12:
                    dt_capped = 1e-12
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

    # Return cold-start params for caller to compute lambda_ref_epg for EPG
    return cold_start_params


# ══════════════════════════════════════════════════════════════════════
#  WORKER — Process one event
# ══════════════════════════════════════════════════════════════════════


def _process_event(args: dict) -> list[dict]:
    """Full backtest for one event: find all entry/exit cycles.

    Returns a list of result dicts. Non-trade outcomes (skipped, no_entry, error)
    return a single-element list. Trade events return one dict per entry/exit cycle.
    """
    ticker = args["ticker"]
    date = args["date"]
    mom_pct = args["mom_pct"]
    event_idx = args["event_idx"]
    fp = args["hawkes_params"]
    rho_E = args.get("rho_E", 0.99)
    q_bar_cfg = args["q_bar_cfg"]
    gate3_k = args.get("gate3_k", DEFAULT_GATE3_K)
    exit1_stop_bps = args.get("exit1_stop_bps", DEFAULT_EXIT1_STOP_BPS)
    max_hold_sec = args.get("max_hold_sec", DEFAULT_MAX_HOLD_SEC)
    p_exit3 = args.get("p_exit3", DEFAULT_P_EXIT3)
    exit2_threshold = args.get("exit2_threshold", DEFAULT_EXIT2_THRESHOLD)
    ofi_norm_threshold = args.get("ofi_norm_threshold", DEFAULT_OFI_NORM_THRESHOLD)
    min_price = args.get("min_price", 0.0)
    use_setup_filter = args.get("use_setup_filter", True)
    session_filter = args.get("session_filter", "none")
    # H2: spread-scaled stop params
    stop_gamma = args.get("stop_gamma", None)       # None = use legacy fixed bps
    stop_min_pct = args.get("stop_min_pct", 0.0075)
    # H2: EXIT_2 floor
    exit2_floor_sec = args.get("exit2_floor_sec", 5.0)
    # J2: sell_ratio gate (None = no gate, neutral fallback)
    sell_ratio_threshold = args.get("sell_ratio_threshold", None)
    sell_ratio_skips = 0
    zero_lam_total_count = 0
    # J4: EXIT_5 post-entry adverse OFI exit
    exit5_enabled = args.get("exit5_enabled", False)
    exit5_min_hold_sec = args.get("exit5_min_hold_sec", 2.0)
    exit5_max_hold_sec = args.get("exit5_max_hold_sec", 5.0)
    exit5_ofi_threshold = args.get("exit5_ofi_threshold", 0.20)
    exit5_capture_mode = args.get("exit5_capture_mode", False)  # J4 sweep: capture snapshots without firing
    exit5_nan_count = 0
    # H2: position sizer params
    sizer_equity = args.get("sizer_equity", 10000.0)
    sizer_cap = args.get("sizer_cap", 3000.0)
    sizer_half_kelly = args.get("sizer_half_kelly", 0.079)
    sizer_quarter_kelly = args.get("sizer_quarter_kelly", 0.040)
    burst_age_at_entry_sec = None  # will be set per trade

    base_result = {"ticker": ticker, "date": date, "event_idx": event_idx}

    # H2: PositionSizer — fresh instance per event, initial equity for this event
    sizer = PositionSizer(
        account_equity=sizer_equity,
        max_pos_cap=sizer_cap,
        half_kelly=sizer_half_kelly,
        quarter_kelly=sizer_quarter_kelly,
    )
    event_equity = sizer_equity  # tracks equity within event

    try:
        # ── 1. Load data ──
        td = load_trades(ticker, date, mom_pct)
        if td is None or td.n_trades < 30:
            return [{**base_result, "status": "skipped", "reason": "insufficient trades"}]

        # Price filter
        median_price = float(np.median(td.prices))
        if median_price < min_price:
            return [{**base_result, "status": "skipped", "reason": f"price {median_price:.2f} < {min_price}"}]

        qd = load_quotes(ticker, date, mom_pct)
        if qd is None or qd.n_quotes < 10:
            return [{**base_result, "status": "skipped", "reason": "insufficient quotes"}]

        # ── 1c. Prior close for gap_pct ──
        first_price = float(td.prices[0]) if td.n_trades > 0 else 0.0
        prior_close = _get_prior_close_with_fallback(ticker, date, mom_pct, first_price)

        # ── 1d. Session start for time_of_day_sec ──
        session_start_ns, _ = _session_ns_bounds(date)

        # ── 1b. Setup filter gate ──
        if use_setup_filter:
            start_ns, end_ns = _session_ns_bounds(date)
            sf_result = run_setup_filter(
                timestamps=td.timestamps,
                prices=td.prices,
                sizes=td.sizes,
                session_start_ns=start_ns,
                session_end_ns=end_ns,
            )
            if not sf_result.passes:
                return [{
                    **base_result,
                    "status": "skipped",
                    "reason": "setup_filter_fail",
                    "mean_q_tilde": float(sf_result.mean_q_tilde),
                    "weakest_signal": sf_result.weakest_signal,
                    "n_bars": sf_result.n_bars,
                }]

        N = td.n_trades

        # ── 2. Classify sides ──
        tier = args.get("tier", "wide")
        tier_qbar = q_bar_cfg.get(tier, {}).get("median", 250.0)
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

        # ── 3. Hawkes replay with online refitting ──
        rho = args.get("rho", 0.99)
        lam_buy_out = np.zeros(N, dtype=np.float64)
        lam_sell_out = np.zeros(N, dtype=np.float64)
        E_out = np.zeros(N, dtype=np.float64)
        Edot_out = np.zeros(N, dtype=np.float64)
        n_base_out = np.zeros(N, dtype=np.float64)

        # Per-event lambda_ref from T-3 to T-1 filtered trades
        global_lambda_ref = fp["mu_buy"] + fp["mu_sell"]
        per_event_lref = compute_lambda_ref_per_event(ticker, date)
        if math.isnan(per_event_lref) or per_event_lref <= 0:
            lambda_ref = global_lambda_ref
        else:
            lambda_ref = per_event_lref

        cold_start_params = _hawkes_replay_with_refit(
            t_sec=td.t_sec, sides=sides,
            rho=rho,
            lambda_ref=lambda_ref,
            init_params=fp,
            rho_E=rho_E,
            lam_buy_out=lam_buy_out, lam_sell_out=lam_sell_out,
            E_out=E_out, Edot_out=Edot_out,
            n_base_out=n_base_out,
        )

        lambda_hat = lam_buy_out + lam_sell_out

        # ── 4. EPG: find T_event and PASS window ──
        # Initialize EventAnchor with global fallback, then override with
        # Hawkes equilibrium rate from cold-start fit — the only correct scale
        # for comparison with lambda_hat. Empirical lambda_ref (trades/sec from
        # T-3..T-1) is not on the same scale and must not be passed here.
        global_lambda_ref_epg = fp["mu_buy"] + fp["mu_sell"]
        anchor = EventAnchor(lambda_ref=global_lambda_ref_epg, k_multiplier=EPG_K)
        if cold_start_params is not None:
            # Pure background rate from cold-start fit — same scale as lambda_hat at rest.
            # k * mu means "current intensity is k× above background (zero self-excitation)."
            # Do NOT use (mu_buy+mu_sell)/(1-n_base) — the equilibrium formula amplifies
            # the threshold for high-n_base events, making T_event impossible during bursts.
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
        t_event_ts_sec = None     # G2: seconds when T_event fired
        t_event_trade_idx = None  # G2: trade index at T_event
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
            return [{**base_result, "status": "no_entry", "reason": "no_t_event"}]

        # ── G2: E_peak since T_event (running max of E from T_event forward) ──
        e_peak_since_tevent = np.full(N, np.nan)
        if t_event_trade_idx is not None:
            running_max = 0.0
            for i in range(t_event_trade_idx, N):
                if E_out[i] > running_max:
                    running_max = E_out[i]
                e_peak_since_tevent[i] = running_max

        # ── 5. Mid and spread at each trade ──
        mid_arr, spread_arr = _find_mid_at_trades(
            td.timestamps, qd.timestamps,
            qd.bid_prices, qd.ask_prices,
        )

        # ── 6. Delta mid 5s ──
        delta_mid_5s = _compute_delta_mid(td.t_sec, mid_arr, 5.0)

        # ── 7 & 8. Entry/exit loop — take every qualifying setup ──
        all_trades = []
        search_from = 0
        trade_seq = 0

        while search_from < N:
            # ── Find next entry ──
            entry_idx = None
            for i in range(search_from, N):
                if epg_states[i] != GateState.PASS:
                    continue
                if np.isnan(delta_mid_5s[i]):
                    continue
                s = spread_arr[i]
                if s <= 0:
                    continue
                # Gate 3: burst magnitude
                if abs(delta_mid_5s[i]) <= gate3_k * s:
                    continue
                # Direction: go long on momentum events
                if delta_mid_5s[i] <= 0:
                    continue
                # OFI directional gate: require net buy-side flow
                if ofi_result.ofi_norm[i] <= ofi_norm_threshold:
                    continue
                # Session filter: skip RTH entries in extended-only mode
                if session_filter == "extended-only":
                    _tod = float(td.timestamps[i] - session_start_ns) / NS_PER_SECOND
                    if RTH_START_SEC <= _tod < RTH_END_SEC:
                        continue
                # J2: sell_ratio gate -- last entry check, no per-trade logging
                if sell_ratio_threshold is not None:
                    _lam_total_i = float(lam_buy_out[i] + lam_sell_out[i])
                    if _lam_total_i <= 0:
                        zero_lam_total_count += 1
                        _sell_ratio_i = 0.5
                    else:
                        _sell_ratio_i = float(lam_sell_out[i]) / _lam_total_i
                    if _sell_ratio_i > sell_ratio_threshold:
                        sell_ratio_skips += 1
                        continue
                entry_idx = i
                break

            if entry_idx is None:
                break  # no more entries possible

            entry_mid = mid_arr[entry_idx]
            entry_spread = spread_arr[entry_idx]
            entry_t_sec = td.t_sec[entry_idx]
            # Fill at next trade price
            if entry_idx + 1 < N:
                entry_price = float(td.prices[entry_idx + 1])
            else:
                entry_price = float(td.prices[entry_idx])

            # H2: Compute spread_pct_at_entry and stop_distance_pct
            _sp_pct = _compute_spread_pct_window(
                int(td.timestamps[entry_idx]),
                qd.timestamps, qd.bid_prices, qd.ask_prices,
            )
            if stop_gamma is not None:
                # Spread-scaled stop (H2+)
                if _sp_pct is not None and _sp_pct > 0:
                    _stop_dist_pct = max(stop_min_pct, stop_gamma * _sp_pct)
                else:
                    _stop_dist_pct = stop_min_pct
                    log.warning(f"spread_pct_at_entry null for {ticker} {date} trade {trade_seq} -- using min_stop_pct")
            else:
                # Legacy: convert fixed bps to pct (backward compatible)
                _stop_dist_pct = exit1_stop_bps / 10000.0

            # H2: PositionSizer — compute S score and position size
            _burst_age = float(entry_t_sec - t_event_ts_sec) if t_event_ts_sec is not None else 0.0
            _lam_sell_e = float(lam_sell_out[entry_idx])
            _lam_total_e = float(lam_buy_out[entry_idx] + lam_sell_out[entry_idx])
            if _lam_total_e <= 0:
                zero_lam_total_count += 1
                _sell_ratio_e = 0.5
            else:
                _sell_ratio_e = _lam_sell_e / _lam_total_e
            _E_e = float(E_out[entry_idx])
            sizer.update_equity(event_equity)
            _s_score = sizer.compute_s(_E_e, _lam_sell_e, _lam_total_e, _burst_age)
            _pos_size_usd = sizer.compute_size(_s_score)

            # Track E_peak since entry for EXIT 3
            e_peak_entry = E_out[entry_idx]

            # Track MFE/MAE excursion (mid-based)
            trade_max_mid = entry_mid
            trade_min_mid = entry_mid

            # J4: rolling signed-volume buffer for EXIT_5 (cleared on each new entry)
            post_entry_sv_buffer = []  # list of signed_volume since entry
            post_entry_ofi_at_exit = float("nan")  # recorded when EXIT_5 fires
            exit5_snapshots = []  # [(ofi, next_price, t_since_entry)] for capture_mode

            # ── Simulate exit ──
            exit_idx = None
            exit_type = None
            exit_4_mid = exit_4_spread = 0.0

            for i in range(entry_idx + 1, N):
                t_since_entry = td.t_sec[i] - entry_t_sec

                # Update excursion tracking
                if mid_arr[i] > trade_max_mid:
                    trade_max_mid = mid_arr[i]
                if mid_arr[i] < trade_min_mid:
                    trade_min_mid = mid_arr[i]

                # Update E_peak since entry
                if E_out[i] > e_peak_entry:
                    e_peak_entry = E_out[i]

                # EXIT 4: hard time stop (checked first, unconditional)
                if t_since_entry >= max_hold_sec:
                    exit_idx = i
                    exit_type = "EXIT_4"
                    exit_4_ts_ns = td.timestamps[entry_idx] + int(max_hold_sec * NS_PER_SECOND)
                    exit_4_mid, exit_4_spread = _find_mid_at_time(
                        exit_4_ts_ns, qd.timestamps,
                        qd.bid_prices, qd.ask_prices,
                    )
                    break

                # J4: accumulate signed volume for EXIT_5 buffer
                if exit5_enabled or exit5_capture_mode:
                    _sv_i = float(sides[i]) * float(td.sizes[i])
                    post_entry_sv_buffer.append(_sv_i)

                # J4 capture mode: record (ofi, next_price, hold) for all ticks in window
                if exit5_capture_mode and exit5_min_hold_sec <= t_since_entry <= exit5_max_hold_sec:
                    _ofi_c = compute_post_entry_ofi_norm(post_entry_sv_buffer)
                    if not math.isnan(_ofi_c):
                        _next_price_c = float(td.prices[i + 1]) if i + 1 < N else float(td.prices[i])
                        exit5_snapshots.append((_ofi_c, _next_price_c, float(t_since_entry)))

                # EXIT 5: post-entry adverse OFI (only within [min, max] hold window)
                if (exit5_enabled
                        and exit5_min_hold_sec <= t_since_entry <= exit5_max_hold_sec):
                    _ofi = compute_post_entry_ofi_norm(post_entry_sv_buffer)
                    if not math.isnan(_ofi):
                        if _ofi < -exit5_ofi_threshold:
                            post_entry_ofi_at_exit = _ofi
                            exit_idx = i
                            exit_type = "EXIT_5"
                            break
                    else:
                        exit5_nan_count += 1

                # EXIT 1: stop (spread-scaled pct or legacy bps, evaluated vs entry_price)
                adverse_pct = (entry_price - mid_arr[i]) / entry_price
                if adverse_pct >= _stop_dist_pct:
                    exit_idx = i
                    exit_type = "EXIT_1"
                    break

                # EXIT 2: E decayed to near-equilibrium (burst exhausted), with floor
                if E_out[i] < exit2_threshold and t_since_entry > exit2_floor_sec:
                    exit_idx = i
                    exit_type = "EXIT_2"
                    break

                # EXIT 3: vol_accel < 0 AND E < p_exit3 * E_peak_entry
                if t_since_entry >= 10.0:
                    va = compute_vol_accel(
                        td.timestamps[:i + 1], td.sizes[:i + 1],
                        window_sec=5, min_trades=10,
                    )
                    if (not np.isnan(va) and va < 0
                            and E_out[i] < p_exit3 * e_peak_entry):
                        exit_idx = i
                        exit_type = "EXIT_3"
                        break

            # If no exit triggered, use last trade
            if exit_idx is None:
                exit_idx = N - 1
                exit_type = "END_OF_DATA"

            # Compute exit price and finalize excursion
            if exit_type == "EXIT_4":
                exit_mid = exit_4_mid
                exit_spread = exit_4_spread
                exit_t_sec = entry_t_sec + max_hold_sec
                # EXIT_4 exit mid is interpolated — update excursion
                if exit_4_mid > trade_max_mid:
                    trade_max_mid = exit_4_mid
                if exit_4_mid < trade_min_mid:
                    trade_min_mid = exit_4_mid
            else:
                exit_mid = mid_arr[exit_idx]
                exit_spread = spread_arr[exit_idx]
                exit_t_sec = td.t_sec[exit_idx]

            # Fill at next trade price
            if exit_type == "EXIT_4":
                exit_price = float(exit_4_mid)  # no next trade, use mid
            elif exit_idx + 1 < N:
                exit_price = float(td.prices[exit_idx + 1])
            else:
                exit_price = float(td.prices[exit_idx])

            # PnL in percent
            pnl_pct = (exit_price - entry_price) / entry_price * 100
            hold_time_sec = exit_t_sec - entry_t_sec

            # MFE/MAE in percent (mid-based, relative to entry mid)
            mfe_pct = (trade_max_mid - entry_mid) / entry_mid * 100.0
            mae_pct = (trade_min_mid - entry_mid) / entry_mid * 100.0

            # ── Feature snapshot at entry ──
            _q_idx = int(np.searchsorted(qd.timestamps, td.timestamps[entry_idx], side="right")) - 1
            _q_idx = max(_q_idx, 0)
            _bid_sz = float(qd.bid_sizes[_q_idx])
            _ask_sz = float(qd.ask_sizes[_q_idx])
            _total_sz = _bid_sz + _ask_sz
            _quote_imbalance = (_bid_sz - _ask_sz) / _total_sz if _total_sz > 0 else 0.0
            if _total_sz > 0:
                _microprice = (float(qd.ask_prices[_q_idx]) * _bid_sz + float(qd.bid_prices[_q_idx]) * _ask_sz) / _total_sz
            else:
                _microprice = entry_mid
            _microprice_dev = (_microprice - entry_mid) / entry_mid * 10000 if entry_mid > 0 else 0.0
            _spread_bps = entry_spread / entry_mid * 10000 if entry_mid > 0 else 0.0
            _vol_accel = compute_vol_accel(
                td.timestamps[:entry_idx + 1], td.sizes[:entry_idx + 1],
                window_sec=5, min_trades=10,
            )
            _time_of_day = float(td.timestamps[entry_idx] - session_start_ns) / NS_PER_SECOND
            if not math.isnan(prior_close) and prior_close > 0:
                _gap_pct = (entry_price - prior_close) / prior_close * 100.0
            else:
                _gap_pct = float("nan")

            # H2: pnl_usd and equity update
            _pnl_usd = _pos_size_usd * pnl_pct / 100.0
            event_equity = max(event_equity + _pnl_usd, 1.0)  # floor at $1 to keep sizer valid

            all_trades.append({
                **base_result,
                "status": "trade",
                "trade_seq": trade_seq,
                "entry_idx": entry_idx,
                "exit_idx": exit_idx,
                "exit_type": exit_type,
                "entry_t_sec": float(entry_t_sec),
                "exit_t_sec": float(exit_t_sec),
                "hold_time_sec": float(hold_time_sec),
                "entry_mid": float(entry_mid),
                "exit_mid": float(exit_mid),
                "entry_spread": float(entry_spread),
                "exit_spread": float(exit_spread),
                "entry_price": float(entry_price),
                "exit_price": float(exit_price),
                "pnl_pct": round(float(pnl_pct), 2),
                "n_trades": N,
                "tier": tier,
                "E_at_entry": float(E_out[entry_idx]),
                "E_at_exit": float(E_out[exit_idx]),
                "e_peak_entry": float(e_peak_entry),
                "delta_mid_5s_entry": float(delta_mid_5s[entry_idx]),
                "ofi_norm_at_entry": float(ofi_result.ofi_norm[entry_idx]),
                "mfe_pct": round(float(mfe_pct), 4),
                "mae_pct": round(float(mae_pct), 4),
                "e_dot_at_entry": float(Edot_out[entry_idx]),
                "n_base_at_entry": float(n_base_out[entry_idx]),
                "lambda_total_at_entry": float(lam_buy_out[entry_idx] + lam_sell_out[entry_idx]),
                "lambda_buy_at_entry": float(lam_buy_out[entry_idx]),
                "lambda_sell_at_entry": float(lam_sell_out[entry_idx]),
                "quote_imbalance_at_entry": round(float(_quote_imbalance), 6),
                "microprice_dev_at_entry": round(float(_microprice_dev), 4),
                "spread_bps_at_entry": round(float(_spread_bps), 2),
                "vol_accel_at_entry": float(_vol_accel),
                "time_of_day_sec": round(float(_time_of_day), 2),
                "gap_pct": round(float(_gap_pct), 4) if not math.isnan(_gap_pct) else None,
                "lambda_ref_at_event": round(float(lambda_ref), 6),
                # G2 new features
                "T_event_t_sec": float(t_event_ts_sec) if t_event_ts_sec is not None else None,
                "burst_age_sec": float(entry_t_sec - t_event_ts_sec) if t_event_ts_sec is not None else None,
                "e_peak_since_tevent_at_entry": float(e_peak_since_tevent[entry_idx]) if not np.isnan(e_peak_since_tevent[entry_idx]) else None,
                "burst_count": trade_seq + 1,
                # H2 new fields
                "spread_pct_at_entry": round(float(_sp_pct), 6) if _sp_pct is not None else None,
                "stop_distance_pct": round(float(_stop_dist_pct), 6),
                "s_score": round(float(_s_score), 4),
                "position_size_usd": round(float(_pos_size_usd), 2),
                "pnl_usd": round(float(_pnl_usd), 4),
                "sell_ratio_at_entry": round(float(_sell_ratio_e), 6),
                "post_entry_ofi_norm": round(float(post_entry_ofi_at_exit), 6) if not math.isnan(post_entry_ofi_at_exit) else None,
                "exit5_snapshots": exit5_snapshots if exit5_capture_mode else None,
            })

            trade_seq += 1
            search_from = exit_idx + 1

        # J2: session-level sell_ratio gate counters
        if sell_ratio_skips > 0 or zero_lam_total_count > 0:
            log.info(f"sell_ratio_gate: {ticker} {date} skipped={sell_ratio_skips} zero_lam={zero_lam_total_count}")

        if not all_trades:
            return [{**base_result, "status": "no_entry", "reason": "gates_not_met"}]

        return all_trades

    except Exception as e:
        return [{
            **base_result,
            "status": "error",
            "error": str(e),
            "traceback": tb_module.format_exc(),
        }]


# ══════════════════════════════════════════════════════════════════════
#  METRICS — Aggregate results
# ══════════════════════════════════════════════════════════════════════


def compute_metrics(trades: list[dict]) -> dict:
    """Compute aggregate backtest metrics from trade results."""
    if not trades:
        return {"n_trades": 0, "error": "no trades"}

    pnl = np.array([t["pnl_pct"] for t in trades])
    hold = np.array([t["hold_time_sec"] for t in trades])
    exit_types = [t["exit_type"] for t in trades]

    wins = pnl > 0
    losses = pnl < 0

    # Profit Factor = sum(winning %) / |sum(losing %)|
    win_sum = float(np.sum(pnl[wins])) if wins.any() else 0.0
    loss_sum = float(np.abs(np.sum(pnl[losses]))) if losses.any() else 1e-10
    pf = win_sum / loss_sum

    # SQN = mean(pnl) / std(pnl) * sqrt(n)
    if len(pnl) > 1 and np.std(pnl) > 0:
        sqn = float(np.mean(pnl) / np.std(pnl) * np.sqrt(len(pnl)))
    else:
        sqn = 0.0

    # Exit type breakdown
    exit_counts = defaultdict(int)
    for et in exit_types:
        exit_counts[et] += 1

    result = {
        "n_trades": len(trades),
        "profit_factor": round(pf, 4),
        "win_rate": round(float(np.mean(wins)) * 100, 1),
        "sqn": round(sqn, 4),
        "mean_pnl_pct": round(float(np.mean(pnl)), 2),
        "median_pnl_pct": round(float(np.median(pnl)), 2),
        "total_pnl_pct": round(float(np.sum(pnl)), 2),
        "mean_hold_sec": round(float(np.mean(hold)), 1),
        "median_hold_sec": round(float(np.median(hold)), 1),
        "exit_type_breakdown": dict(exit_counts),
        "n_wins": int(np.sum(wins)),
        "n_losses": int(np.sum(losses)),
        "max_win_pct": round(float(np.max(pnl)) if len(pnl) > 0 else 0, 2),
        "max_loss_pct": round(float(np.min(pnl)) if len(pnl) > 0 else 0, 2),
    }

    # H2: dollar metrics (present when PositionSizer is wired)
    if trades and "pnl_usd" in trades[0]:
        sorted_t = sorted(trades, key=lambda t: (t["date"], t.get("entry_t_sec", 0)))
        pnl_usd_arr = np.array([t["pnl_usd"] for t in sorted_t])
        cum_pnl = np.cumsum(pnl_usd_arr)
        peak = np.maximum.accumulate(cum_pnl)
        drawdown = cum_pnl - peak
        initial_equity = float(trades[0].get("position_size_usd", 10000.0))
        # Estimate initial equity from first trade sizing
        # (sizer_equity is not stored per trade; approximate from position_size / (half_kelly * s_score))
        result["total_pnl_usd"] = round(float(np.sum(pnl_usd_arr)), 2)
        result["max_drawdown_usd"] = round(float(np.min(drawdown)), 2)

    return result


def compute_metrics_by_tier(trades: list[dict]) -> dict:
    """Compute metrics split by spread tier."""
    by_tier = defaultdict(list)
    for t in trades:
        by_tier[t.get("tier", "unknown")].append(t)
    return {tier: compute_metrics(tier_trades) for tier, tier_trades in by_tier.items()}


def walk_forward_bootstrap(trades: list[dict], n_bootstrap: int = 1000) -> dict:
    """Walk-forward with bootstrap CIs on 3-month windows."""
    if not trades:
        return {"error": "no trades"}

    # Sort by date
    sorted_trades = sorted(trades, key=lambda t: t["date"])
    dates = [t["date"] for t in sorted_trades]

    # Find 3-month windows
    from datetime import datetime, timedelta
    min_date = datetime.strptime(dates[0], "%Y-%m-%d")
    max_date = datetime.strptime(dates[-1], "%Y-%m-%d")

    windows = []
    window_start = min_date
    while window_start < max_date:
        # 3-month window
        window_end = window_start + timedelta(days=91)
        window_trades = [
            t for t in sorted_trades
            if window_start.strftime("%Y-%m-%d") <= t["date"] < window_end.strftime("%Y-%m-%d")
        ]
        if len(window_trades) >= 5:
            net_pnls = np.array([t["pnl_pct"] for t in window_trades])

            # Bootstrap PF
            rng = np.random.default_rng(42)
            boot_pfs = []
            for _ in range(n_bootstrap):
                sample = rng.choice(net_pnls, size=len(net_pnls), replace=True)
                win_sum = float(np.sum(sample[sample > 0]))
                loss_sum = float(np.abs(np.sum(sample[sample < 0])))
                boot_pf = win_sum / max(loss_sum, 1e-10)
                boot_pfs.append(boot_pf)

            boot_pfs = np.array(boot_pfs)
            windows.append({
                "start": window_start.strftime("%Y-%m-%d"),
                "end": window_end.strftime("%Y-%m-%d"),
                "n_trades": len(window_trades),
                "pf_5th": round(float(np.percentile(boot_pfs, 5)), 4),
                "pf_50th": round(float(np.percentile(boot_pfs, 50)), 4),
                "pf_95th": round(float(np.percentile(boot_pfs, 95)), 4),
                "win_rate": round(float(np.mean(net_pnls > 0)) * 100, 1),
            })

        window_start += timedelta(days=91)

    # Aggregate
    if windows:
        median_pf = float(np.median([w["pf_50th"] for w in windows]))
        pct_above_1 = float(np.mean([w["pf_5th"] > 1.0 for w in windows])) * 100
    else:
        median_pf = 0.0
        pct_above_1 = 0.0

    return {
        "windows": windows,
        "n_windows": len(windows),
        "median_window_pf": round(median_pf, 4),
        "pct_windows_5th_above_1": round(pct_above_1, 1),
    }


# ══════════════════════════════════════════════════════════════════════
#  PLOTTING
# ══════════════════════════════════════════════════════════════════════


def plot_equity_curve(trades: list[dict], output_path: Path) -> None:
    """Equity curve with drawdown."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sorted_trades = sorted(trades, key=lambda t: t["date"])
    cumulative = np.cumsum([t["pnl_pct"] for t in sorted_trades])
    peak = np.maximum.accumulate(cumulative)
    drawdown = cumulative - peak

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), height_ratios=[3, 1],
                                    sharex=True)

    ax1.plot(cumulative, linewidth=1)
    ax1.set_ylabel("Cumulative PnL (%)")
    ax1.set_title("Phase E Backtest — Equity Curve")
    ax1.axhline(0, color="gray", linestyle="--", alpha=0.5)
    ax1.grid(True, alpha=0.3)

    ax2.fill_between(range(len(drawdown)), drawdown, color="red", alpha=0.3)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Trade #")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    log.info(f"Equity curve: {output_path}")


def plot_exit_breakdown(trades: list[dict], output_path: Path) -> None:
    """Stacked bar of exit types."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    exit_counts = defaultdict(int)
    for t in trades:
        exit_counts[t["exit_type"]] += 1

    labels = sorted(exit_counts.keys())
    values = [exit_counts[l] for l in labels]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, values, color=["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6"])
    ax.set_ylabel("Count")
    ax.set_title("Exit Type Breakdown")
    for i, v in enumerate(values):
        ax.text(i, v + 1, str(v), ha="center")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    log.info(f"Exit breakdown: {output_path}")


def plot_hold_time_dist(trades: list[dict], output_path: Path) -> None:
    """Hold time distribution by exit type and win/loss."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    holds = np.array([t["hold_time_sec"] for t in trades])
    wins = np.array([t["pnl_pct"] > 0 for t in trades])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(holds[wins], bins=30, alpha=0.6, label="Wins", color="green")
    ax.hist(holds[~wins], bins=30, alpha=0.6, label="Losses", color="red")
    ax.set_xlabel("Hold Time (seconds)")
    ax.set_ylabel("Count")
    ax.set_title("Hold Time Distribution")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    log.info(f"Hold time dist: {output_path}")


def plot_pnl_by_hour(trades: list[dict], output_path: Path) -> None:
    """PnL by session hour (4am-8pm ET)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hours = defaultdict(list)
    for t in trades:
        # entry_t_sec is seconds from first trade; approximate session hour
        # Use the entry time relative to 4am
        h = int(t["entry_t_sec"] / 3600)
        hours[h].append(t["pnl_pct"])

    sorted_hours = sorted(hours.keys())
    mean_pnl = [np.mean(hours[h]) for h in sorted_hours]
    counts = [len(hours[h]) for h in sorted_hours]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    ax1.bar(sorted_hours, mean_pnl,
            color=["green" if m > 0 else "red" for m in mean_pnl], alpha=0.7)
    ax1.set_ylabel("Mean PnL (%)")
    ax1.set_title("PnL by Session Hour")
    ax1.axhline(0, color="gray", linestyle="--")
    ax1.grid(True, alpha=0.3)

    ax2.bar(sorted_hours, counts, color="steelblue", alpha=0.7)
    ax2.set_ylabel("Trade Count")
    ax2.set_xlabel("Hour from session start")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    log.info(f"PnL by hour: {output_path}")


def plot_pnl_distribution(trades: list[dict], output_path: Path) -> None:
    """PnL distribution in percent."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pnl = np.array([t["pnl_pct"] for t in trades])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(pnl, bins=80, alpha=0.7, color="steelblue", edgecolor="white")
    ax.axvline(0, color="red", linestyle="--", linewidth=1)
    ax.axvline(np.median(pnl), color="orange", linestyle="--", linewidth=1,
               label=f"Median: {np.median(pnl):.2f}%")
    ax.set_xlabel("PnL (%)")
    ax.set_ylabel("Count")
    ax.set_title("PnL Distribution")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    log.info(f"PnL distribution: {output_path}")


def plot_walk_forward(wf_results: dict, output_path: Path) -> None:
    """Walk-forward PF with bootstrap CIs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    windows = wf_results.get("windows", [])
    if not windows:
        return

    labels = [f"{w['start'][:7]}" for w in windows]
    pf_50 = [w["pf_50th"] for w in windows]
    pf_5 = [w["pf_5th"] for w in windows]
    pf_95 = [w["pf_95th"] for w in windows]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(windows))
    ax.bar(x, pf_50, alpha=0.7, label="Median PF", color="steelblue")
    ax.errorbar(x, pf_50,
                yerr=[np.array(pf_50) - np.array(pf_5),
                      np.array(pf_95) - np.array(pf_50)],
                fmt="none", ecolor="black", capsize=3, label="5th-95th CI")
    ax.axhline(1.0, color="red", linestyle="--", label="PF = 1.0")
    ax.axhline(1.3, color="green", linestyle="--", alpha=0.5, label="PF = 1.3 target")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Profit Factor")
    ax.set_title("Walk-Forward PF with Bootstrap CIs")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    log.info(f"Walk-forward: {output_path}")


# ══════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════


def classify_spread_tier(spread_frac: float) -> str:
    if spread_frac < 0.005:
        return "tight"
    elif spread_frac < 0.02:
        return "medium"
    else:
        return "wide"


def parse_args():
    parser = argparse.ArgumentParser(description="Phase E — Backtest Runner")
    parser.add_argument("--split", type=str, default="test",
                        choices=["train", "val", "test", "trainval", "all"],
                        help="Which data split to backtest on (default: test)")
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--random-sample", type=int, default=None,
                        help="Draw N events via year-stratified random sample (seeded)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for --random-sample (default: 42)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--exit1-bps", type=float, default=DEFAULT_EXIT1_STOP_BPS)
    parser.add_argument("--max-hold", type=float, default=DEFAULT_MAX_HOLD_SEC)
    parser.add_argument("--p-exit3", type=float, default=DEFAULT_P_EXIT3)
    parser.add_argument("--min-price", type=float, default=0.0,
                        help="Minimum median trade price (filter penny stocks)")
    parser.add_argument("--no-setup-filter", action="store_true",
                        help="Disable setup filter gate")
    parser.add_argument("--results-dir", type=str, default=None,
                        help="Override results output directory")
    parser.add_argument("--session-filter", type=str, default="none",
                        choices=["none", "extended-only"],
                        help="'extended-only' skips RTH entries (9:30-16:00 ET)")
    return parser.parse_args()


def main():
    args = parse_args()
    results_dir = Path(args.results_dir) if args.results_dir else RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)

    # ── Load configs ──
    holdout_path = CONFIG_DIR / "holdout_boundary.json"
    with open(holdout_path) as f:
        boundary = json.load(f)

    hawkes_path = CONFIG_DIR / "hawkes_params.json"
    with open(hawkes_path) as f:
        hawkes_median = json.load(f)

    # Per-event Hawkes params (for events in training split)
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
                per_event_params[(r["ticker"], r["date"])] = r["final_params"]

    qbar_path = CONFIG_DIR / "q_bar_tiers.json"
    with open(qbar_path) as f:
        q_bar_cfg = json.load(f)

    gate3_path = CONFIG_DIR / "price_impact_bridge_params.json"
    with open(gate3_path) as f:
        gate3_cfg = json.load(f)
    gate3_k = gate3_cfg.get("gate3", {}).get("k_tier", {})
    exit2_threshold = gate3_cfg.get("exit2_threshold", DEFAULT_EXIT2_THRESHOLD)

    # OFI directional gate
    ofi_gate_path = CONFIG_DIR / "ofi_gate_params.json"
    if ofi_gate_path.exists():
        with open(ofi_gate_path) as f:
            ofi_gate_cfg = json.load(f)
        ofi_norm_threshold = ofi_gate_cfg.get("ofi_norm_threshold", DEFAULT_OFI_NORM_THRESHOLD)
        log.info(f"OFI gate: threshold={ofi_norm_threshold}")
    else:
        ofi_norm_threshold = DEFAULT_OFI_NORM_THRESHOLD
        log.info("OFI gate config not found, using default threshold=0.0")

    # ── H2: Load spread-scaled stop params ──
    stop_path = CONFIG_DIR / "stop_params.json"
    stop_gamma = None
    stop_min_pct = 0.0075  # fallback
    if stop_path.exists():
        with open(stop_path) as f:
            stop_cfg = json.load(f)
        if stop_cfg.get("stop_type") == "spread_scaled_pct":
            stop_gamma = stop_cfg.get("gamma")
            stop_min_pct = stop_cfg.get("min_stop_pct", 0.0075)
            log.info(f"Stop: spread_scaled gamma={stop_gamma}, min_stop_pct={stop_min_pct}")
        else:
            log.info("Stop: stop_params.json found but stop_type not spread_scaled_pct, using legacy")
    else:
        log.info("Stop: stop_params.json not found, using legacy fixed-bps stop")

    # ── H2: Load sizing params ──
    sizing_path = CONFIG_DIR / "sizing_params.json"
    sizer_equity = 10000.0
    sizer_cap = 3000.0
    sizer_half_kelly = 0.079
    sizer_quarter_kelly = 0.040
    if sizing_path.exists():
        with open(sizing_path) as f:
            sizing_cfg = json.load(f)
        sizer_equity = sizing_cfg.get("account_equity", sizer_equity)
        sizer_cap = sizing_cfg.get("max_pos_cap", sizer_cap)
        sizer_half_kelly = sizing_cfg.get("half_kelly", sizer_half_kelly)
        sizer_quarter_kelly = sizing_cfg.get("quarter_kelly", sizer_quarter_kelly)
    log.info(f"Sizer: equity={sizer_equity}, cap={sizer_cap}, "
             f"half_kelly={sizer_half_kelly}, quarter_kelly={sizer_quarter_kelly}")

    # ── J2: Load sell_ratio gate params ──
    sell_ratio_params_path = CONFIG_DIR / "sell_ratio_params.json"
    sell_ratio_threshold = None
    if sell_ratio_params_path.exists():
        with open(sell_ratio_params_path) as f:
            sell_ratio_cfg = json.load(f)
        sell_ratio_threshold = sell_ratio_cfg.get("sell_ratio_threshold", None)
        log.info(f"Sell-ratio gate: threshold={sell_ratio_threshold}")
    else:
        log.info("sell_ratio_params.json not found -- sell_ratio gate disabled (neutral)")

    # ── H2 + J4: Load exit params ──
    exit_params_path = CONFIG_DIR / "exit_params.json"
    exit2_floor_sec = 5.0  # baseline default (before H2)
    exit5_enabled = False
    exit5_min_hold_sec = 2.0
    exit5_max_hold_sec = 5.0
    exit5_ofi_threshold = 0.20
    if exit_params_path.exists():
        with open(exit_params_path) as f:
            exit_params_cfg = json.load(f)
        exit2_floor_sec = exit_params_cfg.get("exit2_floor_sec", exit2_floor_sec)
        max_hold_override = exit_params_cfg.get("max_hold_sec", None)
        if max_hold_override is not None:
            args.max_hold = max_hold_override
        exit5_enabled = exit_params_cfg.get("exit5_enabled", exit5_enabled)
        exit5_min_hold_sec = exit_params_cfg.get("exit5_min_hold_sec", exit5_min_hold_sec)
        exit5_max_hold_sec = exit_params_cfg.get("exit5_max_hold_sec", exit5_max_hold_sec)
        exit5_ofi_threshold = exit_params_cfg.get("exit5_ofi_threshold", exit5_ofi_threshold)
    log.info(f"Exit params: exit2_floor_sec={exit2_floor_sec}, max_hold_sec={args.max_hold}, "
             f"exit5_enabled={exit5_enabled}, exit5_threshold={exit5_ofi_threshold}")

    # ── Load event catalog ──
    all_events = list_events(min_mom=50.0, require_date=True)

    val_start = boundary["val_split_start_date"]
    test_start = boundary["test_split_start_date"]

    if args.split == "train":
        events = [e for e in all_events if e["date"] < val_start]
    elif args.split == "val":
        events = [e for e in all_events if val_start <= e["date"] < test_start]
    elif args.split == "test":
        events = [e for e in all_events if e["date"] >= test_start]
    elif args.split == "trainval":
        events = [e for e in all_events if e["date"] < test_start]
    else:
        events = all_events

    assert_split_valid([e["date"] for e in events], args.split, boundary)
    log.info(f"Split={args.split}: {len(events)} events")

    # ── Year-stratified random sampling ──
    if args.random_sample and args.random_sample < len(events):
        import random
        rng = random.Random(args.seed)
        n_sample = args.random_sample

        # Group by year
        by_year: dict[str, list] = {}
        for e in events:
            year = e["date"][:4]
            by_year.setdefault(year, []).append(e)

        # Proportional allocation (round down, give remainder to largest year)
        year_counts = {y: len(evs) for y, evs in by_year.items()}
        total = sum(year_counts.values())
        alloc = {y: int(n_sample * cnt / total) for y, cnt in year_counts.items()}
        remainder = n_sample - sum(alloc.values())
        for y in sorted(year_counts, key=year_counts.get, reverse=True):
            if remainder <= 0:
                break
            alloc[y] += 1
            remainder -= 1

        sampled = []
        for y in sorted(by_year):
            n_y = min(alloc[y], len(by_year[y]))
            sampled.extend(rng.sample(by_year[y], n_y))

        # Sort by (date, ticker) for deterministic ordering
        events = sorted(sampled, key=lambda e: (e["date"], e["ticker"]))
        log.info(f"Stratified sample: {len(events)} events "
                 f"(seed={args.seed}, allocation={dict(sorted(alloc.items()))})")

    # ── Build work items ──
    work_items = []
    for i, ev in enumerate(events):
        key = (ev["ticker"], ev["date"])
        fp = per_event_params.get(key, hawkes_median)

        # Determine tier from first quote (approximate)
        tier_k = gate3_k.get("wide", DEFAULT_GATE3_K)
        tier = "wide"  # will be refined per-event from spread

        work_items.append({
            "ticker": ev["ticker"],
            "date": ev["date"],
            "mom_pct": ev["mom_pct"],
            "event_idx": i,
            "hawkes_params": fp,
            "rho_E": hawkes_median.get("rho", 0.99),
            "rho": hawkes_median.get("rho", 0.99),
            "q_bar_cfg": q_bar_cfg,
            "gate3_k": DEFAULT_GATE3_K,  # same K for all tiers per Phase C
            "exit1_stop_bps": args.exit1_bps,
            "max_hold_sec": args.max_hold,
            "p_exit3": args.p_exit3,
            "exit2_threshold": exit2_threshold,
            "ofi_norm_threshold": ofi_norm_threshold,
            "min_price": args.min_price,
            "use_setup_filter": not args.no_setup_filter,
            "session_filter": args.session_filter,
            # H2
            "stop_gamma": stop_gamma,
            "stop_min_pct": stop_min_pct,
            "exit2_floor_sec": exit2_floor_sec,
            "sizer_equity": sizer_equity,
            "sizer_cap": sizer_cap,
            "sizer_half_kelly": sizer_half_kelly,
            "sizer_quarter_kelly": sizer_quarter_kelly,
            # J2
            "sell_ratio_threshold": sell_ratio_threshold,
            # J4
            "exit5_enabled": exit5_enabled,
            "exit5_min_hold_sec": exit5_min_hold_sec,
            "exit5_max_hold_sec": exit5_max_hold_sec,
            "exit5_ofi_threshold": exit5_ofi_threshold,
        })

    if args.max_events:
        work_items = work_items[:args.max_events]

    log.info(f"Work items: {len(work_items)}")

    # ── Process in parallel ──
    t0 = time.time()
    all_results = []  # flat list of all result dicts (trades + non-trades)
    status_counts = defaultdict(int)
    events_done = 0

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(_process_event, item): item for item in work_items}
        for future in as_completed(futures):
            try:
                result_list = future.result()
            except Exception as e:
                item = futures[future]
                log.error(f"Worker exception: {item['ticker']} {item['date']}: {e}")
                result_list = [{"ticker": item["ticker"], "date": item["date"],
                                "event_idx": item["event_idx"],
                                "status": "error", "error": str(e)}]

            for result in result_list:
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
    log.info(f"Backtest complete: {events_done} events in {elapsed:.1f}s")
    log.info(f"Status: {dict(status_counts)}")

    # ── Extract trades ──
    trades = [r for r in all_results if r["status"] == "trade"]
    n_events_with_trades = len(set((t["ticker"], t["date"]) for t in trades))
    log.info(f"Trades: {len(trades)} across {n_events_with_trades} events")

    if not trades:
        log.warning("No trades generated — check gate conditions")
        write_json_atomic({"status_counts": dict(status_counts), "n_trades": 0},
                          results_dir / f"backtest_{args.split}_summary.json")
        return

    # ── Compute metrics ──
    metrics = compute_metrics(trades)
    metrics_by_tier = compute_metrics_by_tier(trades)
    wf = walk_forward_bootstrap(trades)

    log.info(f"PF={metrics['profit_factor']:.2f}, Win%={metrics['win_rate']:.1f}%, "
             f"n={metrics['n_trades']}, mean_hold={metrics['mean_hold_sec']:.1f}s")
    log.info(f"Mean PnL: {metrics['mean_pnl_pct']:.2f}%, "
             f"Median: {metrics['median_pnl_pct']:.2f}%")
    log.info(f"Exit breakdown: {metrics['exit_type_breakdown']}")

    # ── Save results ──
    summary = {
        "split": args.split,
        "n_events": len(work_items),
        "n_events_with_trades": n_events_with_trades,
        "status_counts": dict(status_counts),
        "metrics": metrics,
        "metrics_by_tier": metrics_by_tier,
        "walk_forward": wf,
        "parameters": {
            "exit1_stop_bps": args.exit1_bps,
            "max_hold_sec": args.max_hold,
            "gate3_k": DEFAULT_GATE3_K,
            "p_exit3": args.p_exit3,
            "exit2_threshold": exit2_threshold,
            "exit2_floor_sec": exit2_floor_sec,
            "epg_k": EPG_K,
            "epg_tau": EPG_TAU,
            "epg_p": EPG_P,
            "ofi_norm_threshold": ofi_norm_threshold,
            "setup_filter_enabled": not args.no_setup_filter,
            "session_filter": args.session_filter,
            "stop_type": "spread_scaled_pct" if stop_gamma is not None else "fixed_bps",
            "stop_gamma": stop_gamma,
            "stop_min_pct": stop_min_pct,
            "sizer_equity": sizer_equity,
            "sizer_cap": sizer_cap,
        },
    }

    # OFI gate stats
    ofi_norms_at_entry = [t.get("ofi_norm_at_entry", 0.0) for t in trades
                          if "ofi_norm_at_entry" in t]
    if ofi_norms_at_entry:
        ofi_arr = np.array(ofi_norms_at_entry)
        summary["ofi_gate"] = {
            "threshold": ofi_norm_threshold,
            "ofi_norm_at_entry_mean": round(float(np.mean(ofi_arr)), 4),
            "ofi_norm_at_entry_median": round(float(np.median(ofi_arr)), 4),
        }

    write_json_atomic(summary, results_dir / f"backtest_{args.split}_summary.json")
    write_json_atomic(trades, results_dir / f"backtest_{args.split}_trades.json")
    write_json_atomic(all_results, results_dir / f"backtest_{args.split}_all_results.json")

    # ── Plots ──
    plot_equity_curve(trades, results_dir / f"equity_curve_{args.split}.png")
    plot_exit_breakdown(trades, results_dir / f"exit_breakdown_{args.split}.png")
    plot_hold_time_dist(trades, results_dir / f"hold_time_dist_{args.split}.png")
    plot_pnl_by_hour(trades, results_dir / f"pnl_by_hour_{args.split}.png")
    plot_pnl_distribution(trades, results_dir / f"pnl_distribution_{args.split}.png")
    if wf.get("windows"):
        plot_walk_forward(wf, results_dir / f"walk_forward_{args.split}.png")

    log.info("Phase E backtest complete.")


if __name__ == "__main__":
    main()
