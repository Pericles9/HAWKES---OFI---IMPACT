#!/usr/bin/env python3
"""
Phase M -- Burst Trajectory & Volume Profile Feature Research
=============================================================
Determines which event-trajectory and volume profile features carry signal
at the burst level (Layer 1 candidates) and whether LVN clearance carries
signal at the entry level (Layer 3 candidate).

Outputs (all under results/phase_m/):
  burst_windows.parquet          -- T1
  burst_profile_states.parquet   -- T2
  burst_features_layer1.parquet  -- T3
  layer1_spearman.json           -- T4
  entry_lvn_features.parquet     -- T5
  layer3_lvn_spearman.json       -- T6
  burst_maturity_breakdown.json  -- T7
  charts/01_layer1_rho_bar.html  -- T4b
  charts/02_lvn_clearance_scatter.html -- T6b
  checkpoint.pkl                 -- single overwritten checkpoint

Usage:
    python -m calibration.phase_m_burst_trajectory                    # full run
    python -m calibration.phase_m_burst_trajectory --max-events 20   # smoke test
    python -m calibration.phase_m_burst_trajectory --resume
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


# ── Constants ─────────────────────────────────────────────────────────────────

PHASE_NAME  = "phase_m_burst_trajectory"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "phase_m"
LOG_DIR     = Path(__file__).resolve().parent.parent / "logs"
CKPT_PATH   = RESULTS_DIR / "checkpoint.pkl"

# EPG (match runner.py exactly)
EPG_K       = 5
EPG_TAU     = 300.0
EPG_P       = 0.65
EPG_WARMUP  = 300.0

# Hawkes (match runner.py exactly)
REFIT_INTERVAL  = 50
COLD_START_SIZE = 1000
REFIT_WINDOW    = 10000
BETA_FIXED      = 0.1
RHO             = 0.99
RHO_E           = 0.99

# Burst window minimum duration
BURST_MIN_SEC = 5.0

# Sampling (same as L3 -- for burst outcomes and LVN feature)
SAMPLE_INTERVAL_SEC = 5.0
SKIP_FIRST_SEC      = 10.0

# Volume profile maturity thresholds
PROFILE_MIN_TRADES  = 500
PROFILE_MIN_SEC     = 600.0   # 10 minutes

# HVN threshold: top 20% of non-zero bucket volumes
HVN_PERCENTILE = 80.0

# Escalation thresholds
HARD_STOP_BURST_NULL_RATE  = 0.30   # T1b
HARD_STOP_FEATURE_NULL     = 0.40   # T3
HARD_STOP_LVN_NULL_RATE    = 0.60   # T5

CHECKPOINT_INTERVAL = 50


# ── Logging ───────────────────────────────────────────────────────────────────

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


# ── Test split assertion ───────────────────────────────────────────────────────

def assert_training_split(events: list[dict], boundary: dict) -> None:
    val_start = boundary["val_split_start_date"]
    violations = [e["date"] for e in events if e["date"] >= val_start]
    if violations:
        raise ValueError(
            f"SPLIT VIOLATION: {len(violations)} events at or after val boundary "
            f"{val_start}. First: {violations[0]}."
        )


# ── Volume profile ─────────────────────────────────────────────────────────────

class VolumeProfile:
    """Running event-anchored volume profile built from T0 ticks.

    Bucket width is set at construction from the first-60s median spread.
    Falls back to 1-cent buckets if fewer than 20 buckets fit the trading range.
    Profile covers a fixed price range; ticks outside the range are clipped to
    the nearest boundary bucket.
    """

    _MIN_BUCKETS = 20
    _FALLBACK_BUCKET = 0.01    # 1 cent

    def __init__(self, t0_mid: float, bucket_width: float):
        # Build a range centred on T0 mid with generous headroom.
        # We use 5 * bucket_width headroom on each side as a starting range,
        # doubling to expand on the fly if price moves outside.
        self._bw = bucket_width
        self._t0_mid = t0_mid
        # Start with 200 buckets centred on T0 mid (expandable)
        n_init = 200
        self._lo = t0_mid - (n_init / 2) * bucket_width
        self.volume = np.zeros(n_init, dtype=np.float64)
        self.n_trades = 0

    @classmethod
    def from_spread(cls, t0_mid: float, median_spread: float) -> "VolumeProfile":
        """Construct from T0 mid and the median spread in first 60s."""
        if median_spread > 0:
            bw = median_spread
        else:
            bw = cls._FALLBACK_BUCKET

        # Check min buckets over a reasonable price range (say 5% of mid)
        price_range = t0_mid * 0.05 if t0_mid > 0 else 1.0
        n_buckets = price_range / bw
        if n_buckets < cls._MIN_BUCKETS:
            bw = cls._FALLBACK_BUCKET

        return cls(t0_mid, bw)

    def _expand_if_needed(self, price: float) -> None:
        """Expand the volume array if price falls outside the current range."""
        n = len(self.volume)
        hi = self._lo + n * self._bw

        # Expand low side
        while price < self._lo:
            extra = max(50, n)
            self.volume = np.concatenate([np.zeros(extra, dtype=np.float64), self.volume])
            self._lo -= extra * self._bw
            n = len(self.volume)

        # Expand high side
        hi = self._lo + n * self._bw
        while price >= hi:
            extra = max(50, n)
            self.volume = np.concatenate([self.volume, np.zeros(extra, dtype=np.float64)])
            n = len(self.volume)
            hi = self._lo + n * self._bw

    def update(self, price: float, size: float) -> None:
        self._expand_if_needed(price)
        bucket = int((price - self._lo) / self._bw)
        bucket = max(0, min(len(self.volume) - 1, bucket))
        self.volume[bucket] += size
        self.n_trades += 1

    def is_mature(self, elapsed_sec: float) -> bool:
        return self.n_trades >= PROFILE_MIN_TRADES and elapsed_sec >= PROFILE_MIN_SEC

    def get_poc(self) -> float:
        if self.n_trades == 0:
            return float("nan")
        poc_bucket = int(np.argmax(self.volume))
        return self._lo + (poc_bucket + 0.5) * self._bw

    def get_shape(self) -> "str | None":
        """P (top-heavy), D (balanced), b (bottom-heavy)."""
        if self.n_trades == 0:
            return None
        total = self.volume.sum()
        if total == 0:
            return None
        n = len(self.volume)
        third = max(1, n // 3)
        low_vol  = self.volume[:third].sum()
        high_vol = self.volume[n - third:].sum()
        if high_vol / total > 0.5:
            return "P"
        if low_vol / total > 0.5:
            return "b"
        return "D"

    def get_poc_distance_pct(self, mid: float) -> float:
        poc = self.get_poc()
        if math.isnan(poc) or poc == 0:
            return float("nan")
        return (mid - poc) / poc

    def get_lvn_clearance_pct(self, mid: float, spread: float) -> "float | None":
        """Distance to nearest HVN above mid, in spread units.

        Returns None when no HVN exists above mid (caller caps at 99th pct).
        Returns nan when spread <= 0 or profile is empty.
        """
        if spread <= 0 or self.n_trades == 0:
            return float("nan")

        non_zero = self.volume[self.volume > 0]
        if len(non_zero) == 0:
            return float("nan")
        hvn_threshold = float(np.percentile(non_zero, HVN_PERCENTILE))

        # First bucket strictly above mid
        first_above = int(math.ceil((mid - self._lo) / self._bw))
        first_above = max(0, first_above)

        for b in range(first_above, len(self.volume)):
            if self.volume[b] >= hvn_threshold:
                hvn_price = self._lo + (b + 0.5) * self._bw
                return (hvn_price - mid) / spread

        return None   # No HVN found above — caller caps at 99th pct


# ── Hawkes replay with refit history ──────────────────────────────────────────

def _hawkes_replay_with_refit_history(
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
    refit_t_list: list,      # appended in place: (t_sec_at_start_of_chunk, n_base)
    cold_start_size: int = COLD_START_SIZE,
    refit_interval: int = REFIT_INTERVAL,
    window_size: int = REFIT_WINDOW,
    beta_fixed: float = BETA_FIXED,
) -> "HawkesParams | None":
    """Hawkes replay with online refitting. Same logic as L3 but also populates
    refit_t_list with (t_sec, n_base) at each refit boundary."""
    N = len(t_sec)
    if N == 0:
        return None

    cold_end = min(cold_start_size, N)

    def _fill(p: HawkesParams, c_start: int, c_end: int) -> None:
        nb = (p.alpha_buy_self + p.alpha_sell_self) / beta_fixed
        n_base_out[c_start:c_end] = nb

    if cold_end < 100:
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
        _fill(_p, 0, N)
        refit_t_list.append((float(t_sec[0]), float(n_base_out[0])))
        return None

    init_arr = np.array([
        init_params_dict["alpha_buy_self"],
        init_params_dict["alpha_sell_self"],
        init_params_dict["mu_buy"],
        init_params_dict["mu_sell"],
    ])
    params = fit_hawkes_forgetting(
        t_sec=t_sec[:cold_end], sides=sides[:cold_end],
        rho=rho, lambda_ref=lambda_ref,
        T=float(t_sec[cold_end - 1]), init_params=init_arr,
        n_restarts=5, beta_fixed=beta_fixed,
    )
    cold_start_params = params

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
                t_sec=t_sec[w_start:c_end], sides=sides[w_start:c_end],
                rho=rho, lambda_ref=lambda_ref,
                prev_params=params, T=float(t_sec[c_end - 1]),
                n_restarts=1, beta_fixed=beta_fixed,
            )

        nb = (params.alpha_buy_self + params.alpha_sell_self) / beta_fixed
        mu_total = max(params.mu_buy + params.mu_sell, 1e-10)
        _fill(params, c_start, c_end)
        refit_t_list.append((float(t_sec[c_start]), nb))

        for i in range(c_start, c_end):
            if i == 0:
                lam_b = params.mu_buy
                lam_s = params.mu_sell
                lam_total = max(lam_b, 0.0) + max(lam_s, 0.0)
                E_val = lam_total / mu_total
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
                lam_b = max(params.mu_buy  + params.alpha_buy_self  * R_buy,  0.0)
                lam_s = max(params.mu_sell + params.alpha_sell_self * R_sell, 0.0)
                lam_total = lam_b + lam_s
                E_val     = lam_total / mu_total
                dt_capped = max(min(dt, 1.0), 1e-12) if dt > 1e-12 else 1e-12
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


# ── Utility functions ──────────────────────────────────────────────────────────

def _find_mid_at_trades(trade_ts, quote_ts, bid, ask):
    n   = len(trade_ts)
    mid = np.empty(n, dtype=np.float64)
    spr = np.empty(n, dtype=np.float64)
    q   = 0
    nq  = len(quote_ts)
    for i in range(n):
        while q < nq - 1 and quote_ts[q + 1] <= trade_ts[i]:
            q += 1
        mid[i] = (bid[q] + ask[q]) / 2.0
        spr[i] = ask[q] - bid[q]
    return mid, spr


def _compute_mfe_mae(trade_ts, k, q_ts, q_mid, mid0, spread0, window_sec=30.0):
    if mid0 <= 0 or len(q_ts) == 0:
        return float("nan"), float("nan")
    t0_ns   = int(trade_ts[k])
    t_lo_ns = t0_ns + int(1.0 * NS_PER_SECOND)
    t_hi_ns = t0_ns + int(window_sec * NS_PER_SECOND)
    if q_ts[-1] < t_hi_ns:
        return float("nan"), float("nan")
    lo = int(np.searchsorted(q_ts, t_lo_ns, side='left'))
    hi = int(np.searchsorted(q_ts, t_hi_ns, side='right'))
    if lo >= hi:
        return float("nan"), float("nan")
    fm = q_mid[lo:hi]
    valid = (fm > 0) & np.isfinite(fm)
    if not valid.any():
        return float("nan"), float("nan")
    fm = fm[valid]
    half_spread_pct = (spread0 / mid0 / 2.0) if mid0 > 0 else 0.0
    mfe = float(np.max(fm)) / mid0 - 1.0 - half_spread_pct
    mae = float(np.min(fm)) / mid0 - 1.0
    return mfe, mae


def _median_spread_first_60s(qd, T_event_ns: int) -> float:
    """Median quoted spread in first 60s after T_event."""
    t_lo = T_event_ns
    t_hi = T_event_ns + int(60 * NS_PER_SECOND)
    mask = (qd.timestamps >= t_lo) & (qd.timestamps <= t_hi)
    if not mask.any():
        return float("nan")
    bid_w = qd.bid_prices[mask]
    ask_w = qd.ask_prices[mask]
    spreads = ask_w - bid_w
    spreads = spreads[(spreads > 0) & np.isfinite(spreads)]
    if len(spreads) == 0:
        return float("nan")
    return float(np.median(spreads))


def _ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    """OLS slope of y ~ x. Returns nan if n < 2."""
    n = len(x)
    if n < 2:
        return float("nan")
    xm = x.mean()
    ym = y.mean()
    ss_xy = float(np.sum((x - xm) * (y - ym)))
    ss_xx = float(np.sum((x - xm) ** 2))
    if ss_xx == 0:
        return float("nan")
    return ss_xy / ss_xx


def _n_base_trend(refit_history: list, up_to_t: float) -> tuple[float, float]:
    """Returns (n_base_trend_slope, n_base_vs_event_mean) up to time up_to_t.

    refit_history: list of (t_sec, n_base) pairs.
    Requires >= 3 refits for slope; mean always uses all refits available.
    """
    past = [(t, nb) for (t, nb) in refit_history if t <= up_to_t]
    if not past:
        return float("nan"), float("nan")
    n_bases = np.array([nb for _, nb in past])
    mean_nb = float(n_bases.mean())
    current_nb = float(past[-1][1])
    nb_vs_mean = current_nb - mean_nb
    if len(past) < 3:
        return float("nan"), nb_vs_mean
    x = np.arange(float(len(n_bases)))
    slope = _ols_slope(x, n_bases)
    return slope, nb_vs_mean


def _cvd_slope_from_t0(sides, sizes, t_sec, t_event_idx, burst_onset_idx):
    """OLS slope of cumulative signed volume vs time from T_event to burst onset."""
    if burst_onset_idx <= t_event_idx + 1:
        return float("nan")
    sl = sides[t_event_idx:burst_onset_idx + 1].astype(np.float64)
    sz = sizes[t_event_idx:burst_onset_idx + 1].astype(np.float64)
    ts = t_sec[t_event_idx:burst_onset_idx + 1]
    sv = sl * sz
    cvd = np.cumsum(sv)
    x   = ts - ts[0]
    return _ols_slope(x, cvd)


# ── Main worker ────────────────────────────────────────────────────────────────

def process_event(args: dict) -> dict:
    """Process one training event.

    Returns dict with:
        status: 'ok' | 'error' | 'skipped' | 'no_tevent' | 'no_pass'
        event_id: str
        burst_records: list of dicts (T1 + T2 + T3)
        lvn_records:   list of dicts (T5)
    """
    ticker    = args["ticker"]
    date      = args["date"]
    mom_pct   = args["mom_pct"]
    fp        = args["hawkes_params"]
    q_bar_cfg = args["q_bar_cfg"]
    event_id  = f"{ticker}_{date}"
    base = {"event_id": event_id, "burst_records": [], "lvn_records": []}

    try:
        # 1. Load data
        td = load_trades(ticker, date, mom_pct)
        if td is None or td.n_trades < 50:
            return {**base, "status": "skipped", "reason": "insufficient_trades"}
        qd = load_quotes(ticker, date, mom_pct)
        if qd is None or qd.n_quotes < 10:
            return {**base, "status": "skipped", "reason": "insufficient_quotes"}

        N = td.n_trades

        # 2. Classify sides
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
        sides = ofi_result.sides   # int8

        # 3. Hawkes replay
        lam_buy_out  = np.zeros(N, dtype=np.float64)
        lam_sell_out = np.zeros(N, dtype=np.float64)
        E_out        = np.zeros(N, dtype=np.float64)
        Edot_out     = np.zeros(N, dtype=np.float64)
        n_base_out   = np.zeros(N, dtype=np.float64)
        refit_history: list = []

        global_lref = fp["mu_buy"] + fp["mu_sell"]
        per_ev_lref = compute_lambda_ref_per_event(ticker, date)
        lambda_ref  = per_ev_lref if (math.isfinite(per_ev_lref) and per_ev_lref > 0) else global_lref

        cold_start_params = _hawkes_replay_with_refit_history(
            t_sec=td.t_sec, sides=sides, rho=RHO, lambda_ref=lambda_ref,
            init_params_dict=fp, rho_E=RHO_E,
            lam_buy_out=lam_buy_out, lam_sell_out=lam_sell_out,
            E_out=E_out, Edot_out=Edot_out, n_base_out=n_base_out,
            refit_t_list=refit_history,
        )
        lambda_hat = lam_buy_out + lam_sell_out

        # 4. EPG replay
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

        epg_states: list = []
        T_event_fired     = False
        T_event_t_sec     = None
        T_event_trade_idx = None
        T_event_ns        = None

        for i in range(N):
            t_ev = anchor.update(lambda_hat[i], td.t_sec[i])
            if t_ev is not None and not T_event_fired:
                gate.activate(t_ev)
                T_event_fired     = True
                T_event_t_sec     = td.t_sec[i]
                T_event_trade_idx = i
                T_event_ns        = int(td.timestamps[i])
            dv = float(td.prices[i]) * float(td.sizes[i])
            gs = gate.update(dv, td.t_sec[i])
            epg_states.append(gs)

        if not T_event_fired:
            return {**base, "status": "no_tevent"}

        # 5. Mid/spread at each trade
        mid_arr, spread_arr = _find_mid_at_trades(
            td.timestamps, qd.timestamps, qd.bid_prices, qd.ask_prices,
        )
        q_mid = (qd.bid_prices + qd.ask_prices) / 2.0

        # 6. Identify burst windows (PASS runs >= BURST_MIN_SEC)
        raw_bursts = []    # (start_idx, end_idx) in trade array
        in_pass = False
        w_start = None
        for i in range(N):
            is_pass = (epg_states[i] == GateState.PASS)
            if is_pass and not in_pass:
                in_pass = True
                w_start = i
            elif not is_pass and in_pass:
                raw_bursts.append((w_start, i - 1))
                in_pass = False
        if in_pass and w_start is not None:
            raw_bursts.append((w_start, N - 1))

        # Filter to BURST_MIN_SEC duration
        bursts = []
        for (bs, be) in raw_bursts:
            dur = td.t_sec[be] - td.t_sec[bs]
            if dur >= BURST_MIN_SEC:
                bursts.append((bs, be))

        if not bursts:
            return {**base, "status": "no_pass"}

        # 7. Volume profile: build median spread from first 60s after T_event
        med_spread = _median_spread_first_60s(qd, T_event_ns)
        if not math.isfinite(med_spread) or med_spread <= 0:
            # Fallback: global median spread
            all_spreads = qd.ask_prices - qd.bid_prices
            pos_spreads = all_spreads[all_spreads > 0]
            med_spread  = float(np.median(pos_spreads)) if len(pos_spreads) > 0 else 0.01

        T0_mid = float(mid_arr[T_event_trade_idx]) if mid_arr[T_event_trade_idx] > 0 else float(np.nanmean(mid_arr))
        profile = VolumeProfile.from_spread(T0_mid, med_spread)

        # Pre-compute LVN sample points ordered by trade index so we can process
        # them in the main loop as the profile updates.  Each entry is:
        #   (burst_idx, trade_idx_k, mfe_30s, log1p_mfe)
        # mfe is computed now (uses future quotes, not profile) so we can store it.
        lvn_sample_queue: list = []   # sorted by trade_idx_k ascending
        for b_idx, (bs, be) in enumerate(bursts):
            t_pw_start  = td.t_sec[bs]
            t_pw_end    = td.t_sec[be]
            t_sample_lo = t_pw_start + SKIP_FIRST_SEC
            if t_sample_lo >= t_pw_end:
                continue
            t_samps = np.arange(t_sample_lo, t_pw_end + 1e-9, SAMPLE_INTERVAL_SEC)
            for t_s in t_samps:
                k = int(np.searchsorted(td.t_sec, t_s, side='right')) - 1
                if k < bs or k > be:
                    continue
                if epg_states[k] != GateState.PASS:
                    continue
                m0 = float(mid_arr[k])
                s0 = float(spread_arr[k])
                if m0 <= 0 or s0 <= 0:
                    continue
                mfe, _ = _compute_mfe_mae(td.timestamps, k, qd.timestamps, q_mid, m0, s0)
                log1p = float(math.log1p(max(mfe, 0.0))) if math.isfinite(mfe) else float("nan")
                lvn_sample_queue.append((b_idx, k, m0, s0, float(mfe), log1p))

        lvn_sample_queue.sort(key=lambda x: x[1])  # sort by trade idx
        lvn_ptr = 0

        # 8. Single pass through trades from T_event to end.
        #    Profile updates incrementally; LVN is sampled at the correct trade index.
        epg_pass_time  = 0.0
        epg_flip_count = 0
        prev_state_pass = False
        event_high_so_far = T0_mid

        completed_burst_outcomes: list[float] = []
        burst_records = []
        lvn_records   = []
        next_burst_idx = 0
        prev_t = T_event_t_sec

        for i in range(T_event_trade_idx, N):
            # Update profile with this trade (profile state is now "at or after trade i")
            profile.update(float(td.prices[i]), float(td.sizes[i]))

            t_now = td.t_sec[i]
            cur_pass = (epg_states[i] == GateState.PASS)

            dt = t_now - prev_t
            if dt < 0:
                dt = 0.0
            if i > T_event_trade_idx and prev_state_pass:
                epg_pass_time += dt
            if i > T_event_trade_idx and prev_state_pass and not cur_pass:
                epg_flip_count += 1
            prev_state_pass = cur_pass
            prev_t = t_now

            mid_i = float(mid_arr[i])
            if mid_i > event_high_so_far:
                event_high_so_far = mid_i

            # ── LVN sample points at this trade index ──
            # Profile now includes all trades through i, so LVN is correct.
            while lvn_ptr < len(lvn_sample_queue) and lvn_sample_queue[lvn_ptr][1] == i:
                _, k, m0, s0, mfe, log1p = lvn_sample_queue[lvn_ptr]
                elapsed_k = t_now - T_event_t_sec
                mature_k  = profile.is_mature(elapsed_k)
                if mature_k:
                    lvn_raw = profile.get_lvn_clearance_pct(m0, s0)
                    if lvn_raw is None:
                        lvn_val       = float("nan")  # no HVN above; capped post-hoc
                        lvn_above_all = True
                    else:
                        lvn_val       = float(lvn_raw)
                        lvn_above_all = False
                else:
                    lvn_val       = float("nan")
                    lvn_above_all = False
                lvn_records.append({
                    "event_id":          event_id,
                    "ticker":            ticker,
                    "date":              date,
                    "sample_t_sec":      t_now,
                    "profile_mature":    mature_k,
                    "lvn_clearance_pct": lvn_val,
                    "lvn_above_all_hvn": lvn_above_all,
                    "mfe_30s":           mfe,
                    "log1p_mfe":         log1p,
                })
                lvn_ptr += 1

            # ── Burst onset: collect T1/T2/T3 features ──
            if next_burst_idx < len(bursts):
                burst_start_idx, burst_end_idx = bursts[next_burst_idx]

                if i == burst_start_idx:
                    burst_dur        = td.t_sec[burst_end_idx] - t_now
                    elapsed_since_t0 = t_now - T_event_t_sec
                    total_elapsed    = elapsed_since_t0 if elapsed_since_t0 > 0 else 1.0
                    epg_pass_frac    = epg_pass_time / total_elapsed

                    nb_trend, nb_vs_mean = _n_base_trend(refit_history, t_now)

                    n_prior = len(completed_burst_outcomes)
                    prior_mfe_mean = (
                        float(np.mean(completed_burst_outcomes))
                        if n_prior >= 1 else float("nan")
                    )
                    prior_success_rate = (
                        float(np.mean([x > 0 for x in completed_burst_outcomes]))
                        if n_prior >= 2 else float("nan")
                    )

                    denom = event_high_so_far - T0_mid
                    price_retention = (
                        (mid_i - T0_mid) / denom
                        if (denom > 1e-10 and mid_i > 0) else float("nan")
                    )

                    cvd_slope = _cvd_slope_from_t0(
                        sides, td.sizes, td.t_sec, T_event_trade_idx, i
                    )

                    # Profile at burst onset (includes trades through burst_start_idx)
                    is_mature = profile.is_mature(elapsed_since_t0)
                    shape     = profile.get_shape() if is_mature else None
                    poc_dist  = (
                        profile.get_poc_distance_pct(mid_i) if is_mature
                        else float("nan")
                    )

                    # Burst outcome: mean MFE of pre-computed sample points in this burst
                    burst_mfe_vals  = []
                    burst_n_entries = 0
                    for (b_idx2, k2, m02, s02, mfe2, _) in lvn_sample_queue:
                        if b_idx2 != next_burst_idx:
                            continue
                        burst_n_entries += 1
                        if math.isfinite(mfe2):
                            burst_mfe_vals.append(mfe2)
                    burst_mean_mfe = (
                        float(np.mean(burst_mfe_vals))
                        if burst_mfe_vals else float("nan")
                    )

                    burst_records.append({
                        "event_id":               event_id,
                        "ticker":                 ticker,
                        "date":                   date,
                        "burst_idx":              next_burst_idx,
                        "burst_start_t_sec":      t_now,
                        "burst_end_t_sec":        float(td.t_sec[burst_end_idx]),
                        "burst_duration_sec":     float(burst_dur),
                        "elapsed_since_t0_sec":   float(elapsed_since_t0),
                        "n_entries":              burst_n_entries,
                        "mean_mfe_30s":           burst_mean_mfe,
                        "profile_mature":         is_mature,
                        "profile_shape":          shape,
                        "poc_distance_pct":       poc_dist,
                        "epg_pass_fraction":      float(epg_pass_frac),
                        "epg_flip_count":         int(epg_flip_count),
                        "n_base_trend":           float(nb_trend),
                        "n_base_vs_event_mean":   float(nb_vs_mean),
                        "prior_burst_mfe_mean":   float(prior_mfe_mean),
                        "prior_burst_success_rate": float(prior_success_rate),
                        "price_retention":        float(price_retention),
                        "cvd_slope_T0":           float(cvd_slope),
                    })

                    if math.isfinite(burst_mean_mfe):
                        completed_burst_outcomes.append(burst_mean_mfe)
                    next_burst_idx += 1

        return {
            **base,
            "status":        "ok",
            "burst_records": burst_records,
            "lvn_records":   lvn_records,
            "n_bursts":      len(burst_records),
        }

    except Exception as e:
        return {
            **base,
            "status":    "error",
            "error":     str(e),
            "traceback": traceback.format_exc(),
        }


# ── I/O helpers ───────────────────────────────────────────────────────────────

def _write_parquet_atomic(records: list[dict], output_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table    = pa.Table.from_pylist(records)
    tmp_path = output_path.with_suffix(".tmp.parquet")
    pq.write_table(table, str(tmp_path), row_group_size=100_000)
    os.replace(str(tmp_path), str(output_path))
    log.info(f"Written: {output_path} ({len(records):,} rows)")


def _write_json_atomic(data: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".tmp.json")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(str(tmp), str(output_path))
    log.info(f"Written: {output_path}")


def _save_checkpoint(state: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CKPT_PATH.with_suffix(".tmp.pkl")
    with open(tmp, "wb") as f:
        pickle.dump(state, f)
    os.replace(str(tmp), str(CKPT_PATH))
    log.info(f"Checkpoint saved ({state['completed']} events)")


def _load_checkpoint() -> "dict | None":
    if not CKPT_PATH.exists():
        return None
    with open(CKPT_PATH, "rb") as f:
        state = pickle.load(f)
    log.info(f"Resuming from checkpoint: event {state['completed']}")
    return state


# ── Spearman analysis ─────────────────────────────────────────────────────────

def _spearman_with_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict:
    """Spearman rho with bootstrap 95% CI."""
    from scipy.stats import spearmanr
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = len(x)
    if n < 10:
        return {"n": n, "rho": float("nan"), "p": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    rho, p = spearmanr(x, y)
    rng = np.random.default_rng(seed)
    boot_rhos = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r, _ = spearmanr(x[idx], y[idx])
        boot_rhos.append(r)
    ci_lo = float(np.percentile(boot_rhos, 2.5))
    ci_hi = float(np.percentile(boot_rhos, 97.5))
    return {"n": int(n), "rho": float(rho), "p": float(p), "ci_lo": ci_lo, "ci_hi": ci_hi}


def run_spearman_layer1(burst_records: list[dict]) -> dict:
    """T4: Spearman rho for each Layer 1 feature vs mean_mfe_30s."""
    features = [
        "epg_pass_fraction", "epg_flip_count", "n_base_trend",
        "n_base_vs_event_mean", "prior_burst_mfe_mean", "prior_burst_success_rate",
        "price_retention", "cvd_slope_T0", "poc_distance_pct",
    ]
    # profile_shape is categorical -- skip Spearman; include profile_mature as a flag

    outcome = np.array([r["mean_mfe_30s"] for r in burst_records], dtype=np.float64)
    results = {}
    for feat in features:
        vals = np.array([r[feat] for r in burst_records], dtype=np.float64)
        results[feat] = _spearman_with_ci(vals, outcome)

    # profile_shape: encode P=1, D=0, b=-1, None=nan
    shape_map = {"P": 1.0, "D": 0.0, "b": -1.0, None: float("nan")}
    shape_vals = np.array(
        [shape_map.get(r["profile_shape"], float("nan")) for r in burst_records],
        dtype=np.float64,
    )
    results["profile_shape_encoded"] = _spearman_with_ci(shape_vals, outcome)

    return results


def run_spearman_lvn(lvn_records: list[dict]) -> dict:
    """T6: Spearman rho for lvn_clearance_pct vs log1p(MFE_30s)."""
    # Cap lvn_above_all at 99th pct of observed lvn_clearance_pct
    lvn_vals  = np.array([r["lvn_clearance_pct"] for r in lvn_records], dtype=np.float64)
    above_all = np.array([r["lvn_above_all_hvn"] for r in lvn_records], dtype=bool)

    finite_lvn = lvn_vals[np.isfinite(lvn_vals)]
    cap_val    = float(np.percentile(finite_lvn, 99)) if len(finite_lvn) > 0 else 1.0
    lvn_vals[above_all] = cap_val
    log.info(f"LVN clearance cap (99th pct): {cap_val:.4f}")

    log1p_mfe = np.array([r["log1p_mfe"] for r in lvn_records], dtype=np.float64)
    result    = _spearman_with_ci(lvn_vals, log1p_mfe)
    result["cap_value"] = cap_val
    return result


# ── Charts ────────────────────────────────────────────────────────────────────

def _chart_layer1_rho(spearman_results: dict, charts_dir: Path) -> None:
    import plotly.graph_objects as go
    charts_dir.mkdir(parents=True, exist_ok=True)

    items = sorted(spearman_results.items(), key=lambda x: x[1]["rho"], reverse=True)
    labels = [k for k, _ in items]
    rhos   = [v["rho"] for _, v in items]
    ci_lo  = [v["rho"] - v["ci_lo"] for _, v in items]
    ci_hi  = [v["ci_hi"] - v["rho"] for _, v in items]
    colors = ["green" if abs(r) > 0.15 else "grey" for r in rhos]

    fig = go.Figure(go.Bar(
        x=rhos, y=labels, orientation="h",
        error_x=dict(type="data", symmetric=False, array=ci_hi, arrayminus=ci_lo),
        marker_color=colors,
    ))
    fig.update_layout(
        title="Layer 1 Feature Spearman rho vs burst mean_mfe_30s",
        xaxis_title="Spearman rho",
        height=500,
        template="plotly_white",
    )
    out = charts_dir / "01_layer1_rho_bar.html"
    fig.write_html(str(out))
    log.info(f"Chart written: {out}")


def _chart_lvn_scatter(lvn_records: list[dict], charts_dir: Path) -> None:
    import plotly.graph_objects as go

    charts_dir.mkdir(parents=True, exist_ok=True)

    lvn_vals  = np.array([r["lvn_clearance_pct"] for r in lvn_records], dtype=np.float64)
    above_all = np.array([r["lvn_above_all_hvn"] for r in lvn_records], dtype=bool)
    log1p_mfe = np.array([r["log1p_mfe"] for r in lvn_records], dtype=np.float64)

    finite_lvn = lvn_vals[np.isfinite(lvn_vals)]
    cap_val    = float(np.percentile(finite_lvn, 99)) if len(finite_lvn) > 0 else 1.0
    lvn_vals[above_all] = cap_val

    mask = np.isfinite(lvn_vals) & np.isfinite(log1p_mfe)
    x, y = lvn_vals[mask], log1p_mfe[mask]

    # Subsample for render
    rng = np.random.default_rng(42)
    if len(x) > 50_000:
        idx = rng.choice(len(x), 50_000, replace=False)
        x, y = x[idx], y[idx]

    # LOWESS
    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess as sm_lowess
        x_sorted = np.sort(x)
        sm_out   = sm_lowess(y[np.argsort(x)], x_sorted, frac=0.15, return_sorted=True)
        lx, ly   = sm_out[:, 0], sm_out[:, 1]
        has_lowess = True
    except Exception:
        has_lowess = False

    fig = go.Figure()
    fig.add_trace(go.Scattergl(
        x=x, y=y, mode="markers",
        marker=dict(size=3, opacity=0.3, color="steelblue"),
        name="entries",
    ))
    if has_lowess:
        fig.add_trace(go.Scatter(
            x=lx, y=ly, mode="lines",
            line=dict(color="red", width=2),
            name="LOWESS",
        ))
    fig.update_layout(
        title="LVN clearance vs log1p(MFE_30s)",
        xaxis_title="lvn_clearance_pct (spread units)",
        yaxis_title="log1p(MFE_30s)",
        template="plotly_white",
    )
    out = charts_dir / "02_lvn_clearance_scatter.html"
    fig.write_html(str(out))
    log.info(f"Chart written: {out}")


# ── Burst maturity breakdown (T7) ─────────────────────────────────────────────

def compute_maturity_breakdown(burst_records: list[dict]) -> dict:
    mature   = [r for r in burst_records if r["profile_mature"]]
    immature = [r for r in burst_records if not r["profile_mature"]]

    def _stats(recs):
        if not recs:
            return {"n": 0, "mean_outcome": float("nan"), "null_outcome_rate": float("nan"),
                    "mean_n_entries": float("nan")}
        outcomes = [r["mean_mfe_30s"] for r in recs]
        finite   = [v for v in outcomes if math.isfinite(v)]
        null_rate = 1 - len(finite) / max(len(outcomes), 1)
        mean_out  = float(np.mean(finite)) if finite else float("nan")
        n_ent = [r["n_entries"] for r in recs]
        return {
            "n": len(recs),
            "mean_outcome": mean_out,
            "null_outcome_rate": null_rate,
            "mean_n_entries": float(np.mean(n_ent)),
        }

    return {
        "mature":   _stats(mature),
        "immature": _stats(immature),
    }


# ── Hard stop checks ──────────────────────────────────────────────────────────

def check_t1b(burst_records: list[dict]) -> list[str]:
    total = len(burst_records)
    if total == 0:
        return ["HARD STOP T1b: zero burst windows extracted"]
    null_outcome = sum(1 for r in burst_records if not math.isfinite(r["mean_mfe_30s"]))
    null_rate = null_outcome / total
    log.info(f"T1b: {total} burst windows, null outcome rate={null_rate:.1%}")
    if null_rate > HARD_STOP_BURST_NULL_RATE:
        return [f"HARD STOP T1b: null outcome rate {null_rate:.1%} > {HARD_STOP_BURST_NULL_RATE:.1%}"]
    return []


def check_t3_null_rates(burst_records: list[dict]) -> list[str]:
    features = [
        "epg_pass_fraction", "epg_flip_count", "n_base_trend",
        "n_base_vs_event_mean", "prior_burst_mfe_mean", "prior_burst_success_rate",
        "price_retention", "cvd_slope_T0",
    ]
    # These features are structurally null for early bursts (cold-start requirement).
    # High null rates are expected, not indicative of an error.
    COLD_START_EXEMPT = {"prior_burst_mfe_mean", "prior_burst_success_rate"}
    total = len(burst_records)
    violations = []
    for feat in features:
        n_null = sum(
            1 for r in burst_records
            if r.get(feat) is None or not math.isfinite(float(r[feat]))
        )
        rate = n_null / max(total, 1)
        tag  = " [cold-start exempt]" if feat in COLD_START_EXEMPT else ""
        log.info(f"T3 null rate: {feat}={rate:.1%}{tag}")
        if rate > HARD_STOP_FEATURE_NULL and feat not in COLD_START_EXEMPT:
            violations.append(
                f"HARD STOP T3: feature '{feat}' null rate {rate:.1%} > {HARD_STOP_FEATURE_NULL:.1%}"
            )
    return violations


def check_t5_null_rate(lvn_records: list[dict]) -> list[str]:
    total = len(lvn_records)
    # Null means: immature profile (lvn_clearance_pct is nan AND lvn_above_all_hvn is False)
    # "above all HVN" cases are not null -- they get capped at 99th pct post-hoc.
    n_null = sum(
        1 for r in lvn_records
        if (r.get("lvn_clearance_pct") is None
            or not math.isfinite(float(r["lvn_clearance_pct"])))
        and not r.get("lvn_above_all_hvn", False)
    )
    null_rate = n_null / max(total, 1)
    log.info(f"T5: {total} LVN records, null rate={null_rate:.1%}")
    if null_rate > HARD_STOP_LVN_NULL_RATE:
        return [f"HARD STOP T5: lvn_clearance_pct null rate {null_rate:.1%} > {HARD_STOP_LVN_NULL_RATE:.1%}"]
    return []


# ── Main ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Phase M: burst trajectory analysis")
    p.add_argument("--max-events", type=int, default=None)
    p.add_argument("--workers",    type=int, default=5)
    p.add_argument("--resume",     action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load configs
    with open(CONFIG_DIR / "holdout_boundary.json") as f:
        boundary = json.load(f)
    with open(CONFIG_DIR / "hawkes_params.json") as f:
        hawkes_params = json.load(f)
    with open(CONFIG_DIR / "q_bar_tiers.json") as f:
        q_bar_cfg = json.load(f)

    # Training events only
    val_start  = boundary["val_split_start_date"]
    all_events = list_events(min_mom=50.0, require_date=True)
    events     = [e for e in all_events if e["date"] < val_start]
    assert_training_split(events, boundary)

    if args.max_events:
        events = events[:args.max_events]
    log.info(f"Training events: {len(events):,}")

    # Checkpoint resume
    start_idx     = 0
    all_bursts    = []
    all_lvn       = []
    n_errors      = 0

    if args.resume:
        ckpt = _load_checkpoint()
        if ckpt:
            start_idx  = ckpt["completed"]
            all_bursts = ckpt["all_bursts"]
            all_lvn    = ckpt["all_lvn"]
            n_errors   = ckpt["n_errors"]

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
        futures = {executor.submit(process_event, item): item for item in work_items}

        for future in as_completed(futures):
            item    = futures[future]
            ev_id   = f"{item['ticker']}_{item['date']}"
            completed += 1

            try:
                result = future.result()
            except Exception as e:
                log.error(f"Worker exception for {ev_id}: {e}", exc_info=True)
                n_errors += 1
                result = {"status": "error", "event_id": ev_id,
                          "burst_records": [], "lvn_records": [], "error": str(e)}

            status = result.get("status", "unknown")
            if status == "ok":
                all_bursts.extend(result["burst_records"])
                all_lvn.extend(result["lvn_records"])
                log.info(
                    f"[{completed}/{total}] {ev_id} | "
                    f"bursts={result.get('n_bursts', 0)} | "
                    f"total_bursts={len(all_bursts):,}"
                )
            elif status == "error":
                n_errors += 1
                log.error(
                    f"[{completed}/{total}] {ev_id} | ERROR: "
                    f"{result.get('error', '')} | "
                    f"{result.get('traceback', '')[:300]}"
                )
            else:
                log.info(f"[{completed}/{total}] {ev_id} | {status}")

            if completed % 100 == 0:
                elapsed = time.time() - t_start
                rate    = max((completed - start_idx) / elapsed, 1e-9)
                eta     = (total - completed) / rate / 3600.0
                log.info(
                    f"Progress {completed}/{total} ({100*completed/total:.1f}%) | "
                    f"bursts={len(all_bursts):,} | errors={n_errors} | ETA={eta:.1f}h"
                )

            if completed % CHECKPOINT_INTERVAL == 0:
                _save_checkpoint({
                    "completed": completed, "all_bursts": all_bursts,
                    "all_lvn": all_lvn, "n_errors": n_errors,
                })

    log.info(f"Run complete. Bursts: {len(all_bursts):,} | LVN entries: {len(all_lvn):,} | errors: {n_errors}")

    # ── T1b hard stop ──
    t1b_violations = check_t1b(all_bursts)
    if t1b_violations:
        for v in t1b_violations:
            log.error(v)
            print(v)
        print("ESCALATION T1b: post null rate and await instruction.")
        return 1

    # ── T3 null rate hard stop ──
    t3_violations = check_t3_null_rates(all_bursts)
    if t3_violations:
        for v in t3_violations:
            log.error(v)
            print(v)
        print("ESCALATION T3: post per-feature null rates and await instruction.")
        return 1

    # ── Write T1 / T2 / T3 parquets ──
    burst_cols_t1 = ["event_id", "ticker", "date", "burst_idx",
                     "burst_start_t_sec", "burst_end_t_sec", "burst_duration_sec",
                     "n_entries", "mean_mfe_30s"]
    burst_cols_t2 = ["event_id", "ticker", "date", "burst_idx",
                     "elapsed_since_t0_sec", "profile_mature", "profile_shape", "poc_distance_pct"]
    burst_cols_t3 = ["event_id", "ticker", "date", "burst_idx",
                     "epg_pass_fraction", "epg_flip_count", "n_base_trend",
                     "n_base_vs_event_mean", "prior_burst_mfe_mean", "prior_burst_success_rate",
                     "price_retention", "cvd_slope_T0", "profile_shape", "poc_distance_pct",
                     "mean_mfe_30s"]

    _write_parquet_atomic(
        [{k: r[k] for k in burst_cols_t1} for r in all_bursts],
        RESULTS_DIR / "burst_windows.parquet",
    )
    _write_parquet_atomic(
        [{k: r[k] for k in burst_cols_t2} for r in all_bursts],
        RESULTS_DIR / "burst_profile_states.parquet",
    )
    _write_parquet_atomic(
        [{k: r[k] for k in burst_cols_t3} for r in all_bursts],
        RESULTS_DIR / "burst_features_layer1.parquet",
    )

    # ── T4: Spearman Layer 1 ──
    layer1_results = run_spearman_layer1(all_bursts)
    _write_json_atomic(layer1_results, RESULTS_DIR / "layer1_spearman.json")

    # ── T5: LVN null rate check ──
    t5_violations = check_t5_null_rate(all_lvn)
    if t5_violations:
        for v in t5_violations:
            log.error(v)
            print(v)
        print("ESCALATION T5: post null rate breakdown and await instruction.")
        return 1

    # ── Write T5 parquet ──
    _write_parquet_atomic(all_lvn, RESULTS_DIR / "entry_lvn_features.parquet")

    # ── T6: Spearman LVN ──
    lvn_result = run_spearman_lvn(all_lvn)
    _write_json_atomic({"lvn_clearance_pct": lvn_result}, RESULTS_DIR / "layer3_lvn_spearman.json")

    # ── T7: Maturity breakdown ──
    maturity = compute_maturity_breakdown(all_bursts)
    _write_json_atomic(maturity, RESULTS_DIR / "burst_maturity_breakdown.json")

    # ── Charts ──
    charts_dir = RESULTS_DIR / "charts"
    try:
        _chart_layer1_rho(layer1_results, charts_dir)
    except Exception as e:
        log.warning(f"Chart 01 failed: {e}")
    try:
        _chart_lvn_scatter(all_lvn, charts_dir)
    except Exception as e:
        log.warning(f"Chart 02 failed: {e}")

    # ── Summary ──
    null_outcome_n    = sum(1 for r in all_bursts if not math.isfinite(r["mean_mfe_30s"]))
    null_outcome_rate = null_outcome_n / max(len(all_bursts), 1)
    n_events_ok       = len(set(r["event_id"] for r in all_bursts))

    print(f"\nPhase M complete:")
    print(f"  Burst windows:       {len(all_bursts):,}")
    print(f"  Null outcome bursts: {null_outcome_n:,} ({null_outcome_rate:.1%})")
    print(f"  LVN entry samples:   {len(all_lvn):,}")
    print(f"  Events with data:    {n_events_ok} / {total}")
    print(f"  Errors:              {n_errors} ({n_errors/max(total,1):.1%})")
    print(f"\nLayer 1 Spearman rho (burst level):")
    for feat, res in sorted(layer1_results.items(), key=lambda x: abs(x[1]["rho"]), reverse=True):
        flag = " *" if abs(res["rho"]) > 0.15 else ""
        print(f"  {feat:35s}: rho={res['rho']:+.4f}  p={res['p']:.2e}  n={res['n']:,}{flag}")
    print(f"\nLayer 3 LVN clearance:")
    lv = lvn_result
    print(f"  lvn_clearance_pct: rho={lv['rho']:+.4f}  p={lv['p']:.2e}  n={lv['n']:,}")
    print(f"  Output: {RESULTS_DIR}/")

    return 0


if __name__ == "__main__":
    sys.exit(main())
