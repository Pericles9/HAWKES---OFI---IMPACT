"""
Price Impact Bridge — burst magnitude gate and persistence bridge.

Reformulated 2026-03-21: OFI impact prediction (beta * |OFI|^gamma) replaced
with burst magnitude gate (|dm5| > K * spread AND dollar_vol > V_min) after
R^2 < 0.001 finding on catalyst-driven events.

Gate 3: burst magnitude + activity qualifier
  - |delta_mid_5s| > K_tier * spread(t)
  - dollar_vol > V_min
  - Thresholds calibrated per spread tier from training catalog

perm_frac: exit timing signal (not entry gate)
  - Cov(dm60, dm5) / Var(dm5) per tier
  - perm_frac > 1.0 = momentum amplification -> hold longer

OFI: directional confirmation only (56-60% sign agreement)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from numba import njit


_NS_PER_SECOND = 1_000_000_000

TIERS = ("tight", "medium", "wide")


# -- Result dataclasses -------------------------------------------------------


@dataclass
class TierParams:
    """Fitted parameters for a single spread tier."""
    k_tier: float = 1.0               # spread multiplier for Gate 3
    perm_frac: float = 1.0            # OLS slope dm60 on dm5 (exit timing)
    perm_frac_r2: float = 0.0
    perm_frac_n: int = 0
    pass_rate: float = 0.0            # fraction passing Gate 3
    same_dir_rate: float = 0.0        # same-direction continuation rate
    amplification_rate: float = 0.0   # pf > 1 rate
    n_events: int = 0


@dataclass
class CalibrationResult:
    """Full calibration output across all tiers."""
    tier_params: Dict[str, TierParams] = field(default_factory=dict)
    v_min: float = 0.0                # minimum dollar volume (activity qualifier)
    calibration_date: str = ""
    n_events_total: int = 0
    n_events_success: int = 0
    exit2_threshold: float = 1.0


# -- Numba-compiled helpers ---------------------------------------------------


@njit(cache=True, fastmath=True)
def _compute_spread_derivative(
    quote_timestamps: np.ndarray,  # int64 ns
    bid_prices: np.ndarray,        # float64
    ask_prices: np.ndarray,        # float64
    t_start_ns: np.int64,
    window_ns: np.int64,
    persistence_ns: np.int64,      # 50ms = 50_000_000 ns
) -> float:
    """Compute spread derivative ds/dt at t_start over [t_start, t_start+window].

    Applies persistence filter: only consider quote updates with >= persistence_ns
    gap since the previous accepted update.

    Returns ds/dt in dollars/second, or NaN if insufficient data.
    """
    n = len(quote_timestamps)
    t_end_ns = t_start_ns + window_ns

    first_spread = np.nan
    last_spread = np.nan
    first_time = np.int64(0)
    last_time = np.int64(0)
    last_accepted_ts = np.int64(-persistence_ns - 1)
    n_accepted = 0

    for i in range(n):
        ts = quote_timestamps[i]
        if ts < t_start_ns:
            continue
        if ts > t_end_ns:
            break

        if ts - last_accepted_ts < persistence_ns:
            continue

        spread = ask_prices[i] - bid_prices[i]
        if spread <= 0.0:
            continue

        last_accepted_ts = ts

        if n_accepted == 0:
            first_spread = spread
            first_time = ts
        last_spread = spread
        last_time = ts
        n_accepted += 1

    if n_accepted < 2:
        return np.nan

    dt_sec = float(last_time - first_time) / 1e9
    if dt_sec < 1e-6:
        return np.nan

    return (last_spread - first_spread) / dt_sec


@njit(cache=True, fastmath=True)
def _is_clean_event(
    e_values: np.ndarray,     # float64, E(t) time series
    e_times: np.ndarray,      # float64, seconds from burst
    E_min: float,
    start_sec: float,         # typically 5.0
    end_sec: float,           # typically 60.0
) -> bool:
    """Check if event is clean: E(t) drops below E_min in [start, end]
    and does not recover above E_min before end.

    Returns True if clean (no secondary burst), False if multi-burst.
    """
    n = len(e_values)
    dropped_below = False
    recovered = False

    for i in range(n):
        t = e_times[i]
        if t < start_sec:
            continue
        if t > end_sec:
            break

        if e_values[i] <= E_min:
            dropped_below = True
        elif dropped_below:
            recovered = True
            break

    if not dropped_below:
        return False

    return not recovered


# -- OLS regression helpers ---------------------------------------------------


def ols_slope_r2(x: np.ndarray, y: np.ndarray):
    """OLS slope Cov(y,x)/Var(x) and R^2. Returns (slope, r2, n)."""
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    n = len(x)
    if n < 3:
        return np.nan, np.nan, n

    x_dm = x - x.mean()
    y_dm = y - y.mean()
    var_x = np.dot(x_dm, x_dm)
    if var_x < 1e-30:
        return np.nan, np.nan, n

    cov_xy = np.dot(x_dm, y_dm)
    var_y = np.dot(y_dm, y_dm)

    slope = cov_xy / var_x
    r2 = (cov_xy ** 2) / (var_x * var_y) if var_y > 1e-30 else 0.0
    return slope, r2, n


# -- Main class ---------------------------------------------------------------


class PriceImpactBridge:
    """Burst magnitude gate and persistence bridge, stratified by spread tier.

    Gate 3: |delta_mid_5s| > K_tier * spread AND dollar_vol > V_min
    perm_frac: exit timing signal (higher -> hold longer)

    Interface:
        .check_gate3(delta_mid_5s, spread, dollar_vol, tier) -> bool
        .spread_widening_flag(quotes_ts, bids, asks, t_ns, window_sec) -> bool
        .is_clean_event(e_series, e_times, E_min, ...) -> bool
        .calibrate(...) -> CalibrationResult
        .recalibrate(lookback_days=90) -- stub for Phase E
    """

    def __init__(
        self,
        config_path: str | Path = "config/price_impact_bridge_params.json",
    ):
        self._config_path = Path(config_path)
        self._tier_params: Dict[str, TierParams] = {}
        self._v_min: float = 0.0
        self._loaded = False

        if self._config_path.exists():
            self._load_config()

    def _load_config(self) -> None:
        """Load fitted parameters from config JSON."""
        with open(self._config_path) as f:
            cfg = json.load(f)

        gate3 = cfg.get("gate3", {})
        self._v_min = gate3.get("v_min", 0.0)
        k_tiers = gate3.get("k_tier", {})

        perm_cfg = cfg.get("perm_frac", {})

        for tier in TIERS:
            tp = TierParams()
            tp.k_tier = k_tiers.get(tier, 1.0)
            pc = perm_cfg.get(tier, {})
            tp.perm_frac = pc.get("slope", 1.0)
            tp.perm_frac_r2 = pc.get("r2", 0.0)
            tp.perm_frac_n = pc.get("n_events", 0)
            tp.pass_rate = pc.get("pass_rate", 0.0)
            tp.same_dir_rate = pc.get("same_dir_rate", 0.0)
            tp.amplification_rate = pc.get("amplification_rate", 0.0)
            tp.n_events = pc.get("n_events", 0)
            self._tier_params[tier] = tp

        self._loaded = True

    def check_gate3(
        self,
        delta_mid_5s: float,
        spread: float,
        dollar_vol: float,
        tier: str,
    ) -> bool:
        """Check if Gate 3 (burst magnitude + activity) fires.

        Gate 3 fires when:
            |delta_mid_5s| > K_tier * spread  AND  dollar_vol > V_min

        Args:
            delta_mid_5s: Mid-price change over 5s from burst onset (dollars)
            spread: Current spread at burst time (dollars)
            dollar_vol: Dollar volume proxy (n_trades * q_bar)
            tier: 'tight', 'medium', or 'wide'

        Returns:
            True if Gate 3 fires (entry condition met)
        """
        if spread <= 0.0:
            return False

        tp = self._tier_params.get(tier)
        k = tp.k_tier if tp is not None else 1.0

        magnitude_ok = abs(delta_mid_5s) > k * spread
        activity_ok = dollar_vol >= self._v_min

        return magnitude_ok and activity_ok

    def get_perm_frac(self, tier: str) -> float:
        """Get calibrated perm_frac for a tier (exit timing signal)."""
        tp = self._tier_params.get(tier)
        return tp.perm_frac if tp is not None else 1.0

    def spread_widening_flag(
        self,
        quote_timestamps: np.ndarray,  # int64 ns
        bid_prices: np.ndarray,
        ask_prices: np.ndarray,
        t_ns: int,
        window_sec: float = 10.0,
    ) -> bool:
        """Check if spread is widening in [t, t+window_sec].

        Applies 50ms persistence filter before computing.
        """
        window_ns = np.int64(int(window_sec * _NS_PER_SECOND))
        persistence_ns = np.int64(50_000_000)  # 50ms
        sdot = _compute_spread_derivative(
            quote_timestamps.astype(np.int64),
            bid_prices.astype(np.float64),
            ask_prices.astype(np.float64),
            np.int64(t_ns),
            window_ns,
            persistence_ns,
        )
        if np.isnan(sdot):
            return False
        return sdot > 0.0

    def is_clean_event(
        self,
        e_values: np.ndarray,
        e_times: np.ndarray,
        E_min: float,
        start_sec: float = 5.0,
        end_sec: float = 60.0,
    ) -> bool:
        """Check if event is clean (no secondary burst in measurement window)."""
        return bool(_is_clean_event(
            e_values.astype(np.float64),
            e_times.astype(np.float64),
            float(E_min),
            float(start_sec),
            float(end_sec),
        ))

    def calibrate(
        self,
        delta_mid_5s: np.ndarray,
        delta_mid_60s: np.ndarray,
        spread_at_burst: np.ndarray,    # dollars
        dollar_vol: np.ndarray,
        tiers: np.ndarray,              # string array
        mid_at_burst: np.ndarray,       # for bps conversion
        k_candidates: tuple = (0.5, 1.0, 1.5, 2.0, 3.0),
        v_min_candidates: tuple = (50000, 100000, 200000, 500000),
    ) -> CalibrationResult:
        """Calibrate Gate 3 thresholds and perm_frac per tier.

        Args:
            delta_mid_5s: 5s forward mid change (dollars)
            delta_mid_60s: 60s forward mid change (dollars)
            spread_at_burst: spread at burst time (dollars)
            dollar_vol: n_trades * q_bar per event
            tiers: tier labels per event
            mid_at_burst: mid price at burst (for bps normalization)
            k_candidates: K values to sweep for Gate 3
            v_min_candidates: V_min values to sweep

        Returns:
            CalibrationResult with all fitted parameters
        """
        result = CalibrationResult(
            n_events_total=len(delta_mid_5s),
        )

        # Per-event perm_frac
        with np.errstate(divide='ignore', invalid='ignore'):
            per_event_pf = np.where(
                np.abs(delta_mid_5s) > 1e-10,
                delta_mid_60s / delta_mid_5s,
                np.nan,
            )

        # --- Calibrate V_min (activity qualifier) ---
        # Find V_min that maximizes overall yield across all tiers
        best_v_min = 0.0
        best_v_yield = 0.0

        for v in v_min_candidates:
            act_mask = dollar_vol >= v
            n_pass = np.sum(act_mask)
            if n_pass < 50:
                continue
            pf_pass = per_event_pf[act_mask]
            pf_valid = pf_pass[np.isfinite(pf_pass)]
            if len(pf_valid) < 10:
                continue
            same_dir = np.mean(pf_valid > 0)
            amp = np.mean(pf_valid > 1.0)
            # yield = pass_rate * amplification
            yld = (n_pass / len(dollar_vol)) * amp
            if yld > best_v_yield:
                best_v_yield = yld
                best_v_min = float(v)

        result.v_min = best_v_min
        self._v_min = best_v_min

        # --- Per-tier calibration ---
        for tier in TIERS:
            tier_mask = np.array([t == tier for t in tiers])
            n_tier = int(np.sum(tier_mask))

            tp = TierParams(n_events=n_tier)

            if n_tier < 10:
                result.tier_params[tier] = tp
                continue

            # perm_frac regression (all events in tier, not gated)
            dm5_t = delta_mid_5s[tier_mask]
            dm60_t = delta_mid_60s[tier_mask]
            pf_slope, pf_r2, pf_n = ols_slope_r2(dm5_t, dm60_t)
            tp.perm_frac = pf_slope if np.isfinite(pf_slope) else 1.0
            tp.perm_frac_r2 = pf_r2 if np.isfinite(pf_r2) else 0.0
            tp.perm_frac_n = int(pf_n)

            # Gate 3 threshold sweep
            spread_t = spread_at_burst[tier_mask]
            dv_t = dollar_vol[tier_mask]
            abs_dm5_t = np.abs(dm5_t)
            pf_t = per_event_pf[tier_mask]

            best_k = 1.0
            best_yield = 0.0
            best_pass = 0.0
            best_sd = 0.0
            best_amp = 0.0

            for k in k_candidates:
                # Per-event threshold: k * that event's spread
                thresh = k * spread_t
                gate_mask = (abs_dm5_t > thresh) & (dv_t >= best_v_min)
                n_pass = int(np.sum(gate_mask))
                if n_pass < 5:
                    continue

                pf_gate = pf_t[gate_mask]
                pf_valid = pf_gate[np.isfinite(pf_gate)]
                if len(pf_valid) < 3:
                    continue

                same_dir = float(np.mean(pf_valid > 0))
                amp = float(np.mean(pf_valid > 1.0))
                pass_rate = n_pass / n_tier
                yld = pass_rate * same_dir

                # Select K that maximizes yield with same_dir >= 0.65
                if same_dir >= 0.65 and yld > best_yield:
                    best_yield = yld
                    best_k = k
                    best_pass = pass_rate
                    best_sd = same_dir
                    best_amp = amp

            # If no K meets same_dir >= 0.65, take the one with highest yield
            if best_yield == 0.0:
                for k in k_candidates:
                    thresh = k * spread_t
                    gate_mask = (abs_dm5_t > thresh) & (dv_t >= best_v_min)
                    n_pass = int(np.sum(gate_mask))
                    if n_pass < 5:
                        continue
                    pf_gate = pf_t[gate_mask]
                    pf_valid = pf_gate[np.isfinite(pf_gate)]
                    if len(pf_valid) < 3:
                        continue
                    same_dir = float(np.mean(pf_valid > 0))
                    pass_rate = n_pass / n_tier
                    yld = pass_rate * same_dir
                    if yld > best_yield:
                        best_yield = yld
                        best_k = k
                        best_pass = pass_rate
                        best_sd = same_dir
                        best_amp = float(np.mean(pf_valid > 1.0))

            tp.k_tier = best_k
            tp.pass_rate = best_pass
            tp.same_dir_rate = best_sd
            tp.amplification_rate = best_amp

            result.tier_params[tier] = tp

        self._tier_params = result.tier_params
        self._loaded = True
        return result

    def recalibrate(self, lookback_days: int = 90) -> None:
        """Rolling quarterly recalibration stub. Not required for Phase C."""
        pass

    def save_config(
        self, result: CalibrationResult, path: Optional[Path] = None,
    ) -> dict:
        """Serialize CalibrationResult to the new JSON config schema."""
        out_path = path or self._config_path
        cfg = {
            "calibration_date": result.calibration_date,
            "gate3": {
                "k_tier": {},
                "v_min": result.v_min,
            },
            "perm_frac": {},
            "n_events_total": result.n_events_total,
            "n_events_success": result.n_events_success,
            "exit2_threshold": result.exit2_threshold,
            "notes": "Gate 3 reformulated: burst magnitude + activity qualifier (Phase C iter 2)",
        }

        for tier in TIERS:
            tp = result.tier_params.get(tier)
            if tp is None:
                continue
            cfg["gate3"]["k_tier"][tier] = tp.k_tier
            cfg["perm_frac"][tier] = {
                "slope": tp.perm_frac,
                "r2": tp.perm_frac_r2,
                "n_events": tp.perm_frac_n,
                "pass_rate": tp.pass_rate,
                "same_dir_rate": tp.same_dir_rate,
                "amplification_rate": tp.amplification_rate,
            }

        return cfg
