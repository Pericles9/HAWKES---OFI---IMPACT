"""Phase T notebook helpers — tick-level replay with intensity split,
plus a pure EXIT_D simulator for hand-tuning.

This is a notebook helper, not a production module. It reuses the
cold-start + refit + EPG activation sequence from
`backtest.runner_screening_only` by importing the underlying engine
helpers directly — it does not re-implement the Hawkes logic.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.schemas.mom_db import CONFIG_DIR
from data.loaders.trades import (
    load_trades, list_events, compute_lambda_ref_per_event,
)
from data.loaders.quotes import load_quotes
from core.ofi.trade_ofi import compute_trade_ofi
from core.events.event_anchor import EventAnchor
from core.events.participation_gate import ParticipationGate, GateState

# Reuse the production Hawkes refit machinery — same call path used by
# runner_screening_only.py
from backtest.runner import _hawkes_replay_with_refit


# ── EPG params (must match Phase S) ────────────────────────────────────

_EPG_K = 5
_EPG_TAU = 300.0
_EPG_P = 0.65
_EPG_WARMUP = 300.0

_STATE_NUM = {
    GateState.INACTIVE: 0,
    GateState.WARMUP: 1,
    GateState.PASS: 2,
    GateState.FAIL: 3,
}


# ── Result containers ──────────────────────────────────────────────────


@dataclass
class EventReplay:
    """Per-tick replay output for one event."""
    timestamps_ns: np.ndarray
    prices: np.ndarray
    sides: np.ndarray
    lambda_buy: np.ndarray
    lambda_sell: np.ndarray
    intensity_ratio: np.ndarray
    epg_state: np.ndarray
    pass_window_open_ts: np.ndarray
    pass_window_close_ts: np.ndarray
    t_event_ns: Optional[int]


@dataclass
class ExitDSimulation:
    """One row per Phase S trade in the event."""
    trade_seq: np.ndarray
    entry_idx: np.ndarray
    entry_ts: np.ndarray
    entry_price: np.ndarray
    original_exit_idx: np.ndarray
    original_exit_ts: np.ndarray
    original_exit_price: np.ndarray
    original_pnl_pct: np.ndarray

    exit_d_would_fire: np.ndarray
    exit_d_idx: np.ndarray
    exit_d_ts: np.ndarray
    exit_d_price: np.ndarray
    exit_d_pnl_pct: np.ndarray
    exit_d_reason: np.ndarray


# ── Hawkes + EPG replay ────────────────────────────────────────────────


def _resolve_mom_pct(ticker: str, date: str) -> float:
    for ev in list_events(min_mom=0.0, require_date=True):
        if ev["ticker"] == ticker and ev["date"] == date:
            return ev["mom_pct"]
    raise FileNotFoundError(f"No event in catalog for {ticker} {date}")


def replay_event_with_intensity(
    ticker: str,
    date: str,
    mom_folder: Optional[str] = None,
) -> EventReplay:
    """Replay Hawkes + EPG on one event, exposing per-tick lambda_buy / lambda_sell.

    Reuses the cold-start MLE → online refit → EPG activation sequence from
    `backtest/runner_screening_only.py`. Imports the underlying engine helper
    rather than re-implementing the Hawkes logic.

    `mom_folder` is accepted for API compatibility but the actual path is
    resolved from the event catalog (the runner has its own lookup).
    """
    mom_pct = _resolve_mom_pct(ticker, date)

    # ── Load data ──
    td = load_trades(ticker, date, mom_pct)
    qd = load_quotes(ticker, date, mom_pct)
    if td.n_trades < 30 or qd.n_quotes < 10:
        raise ValueError(
            f"insufficient data for {ticker} {date}: "
            f"{td.n_trades} trades, {qd.n_quotes} quotes"
        )

    # ── Hawkes config ──
    with open(CONFIG_DIR / "hawkes_params.json") as f:
        hawkes_median = json.load(f)
    with open(CONFIG_DIR / "q_bar_tiers.json") as f:
        q_bar_cfg = json.load(f)

    fp = hawkes_median
    phase_a_path = (
        Path(__file__).resolve().parent.parent
        / "results" / "phase_a" / "production_fit_results.json"
    )
    if phase_a_path.exists():
        with open(phase_a_path) as f:
            phase_a_results = json.load(f)
        for r in phase_a_results:
            if (r.get("status") == "success" and r.get("ticker") == ticker
                    and r.get("date") == date and "final_params" in r):
                fp = r["final_params"]
                break

    rho = hawkes_median.get("rho", 0.99)
    rho_E = rho

    # ── Lee-Ready sides ──
    tier_qbar = q_bar_cfg.get("wide", {}).get("median", 250.0)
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

    # ── Hawkes replay with online refit ──
    N = td.n_trades
    lam_buy_out = np.zeros(N, dtype=np.float64)
    lam_sell_out = np.zeros(N, dtype=np.float64)
    E_out = np.zeros(N, dtype=np.float64)
    Edot_out = np.zeros(N, dtype=np.float64)
    n_base_out = np.zeros(N, dtype=np.float64)

    global_lambda_ref = fp["mu_buy"] + fp["mu_sell"]
    per_event_lref = compute_lambda_ref_per_event(ticker, date)
    lambda_ref = (per_event_lref
                  if (not math.isnan(per_event_lref) and per_event_lref > 0)
                  else global_lambda_ref)

    cold_start_params = _hawkes_replay_with_refit(
        t_sec=td.t_sec, sides=sides,
        rho=rho, lambda_ref=lambda_ref,
        init_params=fp, rho_E=rho_E,
        lam_buy_out=lam_buy_out, lam_sell_out=lam_sell_out,
        E_out=E_out, Edot_out=Edot_out, n_base_out=n_base_out,
    )
    lambda_hat = lam_buy_out + lam_sell_out

    # ── EPG replay ──
    global_lref_epg = fp["mu_buy"] + fp["mu_sell"]
    anchor = EventAnchor(lambda_ref=global_lref_epg, k_multiplier=_EPG_K)
    if cold_start_params is not None:
        lref_epg = cold_start_params.mu_buy + cold_start_params.mu_sell
        if lref_epg > 0:
            anchor.set_lambda_ref(lref_epg)
    gate = ParticipationGate(
        half_life_seconds=_EPG_TAU,
        peak_threshold_p=_EPG_P,
        warmup_seconds=_EPG_WARMUP,
    )

    epg_state = np.zeros(N, dtype=np.int8)
    pass_open_ts: list[int] = []
    pass_close_ts: list[int] = []
    pass_open_cur: Optional[int] = None
    t_event_ns: Optional[int] = None
    t_event_fired = False

    for i in range(N):
        t_ev = anchor.update(lambda_hat[i], td.t_sec[i])
        if t_ev is not None and not t_event_fired:
            gate.activate(t_ev)
            t_event_fired = True
            t_event_ns = int(td.timestamps[i])

        dv = float(td.prices[i]) * float(td.sizes[i])
        st = gate.update(dv, td.t_sec[i])
        epg_state[i] = _STATE_NUM[st]

        ts_i = int(td.timestamps[i])
        if st == GateState.PASS and pass_open_cur is None:
            pass_open_cur = ts_i
        elif st != GateState.PASS and pass_open_cur is not None:
            pass_open_ts.append(pass_open_cur)
            pass_close_ts.append(ts_i)
            pass_open_cur = None

    if pass_open_cur is not None:
        pass_open_ts.append(pass_open_cur)
        pass_close_ts.append(int(td.timestamps[N - 1]))

    # ── Intensity ratio ──
    lam_total = lam_buy_out + lam_sell_out
    with np.errstate(invalid="ignore", divide="ignore"):
        intensity_ratio = np.where(
            lam_total > 0, lam_sell_out / lam_total, np.nan
        )

    # ── Length sanity assertion ──
    assert (
        len(td.timestamps) == len(td.prices) == len(sides)
        == len(lam_buy_out) == len(lam_sell_out) == len(intensity_ratio)
        == len(epg_state) == N
    ), (
        f"Length mismatch in EventReplay arrays: "
        f"timestamps={len(td.timestamps)} prices={len(td.prices)} "
        f"sides={len(sides)} lambda_buy={len(lam_buy_out)} "
        f"lambda_sell={len(lam_sell_out)} intensity_ratio={len(intensity_ratio)} "
        f"epg_state={len(epg_state)}"
    )

    return EventReplay(
        timestamps_ns=np.asarray(td.timestamps, dtype=np.int64),
        prices=np.asarray(td.prices, dtype=np.float64),
        sides=np.asarray(sides, dtype=np.int8),
        lambda_buy=lam_buy_out,
        lambda_sell=lam_sell_out,
        intensity_ratio=intensity_ratio,
        epg_state=epg_state,
        pass_window_open_ts=np.asarray(pass_open_ts, dtype=np.int64),
        pass_window_close_ts=np.asarray(pass_close_ts, dtype=np.int64),
        t_event_ns=t_event_ns,
    )


# ── Pure EXIT_D simulator ──────────────────────────────────────────────


_NS_PER_SEC = 1_000_000_000


def simulate_exit_d(
    replay: EventReplay,
    phase_s_trades: pd.DataFrame,
    theta: float,
    tau_min_sec: float,
    theta_low: float,
    tau_recovery_sec: float,
) -> ExitDSimulation:
    """Pure simulator: for each Phase S trade, where would EXIT_D have fired?

    Walks forward from entry_idx. Maintains a sustained-dump timer:
    on every tick where intensity_ratio > theta, advance the timer with
    the elapsed real time since the last such tick; if the next tick has
    intensity_ratio <= theta, reset the timer to 0. When the timer reaches
    tau_min_sec, EXIT_D fires at the next-trade fill price (one tick after).

    Disabled-at-entry: if intensity_ratio[entry_idx] > theta, EXIT_D is
    suppressed for that trade (already entering into a dump regime).

    The recovery / theta_low / tau_recovery_sec parameters are NOT used
    by this per-trade simulator. They drive the re-entry block in any
    future runner — orthogonal to whether/where EXIT_D fires.
    """
    n_trades = len(phase_s_trades)
    if n_trades == 0:
        return ExitDSimulation(
            trade_seq=np.array([], dtype=np.int64),
            entry_idx=np.array([], dtype=np.int64),
            entry_ts=np.array([], dtype=np.int64),
            entry_price=np.array([], dtype=np.float64),
            original_exit_idx=np.array([], dtype=np.int64),
            original_exit_ts=np.array([], dtype=np.int64),
            original_exit_price=np.array([], dtype=np.float64),
            original_pnl_pct=np.array([], dtype=np.float64),
            exit_d_would_fire=np.array([], dtype=bool),
            exit_d_idx=np.array([], dtype=np.int64),
            exit_d_ts=np.array([], dtype=np.int64),
            exit_d_price=np.array([], dtype=np.float64),
            exit_d_pnl_pct=np.array([], dtype=np.float64),
            exit_d_reason=np.array([], dtype=object),
        )

    ts_ns = replay.timestamps_ns
    prices = replay.prices
    intensity = replay.intensity_ratio
    N = len(ts_ns)

    trade_seq = phase_s_trades["trade_seq"].to_numpy(dtype=np.int64)
    entry_idx = phase_s_trades["entry_idx"].to_numpy(dtype=np.int64)
    entry_ts = phase_s_trades["entry_ts"].to_numpy(dtype=np.int64)
    entry_price = phase_s_trades["entry_price"].to_numpy(dtype=np.float64)
    original_exit_idx = phase_s_trades["exit_idx"].to_numpy(dtype=np.int64)
    original_exit_ts = phase_s_trades["exit_ts"].to_numpy(dtype=np.int64)
    original_exit_price = phase_s_trades["exit_price"].to_numpy(dtype=np.float64)
    original_pnl_pct = phase_s_trades["pnl_pct"].to_numpy(dtype=np.float64)

    exit_d_would_fire = np.zeros(n_trades, dtype=bool)
    exit_d_idx_out = np.full(n_trades, -1, dtype=np.int64)
    exit_d_ts_out = np.zeros(n_trades, dtype=np.int64)
    exit_d_price_out = np.full(n_trades, np.nan, dtype=np.float64)
    exit_d_pnl_out = np.full(n_trades, np.nan, dtype=np.float64)
    exit_d_reason_out = np.empty(n_trades, dtype=object)

    tau_min_ns = tau_min_sec * _NS_PER_SEC

    for k in range(n_trades):
        ent_i = int(entry_idx[k])
        orig_exit_i = int(original_exit_idx[k])

        # Disabled if I(t) at entry already exceeds theta
        if 0 <= ent_i < N and not np.isnan(intensity[ent_i]) and intensity[ent_i] > theta:
            exit_d_reason_out[k] = "disabled_high_i_at_entry"
            continue

        # Walk forward, looking for sustained I(t) > theta
        timer_start_ts: Optional[int] = None
        fired = False
        fire_at_idx: int = -1
        # Bound the search at the original exit — we report whichever fires first
        end_i = min(orig_exit_i, N - 2)  # need i+1 for fill
        i = ent_i + 1
        while i <= end_i:
            it = intensity[i]
            if not np.isnan(it) and it > theta:
                if timer_start_ts is None:
                    timer_start_ts = int(ts_ns[i])
                elif int(ts_ns[i]) - timer_start_ts >= tau_min_ns:
                    fired = True
                    fire_at_idx = i
                    break
            else:
                timer_start_ts = None
            i += 1

        if fired and fire_at_idx >= 0:
            # Fill at next tick
            fill_idx = min(fire_at_idx + 1, N - 1)
            ep = float(entry_price[k])
            xp = float(prices[fill_idx])
            pnl = (xp - ep) / ep * 100.0 if ep > 0 else 0.0
            exit_d_would_fire[k] = True
            exit_d_idx_out[k] = fill_idx
            exit_d_ts_out[k] = int(ts_ns[fill_idx])
            exit_d_price_out[k] = xp
            exit_d_pnl_out[k] = pnl
            exit_d_reason_out[k] = "exit_d_fired"
        else:
            exit_d_reason_out[k] = "original_exit_first"

    return ExitDSimulation(
        trade_seq=trade_seq,
        entry_idx=entry_idx,
        entry_ts=entry_ts,
        entry_price=entry_price,
        original_exit_idx=original_exit_idx,
        original_exit_ts=original_exit_ts,
        original_exit_price=original_exit_price,
        original_pnl_pct=original_pnl_pct,
        exit_d_would_fire=exit_d_would_fire,
        exit_d_idx=exit_d_idx_out,
        exit_d_ts=exit_d_ts_out,
        exit_d_price=exit_d_price_out,
        exit_d_pnl_pct=exit_d_pnl_out,
        exit_d_reason=exit_d_reason_out,
    )


# ── TB2b: Smoke check on synthetic input ──────────────────────────────


def _synthetic_smoke_check():
    """Tiny shape/dtype check that runs on import via __main__ guard."""
    n = 10
    replay = EventReplay(
        timestamps_ns=np.arange(n, dtype=np.int64) * _NS_PER_SEC,
        prices=np.full(n, 10.0, dtype=np.float64),
        sides=np.zeros(n, dtype=np.int8),
        lambda_buy=np.full(n, 0.5, dtype=np.float64),
        lambda_sell=np.full(n, 0.5, dtype=np.float64),
        intensity_ratio=np.full(n, 0.5, dtype=np.float64),
        epg_state=np.full(n, 2, dtype=np.int8),
        pass_window_open_ts=np.array([0], dtype=np.int64),
        pass_window_close_ts=np.array([n * _NS_PER_SEC], dtype=np.int64),
        t_event_ns=0,
    )
    df = pd.DataFrame({
        "trade_seq": [0],
        "entry_idx": [1],
        "entry_ts": [int(replay.timestamps_ns[1])],
        "entry_price": [10.0],
        "exit_idx": [9],
        "exit_ts": [int(replay.timestamps_ns[9])],
        "exit_price": [10.0],
        "pnl_pct": [0.0],
    })
    sim = simulate_exit_d(replay, df, theta=0.75, tau_min_sec=2.0,
                          theta_low=0.5, tau_recovery_sec=10.0)
    assert sim.trade_seq.shape == (1,)
    assert sim.exit_d_would_fire.dtype == bool
    assert sim.exit_d_pnl_pct.dtype == np.float64
    assert sim.exit_d_reason[0] == "original_exit_first"  # I=0.5 < theta=0.75
    print("phase_t_helpers smoke check: OK")


if __name__ == "__main__":
    _synthetic_smoke_check()
