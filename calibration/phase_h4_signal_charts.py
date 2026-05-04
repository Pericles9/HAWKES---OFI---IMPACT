#!/usr/bin/env python3
"""
Phase H4 — Interactive Signal Diagnostic Charts
================================================
8-panel interactive Plotly charts per event.

Panels:
  1: Full session overview (1m candles)
  2: Zoomed price (10s candles) + spread + entry/exit + stop lines
  3: Hawkes intensity lambda_hat(t)
  4: E(t) + Edot(t) secondary y
  5: EPG lambda_V + peak + threshold
  6: Trailing 5s mid change + Gate 3 threshold
  7: Volume acceleration
  8: S-score (per-trade step function)

Key design: ALL signal traces use the FULL session data so the user can
pan outside the initial zoom window. Initial x-range is set to the burst
window but panning reveals the entire session.

Reads: results/phase_h/h4_full_val/backtest_val_trades.json
Writes: results/phase_h/h4_full_val/charts/candlesticks/
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.loaders.trades import load_trades
from data.loaders.quotes import load_quotes
from data.schemas.mom_db import CONFIG_DIR, NS_PER_SECOND
from core.hawkes.engine import hawkes_replay_fixed_beta
from core.ofi.trade_ofi import compute_trade_ofi
from core.events.event_anchor import EventAnchor
from core.events.participation_gate import ParticipationGate, GateState
from core.features.volume_acceleration import compute_vol_accel_series

LN2       = math.log(2)
EPG_K     = 5
EPG_TAU   = 300.0
EPG_P     = 0.65
EPG_WARMUP = 300.0
E_MIN     = 1.5
THETA_SLOPE = 5.0
GATE3_K   = 0.25
CANDLE_BAR_SEC      = 10
OVERVIEW_BAR_SEC    = 60
MAX_SIGNAL_PTS      = 10000   # uniform downsample cap for signal panels

TRADES_FILE = ROOT / "results" / "phase_h" / "h4_full_val" / "backtest_val_trades.json"
CHART_DIR   = ROOT / "results" / "phase_h" / "h4_full_val" / "charts" / "candlesticks"


# ---------------------------------------------------------------------------
# Candle builder
# ---------------------------------------------------------------------------

def build_candles(t_sec, prices, sizes, bar_sec=CANDLE_BAR_SEC):
    if len(t_sec) == 0:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty, empty, empty, empty

    t_min  = t_sec[0]
    t_max  = t_sec[-1]
    bar_start = int(t_min / bar_sec) * bar_sec
    n_bars    = int((t_max - bar_start) / bar_sec) + 1

    opens   = np.full(n_bars, np.nan)
    highs   = np.full(n_bars, np.nan)
    lows    = np.full(n_bars, np.nan)
    closes  = np.full(n_bars, np.nan)
    volumes = np.zeros(n_bars)
    bar_times = np.arange(n_bars) * bar_sec + bar_start + bar_sec / 2.0

    for i in range(len(t_sec)):
        idx = min(int((t_sec[i] - bar_start) / bar_sec), n_bars - 1)
        p = prices[i]
        if np.isnan(opens[idx]):
            opens[idx] = highs[idx] = lows[idx] = p
        else:
            highs[idx] = max(highs[idx], p)
            lows[idx]  = min(lows[idx], p)
        closes[idx]  = p
        volumes[idx] += sizes[i]

    return bar_times, opens, highs, lows, closes, volumes


# ---------------------------------------------------------------------------
# Signal replay
# ---------------------------------------------------------------------------

def replay_all_signals(ticker, date, mom_pct, hawkes_params, rho_E, q_bar_cfg):
    td = load_trades(ticker, date, mom_pct)
    qd = load_quotes(ticker, date, mom_pct)
    N  = td.n_trades

    tier_qbar  = q_bar_cfg.get("wide", {}).get("median", 250.0)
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

    fp        = hawkes_params
    lam_buy   = np.zeros(N, dtype=np.float64)
    lam_sell  = np.zeros(N, dtype=np.float64)
    E_out     = np.zeros(N, dtype=np.float64)
    Edot_out  = np.zeros(N, dtype=np.float64)

    hawkes_replay_fixed_beta(
        t_sec=td.t_sec, sides=sides,
        alpha_self_buy=fp["alpha_buy_self"],
        alpha_cross_buy=fp.get("alpha_buy_cross", 0.0),
        alpha_self_sell=fp["alpha_sell_self"],
        alpha_cross_sell=fp.get("alpha_sell_cross", 0.0),
        mu_buy=fp["mu_buy"], mu_sell=fp["mu_sell"],
        beta_mle=fp["beta"], rho_E=rho_E,
        lam_buy_out=lam_buy, lam_sell_out=lam_sell,
        E_out=E_out, Edot_out=Edot_out,
    )
    lambda_hat = lam_buy + lam_sell
    lambda_ref = fp["mu_buy"] + fp["mu_sell"]

    anchor = EventAnchor(lambda_ref=lambda_ref, k_multiplier=EPG_K)
    gate   = ParticipationGate(
        half_life_seconds=EPG_TAU,
        peak_threshold_p=EPG_P,
        warmup_seconds=EPG_WARMUP,
    )

    epg_states     = []
    lambda_v       = np.zeros(N, dtype=np.float64)
    lambda_v_peak  = np.zeros(N, dtype=np.float64)
    lambda_v_thresh = np.zeros(N, dtype=np.float64)
    t_event_sec    = None

    for i in range(N):
        t_ev = anchor.update(lambda_hat[i], td.t_sec[i])
        if t_ev is not None and t_event_sec is None:
            gate.activate(t_ev)
            t_event_sec = t_ev
        dv = float(td.prices[i]) * float(td.sizes[i])
        gs = gate.update(dv, td.t_sec[i])
        epg_states.append(gs)
        lambda_v[i]        = gate.lambda_v
        lambda_v_peak[i]   = gate.lambda_v_peak
        lambda_v_thresh[i] = gate.threshold

    # Mid and spread aligned to trade timestamps
    mid    = np.empty(N, dtype=np.float64)
    spread = np.empty(N, dtype=np.float64)
    q_idx  = 0
    for i in range(N):
        while q_idx < qd.n_quotes - 1 and qd.timestamps[q_idx + 1] <= td.timestamps[i]:
            q_idx += 1
        mid[i]    = (qd.bid_prices[q_idx] + qd.ask_prices[q_idx]) / 2.0
        spread[i] = qd.ask_prices[q_idx] - qd.bid_prices[q_idx]

    # Delta-mid 5s
    dm5 = np.full(N, np.nan, dtype=np.float64)
    j   = 0
    for i in range(N):
        target = td.t_sec[i] - 5.0
        if target < td.t_sec[0]:
            continue
        while j < i - 1 and td.t_sec[j + 1] <= target:
            j += 1
        dm5[i] = mid[i] - mid[j]

    va = compute_vol_accel_series(td.timestamps, td.sizes, window_sec=5, min_trades=10)

    return {
        "td": td, "qd": qd, "sides": sides,
        "lambda_hat": lambda_hat, "lambda_ref": lambda_ref,
        "E": E_out, "Edot": Edot_out,
        "epg_states": epg_states,
        "lambda_v": lambda_v, "lambda_v_peak": lambda_v_peak,
        "lambda_v_thresh": lambda_v_thresh,
        "t_event": t_event_sec,
        "mid": mid, "spread": spread,
        "dm5": dm5, "vol_accel": va,
        "gate3_thresh": GATE3_K * spread,
    }


# ---------------------------------------------------------------------------
# EPG state background rects helper
# ---------------------------------------------------------------------------

def _epg_vrects(t, epg_states):
    """Build list of (x0, x1, color) for the full session."""
    COL = {
        GateState.WARMUP: "rgba(255,167,38,0.12)",
        GateState.PASS:   "rgba(76,175,80,0.15)",
        GateState.FAIL:   "rgba(244,67,54,0.10)",
    }
    rects = []
    prev_state  = None
    block_start = None
    for i in range(len(t)):
        st = epg_states[i]
        if st != prev_state:
            if prev_state in COL and block_start is not None:
                rects.append((block_start, t[i], COL[prev_state]))
            block_start = t[i]
            prev_state  = st
    if prev_state in COL and block_start is not None:
        rects.append((block_start, t[-1], COL[prev_state]))
    return rects


# ---------------------------------------------------------------------------
# Chart generator
# ---------------------------------------------------------------------------

def generate_chart(signals, event_trades, output_path):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    td       = signals["td"]
    t        = td.t_sec          # full session, all N points
    N        = td.n_trades
    t_event  = signals["t_event"]

    # ── Zoom window (initial view only — data extends beyond this) ──
    last_exit_t  = max((tr.get("exit_t_sec",  0) for tr in event_trades), default=0)
    first_entry_t = min((tr.get("entry_t_sec", t[-1]) for tr in event_trades), default=0)
    if t_event is not None:
        x_min = max(0, t_event - 30)
        x_max = min(max(last_exit_t + 120, t_event + 300), t[-1])
        if x_max - x_min < 180:
            x_max = min(x_min + 180, t[-1])
    else:
        x_min, x_max = 0, min(600, t[-1])

    # ── Uniform downsample for signal panels: keeps all data, just thins it ──
    # The full t array is still the basis; we just skip every `step`-th point.
    if N > MAX_SIGNAL_PTS:
        step = N // MAX_SIGNAL_PTS
        ds_idx = np.arange(0, N, step)
    else:
        ds_idx = np.arange(N)

    t_ds = t[ds_idx]

    def ds(arr):
        """Downsample array to signal panel resolution."""
        return arr[ds_idx]

    # ── Build figure: 8 rows ──
    fig = make_subplots(
        rows=8, cols=1,
        shared_xaxes=False,
        vertical_spacing=0.022,
        row_heights=[0.14, 0.18, 0.10, 0.10, 0.10, 0.10, 0.10, 0.08],
        subplot_titles=[
            "Full Session Overview (1m candles)",
            "Price (10s candles) + Bid-Ask Spread + Stop Levels",
            "Hawkes Intensity lambda_hat(t)",
            "Excitation Ratio E(t) & Edot(t)",
            f"EPG Dollar Volume Intensity (tau={EPG_TAU:.0f}s)",
            "Trailing 5s Mid Change + Gate 3 Threshold",
            "Volume Acceleration (5s window)",
            "S-score at entry (per trade)",
        ],
        specs=[
            [{"secondary_y": False}],
            [{"secondary_y": False}],
            [{"secondary_y": False}],
            [{"secondary_y": True}],
            [{"secondary_y": False}],
            [{"secondary_y": False}],
            [{"secondary_y": False}],
            [{"secondary_y": False}],
        ],
    )

    # Link x-axes for rows 2-8 (shared zoom/pan)
    for row_num in range(3, 9):
        fig.update_xaxes(matches="x2", row=row_num, col=1)

    # ── EPG state background rects (rows 2-8, full session) ──
    vrects = _epg_vrects(t, signals["epg_states"])
    for x0, x1, col in vrects:
        for row in range(2, 9):
            fig.add_vrect(x0=x0, x1=x1, fillcolor=col,
                          layer="below", line_width=0, row=row, col=1)

    # ── Position-held shading on price row ──
    for tr in event_trades:
        et = tr.get("entry_t_sec")
        xt = tr.get("exit_t_sec")
        if et is None or xt is None:
            continue
        is_win = tr.get("pnl_pct", 0) > 0
        fill   = "rgba(76,175,80,0.18)" if is_win else "rgba(244,67,54,0.18)"
        fig.add_vrect(x0=et, x1=xt, fillcolor=fill,
                      line_width=0, layer="below", row=2, col=1)

    # ── T_event vline (rows 2-8) ──
    if t_event is not None:
        for row in range(2, 9):
            fig.add_vline(
                x=t_event, line_color="purple", line_dash="dash",
                line_width=1.5, opacity=0.7, row=row, col=1,
                annotation_text="T_event" if row == 2 else None,
                annotation_position="top" if row == 2 else None,
            )

    # =======================================================================
    # Row 1: Full session overview — 1m candles + all entry/exit markers
    # =======================================================================
    all_bt, all_op, all_hi, all_lo, all_cl, _ = build_candles(
        t, td.prices, td.sizes, OVERVIEW_BAR_SEC,
    )
    valid_ov = ~np.isnan(all_op)
    fig.add_trace(go.Candlestick(
        x=all_bt[valid_ov],
        open=all_op[valid_ov], high=all_hi[valid_ov],
        low=all_lo[valid_ov],  close=all_cl[valid_ov],
        increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
        name="Price (1m)", showlegend=False,
    ), row=1, col=1)

    # Entry/exit markers on overview
    we_t, we_p, le_t, le_p = [], [], [], []
    wx_t, wx_p, lx_t, lx_p = [], [], [], []
    for tr in event_trades:
        et   = tr.get("entry_t_sec")
        xt   = tr.get("exit_t_sec")
        ep   = tr.get("entry_price", 0)
        xp   = tr.get("exit_price",  0)
        win  = tr.get("pnl_pct", 0) > 0
        if et is not None:
            (we_t if win else le_t).append(et)
            (we_p if win else le_p).append(ep)
        if xt is not None:
            (wx_t if win else lx_t).append(xt)
            (wx_p if win else lx_p).append(xp)

    for xs, ys, sym, col, nm in [
        (we_t, we_p, "triangle-up",   "#2e7d32", "Entry W"),
        (le_t, le_p, "triangle-up",   "#c62828", "Entry L"),
        (wx_t, wx_p, "triangle-down", "#2e7d32", "Exit W"),
        (lx_t, lx_p, "triangle-down", "#c62828", "Exit L"),
    ]:
        if xs:
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="markers",
                marker=dict(symbol=sym, size=6, color=col,
                            line=dict(width=0.5, color="black")),
                name=nm, showlegend=False,
            ), row=1, col=1)

    if t_event is not None:
        fig.add_vline(x=t_event, line_color="purple", line_dash="dash",
                      line_width=1, opacity=0.5, row=1, col=1,
                      annotation_text="T_event", annotation_position="top")

    # Shade the initial zoom window on overview
    fig.add_vrect(x0=x_min, x1=x_max,
                  fillcolor="rgba(33,150,243,0.07)",
                  line=dict(color="rgba(33,150,243,0.35)", width=1, dash="dot"),
                  layer="below", row=1, col=1)

    fig.update_xaxes(range=[0, t[-1]], row=1, col=1)
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)

    # =======================================================================
    # Row 2: 10s candlestick — FULL SESSION (pan to see all)
    # =======================================================================
    bt, op, hi, lo, cl, _ = build_candles(t, td.prices, td.sizes, CANDLE_BAR_SEC)
    valid_c = ~np.isnan(op)
    fig.add_trace(go.Candlestick(
        x=bt[valid_c],
        open=op[valid_c], high=hi[valid_c],
        low=lo[valid_c],  close=cl[valid_c],
        increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
        name="Price (10s)", showlegend=True,
    ), row=2, col=1)

    # Bid-ask spread band — full session
    bid = signals["mid"][ds_idx] - signals["spread"][ds_idx] / 2
    ask = signals["mid"][ds_idx] + signals["spread"][ds_idx] / 2
    fig.add_trace(go.Scatter(
        x=t_ds, y=ask, mode="lines",
        line=dict(width=0), showlegend=False, hoverinfo="skip",
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=t_ds, y=bid, mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor="rgba(33,150,243,0.08)",
        name="Bid-Ask spread", showlegend=True, hoverinfo="skip",
    ), row=2, col=1)

    # Mid price line — full session
    fig.add_trace(go.Scatter(
        x=t_ds, y=ds(signals["mid"]),
        mode="lines", line=dict(color="#78909c", width=0.7),
        name="Mid", opacity=0.5,
    ), row=2, col=1)

    # Stop level lines — single trace with NaN separators, full session range
    stop_x, stop_y = [], []
    for tr in event_trades:
        et   = tr.get("entry_t_sec")
        xt   = tr.get("exit_t_sec")
        ep   = tr.get("entry_price")
        sdp  = tr.get("stop_distance_pct", 0.0)
        if et is not None and xt is not None and ep is not None:
            stop_price = ep * (1.0 - sdp)
            stop_x.extend([et, xt, None])
            stop_y.extend([stop_price, stop_price, None])
    if stop_x:
        fig.add_trace(go.Scatter(
            x=stop_x, y=stop_y,
            mode="lines",
            line=dict(color="rgba(211,47,47,0.65)", width=1.2, dash="dot"),
            name="Stop level", showlegend=True,
        ), row=2, col=1)

    # Entry/exit markers — plot all (visible when zoomed in, accessible when panned)
    for tr in event_trades:
        et  = tr.get("entry_t_sec")
        xt  = tr.get("exit_t_sec")
        ep  = tr.get("entry_price", 0)
        xp  = tr.get("exit_price",  0)
        win = tr.get("pnl_pct", 0) > 0
        col = "#2e7d32" if win else "#c62828"
        if et is not None:
            fig.add_trace(go.Scatter(
                x=[et], y=[ep], mode="markers",
                marker=dict(symbol="triangle-up", size=7, color=col,
                            line=dict(width=0.5, color="black")),
                showlegend=False, name="Entry",
                hovertemplate=(
                    f"Entry {tr.get('exit_type','?')}<br>"
                    f"t={et:.1f}s<br>price=${ep:.4f}<br>"
                    f"s_score={tr.get('s_score',0):.3f}<br>"
                    f"stop_dist={tr.get('stop_distance_pct',0)*100:.3f}%"
                    "<extra></extra>"
                ),
            ), row=2, col=1)
        if xt is not None:
            fig.add_trace(go.Scatter(
                x=[xt], y=[xp], mode="markers",
                marker=dict(symbol="triangle-down", size=7, color=col,
                            line=dict(width=0.5, color="black")),
                showlegend=False, name="Exit",
                hovertemplate=(
                    f"Exit {tr.get('exit_type','?')}<br>"
                    f"t={xt:.1f}s<br>price=${xp:.4f}<br>"
                    f"pnl={tr.get('pnl_pct',0):.3f}%"
                    "<extra></extra>"
                ),
            ), row=2, col=1)

    fig.update_yaxes(title_text="Price ($)", row=2, col=1)

    # =======================================================================
    # Row 3: lambda_hat — full session
    # =======================================================================
    fig.add_trace(go.Scatter(
        x=t_ds, y=ds(signals["lambda_hat"]),
        mode="lines", line=dict(color="#1976d2", width=1),
        name="lambda_hat",
    ), row=3, col=1)
    fig.add_hline(y=signals["lambda_ref"],
                  line_color="#757575", line_dash="dot", line_width=1,
                  annotation_text=f"lambda_ref={signals['lambda_ref']:.3f}",
                  annotation_position="top right", row=3, col=1)
    fig.add_hline(y=signals["lambda_ref"] * EPG_K,
                  line_color="purple", line_dash="dash", line_width=1,
                  annotation_text=f"T_event thresh ({EPG_K}x)",
                  annotation_position="top right", row=3, col=1)
    fig.update_yaxes(title_text="TPS", type="log", row=3, col=1)

    # =======================================================================
    # Row 4: E(t) + Edot(t) — full session
    # =======================================================================
    fig.add_trace(go.Scatter(
        x=t_ds, y=ds(signals["E"]),
        mode="lines", line=dict(color="#e65100", width=1),
        name="E(t)",
    ), row=4, col=1, secondary_y=False)
    fig.add_hline(y=E_MIN, line_color="#e65100", line_dash="dash",
                  line_width=1, opacity=0.6,
                  annotation_text=f"E_min={E_MIN}",
                  row=4, col=1)
    fig.add_trace(go.Scatter(
        x=t_ds, y=ds(signals["Edot"]),
        mode="lines", line=dict(color="#1b5e20", width=0.8),
        name="Edot(t)", opacity=0.7,
    ), row=4, col=1, secondary_y=True)
    fig.add_hline(y=THETA_SLOPE, line_color="#1b5e20", line_dash="dash",
                  line_width=1, opacity=0.5,
                  annotation_text=f"theta_slope={THETA_SLOPE}",
                  row=4, col=1, secondary_y=True)
    fig.update_yaxes(title_text="E(t)",    row=4, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Edot(t)", row=4, col=1, secondary_y=True)

    # =======================================================================
    # Row 5: lambda_V + peak + threshold — full session
    # =======================================================================
    fig.add_trace(go.Scatter(
        x=t_ds, y=ds(signals["lambda_v"]),
        mode="lines", line=dict(color="#0097a7", width=1),
        name="lambda_V",
    ), row=5, col=1)
    fig.add_trace(go.Scatter(
        x=t_ds, y=ds(signals["lambda_v_peak"]),
        mode="lines", line=dict(color="#004d40", width=0.8, dash="dot"),
        name="Running peak", opacity=0.6,
    ), row=5, col=1)
    fig.add_trace(go.Scatter(
        x=t_ds, y=ds(signals["lambda_v_thresh"]),
        mode="lines", line=dict(color="#d32f2f", width=1, dash="dash"),
        name=f"Threshold (p={EPG_P})",
    ), row=5, col=1)
    fig.update_yaxes(title_text="lambda_V ($/s)", row=5, col=1)

    # =======================================================================
    # Row 6: delta_mid_5s + Gate 3 threshold — full session
    # =======================================================================
    fig.add_trace(go.Scatter(
        x=t_ds, y=ds(signals["dm5"]),
        mode="lines", line=dict(color="#37474f", width=0.8),
        name="delta_mid_5s",
    ), row=6, col=1)
    fig.add_trace(go.Scatter(
        x=t_ds, y=ds(signals["gate3_thresh"]),
        mode="lines", line=dict(color="#43a047", width=1, dash="dash"),
        name=f"+Gate3 (K={GATE3_K})", opacity=0.7,
    ), row=6, col=1)
    fig.add_trace(go.Scatter(
        x=t_ds, y=-ds(signals["gate3_thresh"]),
        mode="lines", line=dict(color="#43a047", width=1, dash="dash"),
        name="-Gate3", opacity=0.7, showlegend=False,
    ), row=6, col=1)
    fig.add_hline(y=0, line_color="gray", line_width=0.5, opacity=0.3,
                  row=6, col=1)
    fig.update_yaxes(title_text="delta_mid ($)", row=6, col=1)

    # =======================================================================
    # Row 7: Volume acceleration — full session (NaN-safe)
    # =======================================================================
    va          = signals["vol_accel"]
    va_ds_idx   = ds_idx[~np.isnan(va[ds_idx])]
    fig.add_trace(go.Scatter(
        x=t[va_ds_idx], y=va[va_ds_idx],
        mode="lines", line=dict(color="#5d4037", width=0.8),
        name="vol_accel", fill="tozeroy",
        fillcolor="rgba(165,214,167,0.3)",
    ), row=7, col=1)
    fig.add_hline(y=0, line_color="#d32f2f", line_dash="dash",
                  line_width=1, opacity=0.6,
                  annotation_text="EXIT 3 threshold",
                  row=7, col=1)
    fig.update_yaxes(title_text="shares/s^2", row=7, col=1)

    # =======================================================================
    # Row 8: S-score step function — one horizontal segment per trade
    # =======================================================================
    # Build a single trace with NaN breaks between trades.
    # Value held constant from entry_t to exit_t.
    s_x, s_y = [], []
    for tr in sorted(event_trades, key=lambda x: x.get("entry_t_sec", 0)):
        et  = tr.get("entry_t_sec")
        xt  = tr.get("exit_t_sec")
        sc  = tr.get("s_score")
        if et is None or xt is None or sc is None:
            continue
        s_x.extend([et, xt, None])
        s_y.extend([sc, sc, None])

    if s_x:
        fig.add_trace(go.Scatter(
            x=s_x, y=s_y,
            mode="lines",
            line=dict(color="#7b1fa2", width=1.5),
            name="S-score",
            hovertemplate="t=%{x:.1f}s<br>S=%{y:.3f}<extra></extra>",
        ), row=8, col=1)

    # Min S-score reference (0.25 floor)
    fig.add_hline(y=0.25, line_color="#7b1fa2", line_dash="dot",
                  line_width=1, opacity=0.5,
                  annotation_text="S_min=0.25",
                  annotation_position="top right",
                  row=8, col=1)
    fig.update_yaxes(title_text="S-score", row=8, col=1)

    # =======================================================================
    # Layout
    # =======================================================================
    n_tr    = len(event_trades)
    n_wins  = sum(1 for tr in event_trades if tr.get("pnl_pct", 0) > 0)
    tot_pct = sum(tr.get("pnl_pct", 0) for tr in event_trades)
    tot_usd = sum(tr.get("pnl_usd", 0) for tr in event_trades)
    wr      = n_wins / n_tr * 100 if n_tr > 0 else 0

    fig.update_layout(
        title=dict(
            text=(
                f"<b>{td.ticker} — {td.date}</b>  |  "
                f"{n_tr} trades ({n_wins}W/{n_tr - n_wins}L, {wr:.0f}%)  |  "
                f"PnL: {tot_pct:.1f}% / ${tot_usd:.2f}"
            ),
            font=dict(size=14),
        ),
        height=1700,
        width=1450,
        template="plotly_white",
        hovermode="x unified",
        xaxis_rangeslider_visible=False,
        xaxis2_rangeslider_visible=False,
        legend=dict(
            orientation="h", yanchor="bottom", y=-0.04,
            xanchor="center", x=0.5, font=dict(size=10),
        ),
        margin=dict(l=70, r=30, t=70, b=60),
    )

    # Set initial zoom on rows 2-8 (data still extends to full session)
    fig.update_xaxes(range=[x_min, x_max], row=2, col=1)
    fig.update_xaxes(title_text="Time (seconds from first trade)",
                     row=8, col=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_path), include_plotlyjs="cdn")
    print(f"  Saved: {output_path.name}")


# ---------------------------------------------------------------------------
# Event selection: 2 worst, 2 best, rest evenly from middle (by total PnL USD)
# ---------------------------------------------------------------------------

def select_events(all_trades, n=15):
    by_event = {}
    for tr in all_trades:
        key = (tr["ticker"], tr["date"])
        by_event.setdefault(key, []).append(tr)

    stats = []
    for key, trs in by_event.items():
        stats.append({
            "key":       key,
            "total_usd": sum(tr.get("pnl_usd", 0) for tr in trs),
            "n_trades":  len(trs),
        })
    stats.sort(key=lambda x: x["total_usd"])

    picks = []
    if len(stats) >= n:
        picks.extend(stats[:2])           # worst 2
        picks.extend(stats[-2:])          # best 2
        remaining = n - 4
        middle    = stats[2:-2]
        if middle and remaining > 0:
            idxs = np.linspace(0, len(middle) - 1, remaining, dtype=int)
            picks.extend([middle[i] for i in idxs])
    else:
        picks = stats

    seen, result = set(), []
    for p in picks:
        if p["key"] not in seen:
            seen.add(p["key"])
            result.append((p["key"], by_event[p["key"]]))
    return result[:n]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    with open(CONFIG_DIR / "hawkes_params.json") as f:
        hawkes_median = json.load(f)
    with open(CONFIG_DIR / "q_bar_tiers.json") as f:
        q_bar_cfg = json.load(f)

    phase_a_path = ROOT / "results" / "phase_a" / "production_fit_results.json"
    per_event_params = {}
    if phase_a_path.exists():
        with open(phase_a_path) as f:
            for r in json.load(f):
                if r.get("status") == "success" and "final_params" in r:
                    per_event_params[(r["ticker"], r["date"])] = r["final_params"]

    rho_E = hawkes_median.get("rho", 0.99)

    with open(TRADES_FILE) as f:
        all_trades = json.load(f)

    trade_records = [tr for tr in all_trades if tr.get("status") == "trade"]
    print(f"Loaded {len(trade_records)} trade records from H4 val run")

    selected = select_events(trade_records, n=15)
    print(f"Selected {len(selected)} events\n")

    from data.schemas.mom_db import FILTERED_DIR

    for i, (key, event_trades) in enumerate(selected):
        ticker, date = key
        tot_usd = sum(tr.get("pnl_usd", 0) for tr in event_trades)
        n_wins  = sum(1 for tr in event_trades if tr.get("pnl_pct", 0) > 0)
        print(f"[{i+1}/{len(selected)}] {ticker} {date} "
              f"({len(event_trades)} trades, {n_wins}W, ${tot_usd:.2f})")

        fp = per_event_params.get(key, hawkes_median)

        try:
            candidates = list(FILTERED_DIR.glob(f"{ticker}_{date}_*"))
            mom_pct    = float(candidates[0].name.split("_")[-1]) if candidates else 50.0

            signals     = replay_all_signals(ticker, date, mom_pct, fp, rho_E, q_bar_cfg)
            output_path = CHART_DIR / f"signal_{ticker}_{date}.html"
            generate_chart(signals, event_trades, output_path)

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

    print(f"\nDone. Charts in: {CHART_DIR}")


if __name__ == "__main__":
    main()
