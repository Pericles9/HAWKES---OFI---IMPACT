#!/usr/bin/env python3
"""Phase U per-event chart generation (T12).

One Plotly chart per event to results/phase_u/100_val_seed42/event_charts/.
Each chart has 3 rows:
  Row 1: Price (candlestick) with trade markers
         - Entry: up triangle (green)
         - EPG window close: down triangle (blue)
         - EXIT_D fire: diamond (orange)
         - LULD proximity: x marker (purple)
  Row 2: Hawkes intensity I(t) = lambda_sell / (lambda_buy + lambda_sell)
         with theta=0.75 threshold line
  Row 3: EPG gate state (INACTIVE/WARMUP/PASS/FAIL as step plot)

Reads: results/phase_u/100_val_seed42/per_trade.parquet
       results/phase_u/replay_caches/{TICKER}_{DATE}_replay.parquet
       results/phase_u/replay_caches/{TICKER}_{DATE}_replay.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.exit_d_tuning.replay import replay_event_with_intensity, _load_cache


_NS_PER_SEC = 1_000_000_000
_EPG_STATE_LABELS = {0: "INACTIVE", 1: "WARMUP", 2: "PASS", 3: "FAIL"}
_EPG_STATE_COLORS = {0: "#AAAAAA", 1: "#FFDD44", 2: "#44BB44", 3: "#DD4444"}
_CANDLE_SEC = 10


def _ns_to_sec(ts_ns_arr: np.ndarray, ref_ns: int) -> np.ndarray:
    return (ts_ns_arr.astype(np.float64) - ref_ns) / _NS_PER_SEC


def _build_candles(ts_sec, prices, bar_sec=_CANDLE_SEC):
    """Build OHLCV arrays for candlestick from raw ticks."""
    if len(ts_sec) == 0:
        empty = np.array([])
        return empty, empty, empty, empty, empty, empty
    bar_idx = (ts_sec // bar_sec).astype(int)
    bars = pd.DataFrame({"t": bar_idx, "p": prices})
    ohlc = bars.groupby("t")["p"].agg(
        open="first", high="max", low="min", close="last"
    ).reset_index()
    bar_centers = ohlc["t"].to_numpy() * bar_sec + bar_sec / 2
    return (bar_centers, ohlc["open"].to_numpy(), ohlc["high"].to_numpy(),
            ohlc["low"].to_numpy(), ohlc["close"].to_numpy(),
            np.ones(len(ohlc)))


def _make_event_chart(
    ticker: str,
    date: str,
    replay,
    trades: pd.DataFrame,
    theta: float,
    out_path: Path,
) -> None:
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        print("  plotly not available — skip")
        return

    ts_ns = replay.timestamps_ns
    prices = replay.prices
    intensity = replay.intensity_ratio
    epg_state = replay.epg_state
    N = len(ts_ns)

    ref_ns = int(ts_ns[0])
    ts_sec = _ns_to_sec(ts_ns, ref_ns)

    # Build candles
    bar_t, bar_o, bar_h, bar_l, bar_c, _ = _build_candles(ts_sec, prices)

    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=[
            f"{ticker} {date} — Price + Trades",
            f"Intensity I(t) = sell/(buy+sell) | theta={theta:.2f}",
            "EPG Gate State",
        ],
        vertical_spacing=0.08,
        row_heights=[0.55, 0.25, 0.20],
    )

    # Row 1: candlesticks
    if len(bar_t) > 0:
        fig.add_trace(go.Candlestick(
            x=bar_t, open=bar_o, high=bar_h, low=bar_l, close=bar_c,
            name="price", increasing_line_color="green",
            decreasing_line_color="red", showlegend=False,
        ), row=1, col=1)

    # Row 1: trade markers
    for _, tr in trades.iterrows():
        entry_idx = int(tr["entry_idx"])
        exit_idx  = int(tr["exit_idx"])
        reason    = tr["exit_reason"]
        entry_sec = _ns_to_sec(np.array([ts_ns[entry_idx]]), ref_ns)[0]
        exit_sec  = _ns_to_sec(np.array([ts_ns[exit_idx]]), ref_ns)[0]
        ep = float(tr["entry_price"])
        xp = float(tr["exit_price"])
        pnl = float(tr["pnl_pct"])

        # Entry marker
        fig.add_trace(go.Scatter(
            x=[entry_sec], y=[ep],
            mode="markers",
            marker=dict(symbol="triangle-up", size=10,
                        color="lime", line=dict(color="darkgreen", width=1)),
            name="entry", showlegend=False,
            hovertemplate=(f"ENTRY {ticker}<br>t={entry_sec:.0f}s<br>"
                           f"price={ep:.4f}<extra></extra>"),
        ), row=1, col=1)

        # Exit marker
        if reason == "exit_d":
            sym, col = "diamond", "#FF7F0E"
        elif reason == "luld_proximity":
            sym, col = "x", "#9467BD"
        elif reason == "epg_window_close":
            sym, col = "triangle-down", "#1F77B4"
        else:
            sym, col = "square", "#2CA02C"

        pnl_sign = "+" if pnl >= 0 else ""
        fig.add_trace(go.Scatter(
            x=[exit_sec], y=[xp],
            mode="markers",
            marker=dict(symbol=sym, size=10,
                        color=col, line=dict(color="black", width=1)),
            name=reason, showlegend=False,
            hovertemplate=(f"EXIT {reason}<br>t={exit_sec:.0f}s<br>"
                           f"price={xp:.4f}<br>pnl={pnl_sign}{pnl:.2f}%"
                           f"<extra></extra>"),
        ), row=1, col=1)

        # Connect entry to exit with thin line
        entry_px = prices[entry_idx] if entry_idx < N else ep
        exit_px  = prices[exit_idx]  if exit_idx < N  else xp
        line_col = "rgba(0,180,0,0.3)" if pnl >= 0 else "rgba(200,0,0,0.3)"
        fig.add_trace(go.Scatter(
            x=[entry_sec, exit_sec], y=[float(entry_px), float(exit_px)],
            mode="lines", line=dict(color=line_col, width=1, dash="dot"),
            showlegend=False,
        ), row=1, col=1)

    # Row 2: intensity I(t)
    valid_mask = ~np.isnan(intensity)
    if valid_mask.any():
        fig.add_trace(go.Scatter(
            x=ts_sec[valid_mask], y=intensity[valid_mask],
            mode="lines", name="I(t)", line=dict(color="#17BECF", width=1),
            showlegend=False,
        ), row=2, col=1)
    fig.add_hline(y=theta, line_dash="dash", line_color="#FF7F0E",
                  annotation_text=f"theta={theta}", row=2, col=1)

    # Row 3: EPG state as step plot
    state_y = epg_state.astype(float)
    fig.add_trace(go.Scatter(
        x=ts_sec, y=state_y,
        mode="lines", name="epg_state",
        line=dict(color="#7F7F7F", width=1, shape="hv"),
        fill="tozeroy", fillcolor="rgba(100,100,200,0.15)",
        showlegend=False,
    ), row=3, col=1)
    # State labels on y-axis
    fig.update_yaxes(
        tickvals=[0, 1, 2, 3],
        ticktext=["INACTIVE", "WARMUP", "PASS", "FAIL"],
        row=3, col=1,
    )

    # Legend annotation
    legend_items = [
        ("Entry", "triangle-up", "lime"),
        ("EXIT_D", "diamond", "#FF7F0E"),
        ("LULD", "x", "#9467BD"),
        ("EPG close", "triangle-down", "#1F77B4"),
    ]
    for i, (label, sym, col) in enumerate(legend_items):
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers",
            marker=dict(symbol=sym, size=10, color=col),
            name=label, showlegend=True,
        ), row=1, col=1)

    n_trades = len(trades)
    pf = trades["pnl_pct"].apply(lambda x: x if x > 0 else 0).sum()
    pf_l = abs(trades["pnl_pct"].apply(lambda x: x if x < 0 else 0).sum())
    pf_val = pf / pf_l if pf_l > 0 else float("inf")
    ttl = (f"{ticker} {date} — {n_trades} trades | "
           f"PF={pf_val:.3f} | "
           f"mean={trades['pnl_pct'].mean():.2f}%")

    fig.update_layout(
        title=ttl,
        height=700,
        xaxis_rangeslider_visible=False,
        xaxis3_title="Time (seconds from session start)",
    )
    fig.write_html(str(out_path))


def parse_args():
    p = argparse.ArgumentParser(description="Phase U per-event charts (T12)")
    p.add_argument("--base-results-dir", type=str,
                   default="results/phase_u/100_val_seed42")
    p.add_argument("--cache-dir", type=str,
                   default="results/phase_u/replay_caches")
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--max-events", type=int, default=None)
    p.add_argument("--theta", type=float, default=0.75)
    return p.parse_args()


def main():
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    base_dir  = repo_root / args.base_results_dir
    cache_dir = repo_root / args.cache_dir
    out_dir   = (repo_root / args.output_dir
                 if args.output_dir else base_dir / "event_charts")
    out_dir.mkdir(parents=True, exist_ok=True)

    per_trade = pd.read_parquet(base_dir / "per_trade.parquet")
    with open(base_dir / "per_event_summary.json") as f:
        per_ev = json.load(f)

    events = [(ev["ticker"], ev["date"])
              for ev in per_ev if ev.get("status") == "event"]
    if args.max_events:
        events = events[:args.max_events]

    print(f"Generating {len(events)} event charts to {out_dir} ...")
    n_ok = 0; n_skip = 0

    for ticker, date in events:
        ev_trades = per_trade[
            (per_trade["ticker"] == ticker) & (per_trade["date"] == date)
        ]
        if ev_trades.empty:
            n_skip += 1
            continue

        replay = _load_cache(cache_dir, ticker, date)
        if replay is None:
            # Try to generate on-the-fly
            try:
                replay = replay_event_with_intensity(
                    ticker=ticker, date=date, cache_dir=cache_dir
                )
            except Exception as e:
                print(f"  SKIP {ticker} {date}: {e}")
                n_skip += 1
                continue

        out_path = out_dir / f"{ticker}_{date}.html"
        try:
            _make_event_chart(ticker, date, replay, ev_trades,
                              theta=args.theta, out_path=out_path)
            n_ok += 1
            if n_ok % 10 == 0:
                print(f"  {n_ok}/{len(events)} done ...")
        except Exception as e:
            print(f"  ERROR {ticker} {date}: {e}")
            n_skip += 1

    print(f"Done: {n_ok} charts written, {n_skip} skipped.")


if __name__ == "__main__":
    main()
