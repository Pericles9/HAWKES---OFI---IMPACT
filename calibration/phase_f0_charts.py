#!/usr/bin/env python3
"""
Phase F0 — Setup filter candlestick charts with pass/fail shading.
Shows 1m candles + Q_tilde trajectory + individual signal scores.
"""
import json
import sys
import argparse
from pathlib import Path

import numpy as np


def generate_chart(ticker: str, date: str, mom_pct: float, output_dir: Path):
    """Generate a single interactive chart for one event."""
    from data.loaders.trades import load_trades, _session_ns_bounds
    from data.schemas.mom_db import NS_PER_SECOND
    from core.filters.setup_filter import _build_1min_bars, _compute_setup_signals, _check_sustained
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    # Load trades (unfiltered)
    td = load_trades(ticker, date, mom_pct, session_filter=False)
    start_ns, end_ns = _session_ns_bounds(date)

    # Build 1m bars
    opens, highs, lows, closes, volumes, dvols, bar_starts = _build_1min_bars(
        td.timestamps, td.prices, td.sizes, start_ns, end_ns
    )
    n_bars = len(opens)
    if n_bars < 15:
        print(f"  Skipping {ticker} {date}: only {n_bars} bars")
        return

    # Compute signals
    range_scores, vol_scores, thin_scores, body_scores, q_raw, q_tilde = (
        _compute_setup_signals(opens, highs, lows, closes, volumes, dvols)
    )

    # Check sustained
    passes, first_qualify, last_fail, min_q = _check_sustained(
        q_tilde, 0.65, 15, 65, 0.75
    )

    # Bar times in minutes from session start
    bar_minutes = (bar_starts - start_ns).astype(np.float64) / (60 * NS_PER_SECOND)

    # Build time labels (ET hours:minutes)
    bar_labels = []
    for bm in bar_minutes:
        et_hour = 4 + bm / 60  # session starts at 4am ET
        h = int(et_hour)
        m = int((et_hour - h) * 60)
        bar_labels.append(f"{h:02d}:{m:02d}")

    # --- Build figure ---
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.50, 0.25, 0.25],
        subplot_titles=("1m Candles", "Q_tilde", "Signal Scores"),
    )

    # Determine pass/fail regions for background shading
    # Track consecutive bars above threshold
    consecutive = 0
    qualified = False
    qualify_state = np.zeros(n_bars, dtype=bool)  # True when currently in sustained pass

    for i in range(n_bars):
        thr = 0.75 if i < 65 else 0.65
        if q_tilde[i] >= thr:
            consecutive += 1
            if consecutive >= 15:
                # Mark all 15 bars in the qualifying window and ongoing
                for j in range(max(0, i - 14), i + 1):
                    qualify_state[j] = True
                qualified = True
        else:
            consecutive = 0

    # If qualified once, mark all subsequent above-threshold bars too
    if qualified:
        in_pass = False
        for i in range(n_bars):
            if qualify_state[i]:
                in_pass = True
            elif in_pass:
                thr = 0.75 if i < 65 else 0.65
                if q_tilde[i] >= thr:
                    qualify_state[i] = True
                else:
                    in_pass = False

    # Add background shading for pass/fail regions
    # Find contiguous regions
    def find_regions(state_arr, bar_mins):
        regions = []
        i = 0
        while i < len(state_arr):
            val = state_arr[i]
            j = i
            while j < len(state_arr) and state_arr[j] == val:
                j += 1
            x0 = bar_mins[i] - 0.5
            x1 = bar_mins[min(j, len(bar_mins)) - 1] + 0.5
            regions.append((x0, x1, val))
            i = j
        return regions

    regions = find_regions(qualify_state, bar_minutes)

    for x0, x1, is_pass in regions:
        color = "rgba(0,200,0,0.08)" if is_pass else "rgba(200,0,0,0.08)"
        for row in [1, 2, 3]:
            fig.add_vrect(
                x0=x0, x1=x1,
                fillcolor=color,
                layer="below",
                line_width=0,
                row=row, col=1,
            )

    # Row 1: Candlesticks
    candle_colors = []
    for i in range(n_bars):
        candle_colors.append("green" if closes[i] >= opens[i] else "red")

    fig.add_trace(
        go.Candlestick(
            x=bar_minutes,
            open=opens,
            high=highs,
            low=lows,
            close=closes,
            increasing_line_color="green",
            decreasing_line_color="red",
            name="Price",
            showlegend=False,
        ),
        row=1, col=1,
    )

    # Row 2: Q_tilde
    fig.add_trace(
        go.Scatter(
            x=bar_minutes, y=q_tilde,
            mode="lines", name="Q_tilde",
            line=dict(color="blue", width=2),
        ),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=bar_minutes, y=q_raw,
            mode="lines", name="Q_raw",
            line=dict(color="lightblue", width=1, dash="dot"),
        ),
        row=2, col=1,
    )
    # Threshold lines
    fig.add_hline(y=0.65, line_dash="dash", line_color="black", line_width=1.5,
                  annotation_text="0.65", row=2, col=1)
    fig.add_hline(y=0.75, line_dash="dot", line_color="gray", line_width=1,
                  annotation_text="0.75 (warmup)", row=2, col=1)

    # Warmup region
    if n_bars > 65:
        fig.add_vrect(
            x0=bar_minutes[0] - 0.5, x1=bar_minutes[min(64, n_bars - 1)],
            fillcolor="rgba(200,200,0,0.1)", layer="below", line_width=0,
            annotation_text="warmup", annotation_position="top left",
            row=2, col=1,
        )

    # Row 3: Individual signal scores
    fig.add_trace(
        go.Scatter(x=bar_minutes, y=range_scores, mode="lines",
                   name="Range", line=dict(color="orange", width=1.5)),
        row=3, col=1,
    )
    fig.add_trace(
        go.Scatter(x=bar_minutes, y=vol_scores, mode="lines",
                   name="Volume", line=dict(color="purple", width=1.5)),
        row=3, col=1,
    )
    fig.add_trace(
        go.Scatter(x=bar_minutes, y=thin_scores, mode="lines",
                   name="Thinness", line=dict(color="teal", width=1.5)),
        row=3, col=1,
    )
    fig.add_trace(
        go.Scatter(x=bar_minutes, y=body_scores, mode="lines",
                   name="Body", line=dict(color="brown", width=1.5)),
        row=3, col=1,
    )

    # First qualify bar marker
    if first_qualify >= 0:
        fig.add_vline(
            x=bar_minutes[first_qualify], line_dash="solid",
            line_color="green", line_width=2,
            annotation_text="First Qualify",
            row=2, col=1,
        )

    # Layout
    status = "PASS" if passes else "FAIL"
    mean_q = float(np.mean(q_tilde))

    fig.update_layout(
        title=f"{ticker} {date} | {status} | mean_Q={mean_q:.3f} | {n_bars} bars",
        height=900,
        width=1400,
        xaxis3_title="Minutes from session start (4am ET)",
        yaxis_title="Price",
        yaxis2_title="Q_tilde",
        yaxis3_title="Score",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_rangeslider_visible=False,
    )

    fig.update_yaxes(range=[0, 1.05], row=2, col=1)
    fig.update_yaxes(range=[0, 1.05], row=3, col=1)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"f0_{ticker}_{date}_{status}.html"
    fig.write_html(str(out_path))
    print(f"  Saved: {out_path}")


def select_events(results_path: Path, n: int = 12):
    """Pick representative events: mix of PASS, FAIL, and edge cases."""
    with open(results_path) as f:
        events = json.load(f)

    success = [e for e in events if e.get("status") == "success" and e.get("n_bars", 0) > 30]

    # Sort into buckets
    pass_events = [e for e in success if e.get("label") == "PASS" and e.get("passes")]
    fail_events = [e for e in success if e.get("label") == "FAIL" and not e.get("passes")]
    # Edge: auto-labeled PASS but filter fails, or vice versa
    edge_pass_nofilt = [e for e in success if e.get("label") == "PASS" and not e.get("passes")]
    edge_fail_filt = [e for e in success if e.get("label") == "FAIL" and e.get("passes")]

    rng = np.random.RandomState(42)

    picks = []
    # 4 clear PASS (spread across mean_Q range)
    if pass_events:
        sorted_pass = sorted(pass_events, key=lambda e: e["mean_q_tilde"])
        indices = np.linspace(0, len(sorted_pass) - 1, min(4, len(sorted_pass)), dtype=int)
        picks.extend([sorted_pass[i] for i in indices])

    # 4 clear FAIL
    if fail_events:
        sorted_fail = sorted(fail_events, key=lambda e: e["mean_q_tilde"])
        indices = np.linspace(0, len(sorted_fail) - 1, min(4, len(sorted_fail)), dtype=int)
        picks.extend([sorted_fail[i] for i in indices])

    # 2 edge: PASS label but filter fails
    if edge_pass_nofilt:
        idx = rng.choice(len(edge_pass_nofilt), size=min(2, len(edge_pass_nofilt)), replace=False)
        picks.extend([edge_pass_nofilt[i] for i in idx])

    # 2 edge: FAIL label but filter passes
    if edge_fail_filt:
        idx = rng.choice(len(edge_fail_filt), size=min(2, len(edge_fail_filt)), replace=False)
        picks.extend([edge_fail_filt[i] for i in idx])

    return picks[:n]


def main():
    parser = argparse.ArgumentParser(description="Phase F0: Generate candlestick charts")
    parser.add_argument("--n-charts", type=int, default=12,
                        help="Number of charts to generate (default: 12)")
    parser.add_argument("--specific", type=str, default=None,
                        help="Specific ticker_date to chart (e.g., AAPL_2024-01-15)")
    args = parser.parse_args()

    output_dir = Path("results/phase_f0/charts")
    results_path = Path("results/phase_f0/phase_f0_per_event.json")

    if not results_path.exists():
        print("ERROR: Run phase_f0_filter_validation.py first")
        sys.exit(1)

    # Numba warmup
    print("Warming up Numba...")
    from core.filters.setup_filter import _build_1min_bars, _compute_setup_signals
    from data.schemas.mom_db import NS_PER_SECOND
    _dummy_ts = np.array([0, 60 * NS_PER_SECOND], dtype=np.int64)
    _dummy_p = np.array([10.0, 10.1], dtype=np.float64)
    _dummy_s = np.array([100, 100], dtype=np.int64)
    _build_1min_bars(_dummy_ts, _dummy_p, _dummy_s, 0, 120 * NS_PER_SECOND)
    o, h, l, c = np.array([10.0]), np.array([10.1]), np.array([9.9]), np.array([10.05])
    v, dv = np.array([100], dtype=np.int64), np.array([1000.0])
    _compute_setup_signals(o, h, l, c, v, dv)
    print("Warmup done.")

    if args.specific:
        parts = args.specific.split("_", 1)
        ticker, date = parts[0], parts[1]
        with open(results_path) as f:
            events = json.load(f)
        match = [e for e in events if e["ticker"] == ticker and e["date"] == date]
        if not match:
            print(f"Event not found: {ticker} {date}")
            sys.exit(1)
        ev = match[0]
        generate_chart(ticker, date, ev["mom_pct"], output_dir)
    else:
        picks = select_events(results_path, args.n_charts)
        print(f"Generating {len(picks)} charts...")
        for ev in picks:
            print(f"  {ev['ticker']} {ev['date']} label={ev.get('label')} passes={ev.get('passes')}")
            generate_chart(ev["ticker"], ev["date"], ev["mom_pct"], output_dir)

    print(f"\nAll charts saved to {output_dir}")


if __name__ == "__main__":
    main()
