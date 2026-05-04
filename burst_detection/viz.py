"""Plotly event chart with burst bands overlaid."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from burst_detection.detect import BurstRecord

# Discrete color palette for L values (up to 8 distinct L values)
_L_COLORS = [
    "rgba(255, 99, 71, 0.25)",    # tomato
    "rgba(30, 144, 255, 0.25)",   # dodgerblue
    "rgba(50, 205, 50, 0.25)",    # limegreen
    "rgba(255, 165, 0, 0.25)",    # orange
    "rgba(148, 103, 189, 0.25)",  # purple
    "rgba(255, 20, 147, 0.25)",   # deeppink
    "rgba(0, 206, 209, 0.25)",    # darkturquoise
    "rgba(255, 215, 0, 0.25)",    # gold
]

_L_COLORS_SOLID = [
    "rgb(255, 99, 71)",
    "rgb(30, 144, 255)",
    "rgb(50, 205, 50)",
    "rgb(255, 165, 0)",
    "rgb(148, 103, 189)",
    "rgb(255, 20, 147)",
    "rgb(0, 206, 209)",
    "rgb(255, 215, 0)",
]


def _downsample_lttb(x: np.ndarray, y: np.ndarray, n_out: int) -> tuple[np.ndarray, np.ndarray]:
    """Largest-Triangle-Three-Buckets downsampling.

    Reduces a time series to n_out points while preserving visual shape.
    """
    n = len(x)
    if n <= n_out:
        return x, y

    out_x = np.empty(n_out, dtype=x.dtype)
    out_y = np.empty(n_out, dtype=y.dtype)

    # Always keep first and last
    out_x[0], out_y[0] = x[0], y[0]
    out_x[-1], out_y[-1] = x[-1], y[-1]

    bucket_size = (n - 2) / (n_out - 2)

    a_idx = 0  # index of previous selected point

    for i in range(1, n_out - 1):
        # Current bucket range
        bucket_start = int((i - 1) * bucket_size) + 1
        bucket_end = int(i * bucket_size) + 1
        bucket_end = min(bucket_end, n)

        # Next bucket range (for average)
        next_start = int(i * bucket_size) + 1
        next_end = int((i + 1) * bucket_size) + 1
        next_end = min(next_end, n)

        # Average of next bucket
        avg_x = np.mean(x[next_start:next_end].astype(np.float64))
        avg_y = np.mean(y[next_start:next_end])

        # Find point in current bucket that forms largest triangle
        best_idx = bucket_start
        best_area = -1.0

        ax = float(x[a_idx])
        ay = float(y[a_idx])

        for j in range(bucket_start, bucket_end):
            area = abs(
                (float(x[j]) - ax) * (avg_y - ay)
                - (float(x[j]) - ax) * (avg_y - ay)
                + (avg_x - ax) * (float(y[j]) - ay)
                - (float(y[j]) - ay) * (avg_x - ax)
            ) * 0.5
            # Simplified: triangle area = 0.5 * |x1(y2-y3) + x2(y3-y1) + x3(y1-y2)|
            area = abs(
                ax * (float(y[j]) - avg_y)
                + float(x[j]) * (avg_y - ay)
                + avg_x * (ay - float(y[j]))
            )
            if area > best_area:
                best_area = area
                best_idx = j

        out_x[i] = x[best_idx]
        out_y[i] = y[best_idx]
        a_idx = best_idx

    return out_x, out_y


def plot_event_with_bursts(
    trades: pd.DataFrame,
    bursts: list[BurstRecord],
    output_path: str,
    ticker: str,
    date: str,
    params: dict,
) -> go.Figure:
    """Plot full-event price line with burst bands overlaid.

    Single chart: price line + colored vertical bands per burst.
    Saves HTML to output_path. Returns Figure for inline display.
    """
    fig = go.Figure()

    # -- Price line (downsampled for performance) --
    timestamps = trades["timestamp"].values
    prices = trades["price"].values.astype(np.float64)

    max_points = 5000
    if len(timestamps) > max_points:
        # Convert to int64 for LTTB
        ts_int = timestamps.astype(np.int64)
        ds_ts, ds_prices = _downsample_lttb(ts_int, prices, max_points)
        ds_timestamps = pd.to_datetime(ds_ts, unit="ns", utc=True)
    else:
        ds_timestamps = pd.to_datetime(timestamps, utc=True)
        ds_prices = prices

    # Convert to ET for display
    ds_timestamps_et = ds_timestamps.tz_convert("America/New_York")

    fig.add_trace(go.Scatter(
        x=ds_timestamps_et,
        y=ds_prices,
        mode="lines",
        name="Price",
        line=dict(color="rgb(31, 31, 31)", width=1),
        hovertemplate="%{x|%H:%M:%S}<br>$%{y:.4f}<extra></extra>",
    ))

    # -- Burst bands --
    # Build L -> color mapping
    unique_L = sorted(set(b.L for b in bursts))
    L_color_map = {}
    for i, L_val in enumerate(unique_L):
        idx = i % len(_L_COLORS)
        L_color_map[L_val] = (_L_COLORS[idx], _L_COLORS_SOLID[idx])

    # Track which L values we've added to legend
    legend_added = set()

    for burst in bursts:
        fill_color, solid_color = L_color_map[burst.L]

        t_onset_et = burst.T_onset.tz_convert("America/New_York") if burst.T_onset.tzinfo else burst.T_onset.tz_localize("UTC").tz_convert("America/New_York")
        t_end_et = burst.T_end.tz_convert("America/New_York") if burst.T_end.tzinfo else burst.T_end.tz_localize("UTC").tz_convert("America/New_York")

        fig.add_vrect(
            x0=t_onset_et,
            x1=t_end_et,
            fillcolor=fill_color,
            line_width=0,
            layer="below",
        )

        # Add invisible marker at burst midpoint for hover
        mid_time = t_onset_et + (t_end_et - t_onset_et) / 2

        # Find approximate price at midpoint
        mid_ns = int((burst.T_onset.value + burst.T_end.value) / 2)
        price_idx = np.searchsorted(timestamps.astype(np.int64), mid_ns)
        price_idx = min(price_idx, len(prices) - 1)
        mid_price = prices[price_idx]

        show_legend = burst.L not in legend_added
        legend_added.add(burst.L)

        fig.add_trace(go.Scatter(
            x=[mid_time],
            y=[mid_price],
            mode="markers",
            marker=dict(size=8, color=solid_color, symbol="diamond"),
            name=f"L={burst.L}s",
            legendgroup=f"L={burst.L}s",
            showlegend=show_legend,
            hovertemplate=(
                f"<b>L={burst.L}s</b><br>"
                f"price_z: {burst.price_z:.2f}<br>"
                f"tape_z: {burst.tape_z:.2f}<br>"
                f"move: {burst.price_move_pct:+.3f}%<br>"
                f"onset: {t_onset_et.strftime('%H:%M:%S')}<br>"
                f"end: {t_end_et.strftime('%H:%M:%S')}<br>"
                f"L_set: {burst.L_set}<br>"
                f"bars: {burst.bar_count}"
                "<extra></extra>"
            ),
        ))

    # -- Layout --
    params_str = f"z>{params.get('z_thresh', '?')} L={params.get('L_set', '?')}"
    fig.update_layout(
        title=f"{ticker} {date} | {len(bursts)} bursts | {params_str}",
        xaxis_title="Time (ET)",
        yaxis_title="Price ($)",
        xaxis=dict(rangeslider=dict(visible=True, thickness=0.05)),
        template="plotly_white",
        height=600,
        hovermode="closest",
    )

    # Save HTML
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out), include_plotlyjs="cdn")

    return fig
