"""
Phase H4 supplemental charts — per-event distributions and heatmap.

Outputs (results/phase_h/h4_full_val/charts/):
  08_event_pnl_distribution.html
  09_trades_per_event_distribution.html
  10_trades_vs_pnl_heatmap.html
"""
import json
import os
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

EVENT_SUMMARY_PATH = r"d:\Trading Research\hawkes-ofi-impact\results\phase_h\h4_full_val\event_level_summary.json"
CHARTS_DIR = r"d:\Trading Research\hawkes-ofi-impact\results\phase_h\h4_full_val\charts"

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

with open(EVENT_SUMMARY_PATH) as f:
    events = json.load(f)

pnl      = np.array([e["total_pnl_usd"]   for e in events])
n_trades = np.array([e["n_trades"]         for e in events])
pf       = np.array([e["profit_factor"]    for e in events])
wr       = np.array([e["win_rate"]         for e in events])
mean_pct = np.array([e["mean_pnl_pct"]     for e in events])
tickers  = [e["ticker"] for e in events]
dates    = [e["date"]   for e in events]
ids      = [e["event_id"] for e in events]

N = len(events)

# ---------------------------------------------------------------------------
# Chart 08 — Per-event PnL distribution
# ---------------------------------------------------------------------------

def chart_08_event_pnl_distribution() -> str:
    wins   = pnl[pnl >  0]
    losses = pnl[pnl <= 0]

    # bin edges: ~$25 bins from -425 to 2800
    bin_edges = np.arange(-425, 2825, 25)

    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.72, 0.28],
        vertical_spacing=0.10,
        subplot_titles=[
            "Per-Event Total PnL Distribution (USD) — 1,088 events",
            "Cumulative % of events by PnL",
        ],
    )

    # --- row 1: stacked histogram (wins green, losses red) ---
    fig.add_trace(
        go.Histogram(
            x=losses,
            name="Loss events",
            xbins=dict(start=bin_edges[0], end=bin_edges[-1], size=25),
            marker_color="rgba(214, 39, 40, 0.75)",
            hovertemplate="PnL bucket: %{x}<br>Count: %{y}<extra></extra>",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Histogram(
            x=wins,
            name="Win events",
            xbins=dict(start=bin_edges[0], end=bin_edges[-1], size=25),
            marker_color="rgba(44, 160, 44, 0.75)",
            hovertemplate="PnL bucket: %{x}<br>Count: %{y}<extra></extra>",
        ),
        row=1, col=1,
    )

    # vertical reference lines
    mean_val   = float(np.mean(pnl))
    median_val = float(np.median(pnl))
    p5_val     = float(np.percentile(pnl, 5))

    for val, label, color, dash in [
        (median_val, f"Median ${median_val:.0f}", "#1f77b4", "solid"),
        (mean_val,   f"Mean ${mean_val:.0f}",     "#ff7f0e", "dash"),
        (p5_val,     f"5th pct ${p5_val:.0f}",    "#9467bd", "dot"),
    ]:
        fig.add_vline(x=val, line_color=color, line_dash=dash,
                      annotation_text=label,
                      annotation_font_color=color,
                      annotation_position="top right",
                      row=1, col=1)

    # --- row 2: ECDF ---
    sorted_pnl = np.sort(pnl)
    ecdf_y     = np.arange(1, N + 1) / N * 100
    fig.add_trace(
        go.Scatter(
            x=sorted_pnl,
            y=ecdf_y,
            mode="lines",
            name="Cumulative %",
            line=dict(color="#1f77b4", width=2),
            fill="tozeroy",
            fillcolor="rgba(31,119,180,0.12)",
            customdata=np.stack([sorted_pnl, ecdf_y], axis=1),
            hovertemplate="PnL: $%{x:.2f}<br>Cumulative: %{y:.1f}%<extra></extra>",
        ),
        row=2, col=1,
    )
    # 0-line on ECDF
    fig.add_vline(x=0, line_color="rgba(214,39,40,0.5)", line_dash="dash",
                  row=2, col=1)

    # annotations: win rate, total PnL
    win_pct = 100 * np.sum(pnl > 0) / N
    fig.add_annotation(
        xref="paper", yref="paper", x=0.98, y=0.97,
        text=(
            f"<b>Events: {N}</b><br>"
            f"Win rate: {win_pct:.1f}%<br>"
            f"Total PnL: ${np.sum(pnl):,.0f}<br>"
            f"Mean: ${mean_val:.0f} | Median: ${median_val:.0f}<br>"
            f"Worst: ${np.min(pnl):.0f} | Best: ${np.max(pnl):.0f}"
        ),
        showarrow=False, align="right",
        bgcolor="rgba(255,255,255,0.85)",
        bordercolor="#cccccc", borderwidth=1,
        font=dict(size=11),
    )

    fig.update_layout(
        barmode="stack",
        height=620,
        template="plotly_white",
        legend=dict(x=0.75, y=0.88),
        margin=dict(l=60, r=40, t=60, b=40),
    )
    fig.update_xaxes(title_text="Total PnL per event (USD)", row=1, col=1,
                     range=[-450, 2825])
    fig.update_xaxes(title_text="Total PnL per event (USD)", row=2, col=1,
                     range=[-450, 2825])
    fig.update_yaxes(title_text="# events", row=1, col=1)
    fig.update_yaxes(title_text="Cumulative %", row=2, col=1)

    out = os.path.join(CHARTS_DIR, "08_event_pnl_distribution.html")
    fig.write_html(out, include_plotlyjs="cdn")
    return out


# ---------------------------------------------------------------------------
# Chart 09 — Trades per event distribution
# ---------------------------------------------------------------------------

def chart_09_trades_per_event() -> str:
    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.68, 0.32],
        vertical_spacing=0.10,
        subplot_titles=[
            "Trades per Event Distribution — 1,088 events",
            "Mean PnL/event (USD) by trades-per-event bucket",
        ],
    )

    # bin by 10-trade buckets up to 500, then lump 500+
    bin_edges = list(range(0, 510, 10)) + [n_trades.max() + 1]
    counts, edges = np.histogram(n_trades, bins=bin_edges)
    centers       = [(edges[i] + edges[i + 1]) / 2 for i in range(len(counts))]

    # colour gradient: teal→purple by bucket index
    n_bins  = len(counts)
    colours = [
        f"hsl({200 + int(120 * i / max(n_bins - 1, 1))},60%,50%)"
        for i in range(n_bins)
    ]

    fig.add_trace(
        go.Bar(
            x=centers,
            y=counts,
            name="Events",
            marker_color=colours,
            customdata=np.stack([edges[:-1], edges[1:], counts], axis=1),
            hovertemplate=(
                "Trades: %{customdata[0]:.0f}–%{customdata[1]:.0f}<br>"
                "Events: %{y}<extra></extra>"
            ),
        ),
        row=1, col=1,
    )

    # mean / median reference lines
    med_t = float(np.median(n_trades))
    mea_t = float(np.mean(n_trades))
    for val, lbl, col, dash in [
        (med_t, f"Median {med_t:.0f}", "#1f77b4", "solid"),
        (mea_t, f"Mean {mea_t:.0f}",   "#ff7f0e", "dash"),
    ]:
        fig.add_vline(x=val, line_color=col, line_dash=dash,
                      annotation_text=lbl, annotation_font_color=col,
                      annotation_position="top right", row=1, col=1)

    # --- row 2: mean event PnL per bucket ---
    bucket_pnl_means = []
    bucket_pnl_sems  = []
    for i in range(len(counts)):
        lo, hi = edges[i], edges[i + 1]
        mask   = (n_trades >= lo) & (n_trades < hi)
        subset = pnl[mask]
        if len(subset) > 0:
            bucket_pnl_means.append(float(np.mean(subset)))
            bucket_pnl_sems.append(float(np.std(subset) / max(np.sqrt(len(subset)), 1)))
        else:
            bucket_pnl_means.append(0.0)
            bucket_pnl_sems.append(0.0)

    bar_colors = ["rgba(44,160,44,0.7)" if v >= 0 else "rgba(214,39,40,0.7)"
                  for v in bucket_pnl_means]

    fig.add_trace(
        go.Bar(
            x=centers,
            y=bucket_pnl_means,
            error_y=dict(type="data", array=bucket_pnl_sems, visible=True,
                         color="rgba(100,100,100,0.5)", thickness=1),
            name="Mean event PnL",
            marker_color=bar_colors,
            customdata=np.stack([edges[:-1], edges[1:],
                                  bucket_pnl_means, bucket_pnl_sems], axis=1),
            hovertemplate=(
                "Trades: %{customdata[0]:.0f}–%{customdata[1]:.0f}<br>"
                "Mean PnL: $%{customdata[2]:.2f}<br>"
                "SE: $%{customdata[3]:.2f}<extra></extra>"
            ),
        ),
        row=2, col=1,
    )
    fig.add_hline(y=0, line_color="rgba(0,0,0,0.3)", line_dash="dash",
                  row=2, col=1)

    fig.add_annotation(
        xref="paper", yref="paper", x=0.98, y=0.97,
        text=(
            f"<b>Median: {med_t:.0f} trades/event</b><br>"
            f"Mean: {mea_t:.0f} | Max: {int(n_trades.max())}<br>"
            f"1st pct: {int(np.percentile(n_trades,1))} | "
            f"99th pct: {int(np.percentile(n_trades,99))}"
        ),
        showarrow=False, align="right",
        bgcolor="rgba(255,255,255,0.85)",
        bordercolor="#cccccc", borderwidth=1,
        font=dict(size=11),
    )

    fig.update_layout(
        height=580,
        template="plotly_white",
        showlegend=False,
        margin=dict(l=60, r=40, t=60, b=40),
    )
    fig.update_xaxes(title_text="Trades per event", row=1, col=1)
    fig.update_xaxes(title_text="Trades per event", row=2, col=1)
    fig.update_yaxes(title_text="# events", row=1, col=1)
    fig.update_yaxes(title_text="Mean PnL (USD)", row=2, col=1)

    out = os.path.join(CHARTS_DIR, "09_trades_per_event_distribution.html")
    fig.write_html(out, include_plotlyjs="cdn")
    return out


# ---------------------------------------------------------------------------
# Chart 10 — 2D heatmap: trades vs PnL per event
# ---------------------------------------------------------------------------

def chart_10_trades_vs_pnl_heatmap() -> str:
    """
    2D density heatmap.  Axis design:
      - X: n_trades, capped at 500 (99.3% of events), 30 bins = ~17-trade bins
      - Y: total_pnl_usd, capped at [-400, +1000] (98% of events), 40 bins = ~35 USD bins
    Both axes use uniform bins so cell area is constant → density reads correctly.
    Events outside caps are clamped to the edge bin so no events are dropped.
    A marginal histogram sits on each axis for shape context.
    """
    TRADE_CAP = 500
    PNL_LO    = -400
    PNL_HI    = 1000
    N_BINS_X  = 30   # ~17 trades / bin
    N_BINS_Y  = 40   # ~35 USD / bin

    # clamp (keeps all 1,088 events; extreme outliers fold into edge bins)
    x = np.clip(n_trades, 0, TRADE_CAP).astype(float)
    y = np.clip(pnl, PNL_LO, PNL_HI)

    x_edges = np.linspace(0, TRADE_CAP, N_BINS_X + 1)
    y_edges = np.linspace(PNL_LO, PNL_HI, N_BINS_Y + 1)

    H, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges])
    # H[i, j] = count of events in (x_bin i, y_bin j)
    # Plotly Heatmap x=cols, y=rows -> transpose
    H_plot = H.T  # shape (N_BINS_Y, N_BINS_X)

    x_centers = (x_edges[:-1] + x_edges[1:]) / 2
    y_centers = (y_edges[:-1] + y_edges[1:]) / 2

    # hover text matrix
    hover = []
    for j in range(N_BINS_Y):
        row_text = []
        for i in range(N_BINS_X):
            cnt = int(H_plot[j, i])
            row_text.append(
                f"Trades: {x_edges[i]:.0f}–{x_edges[i+1]:.0f}<br>"
                f"PnL: ${y_edges[j]:.0f}–${y_edges[j+1]:.0f}<br>"
                f"Events: {cnt}"
            )
        hover.append(row_text)

    # ---- figure layout with marginals ----
    fig = make_subplots(
        rows=2, cols=2,
        column_widths=[0.78, 0.22],
        row_heights=[0.22, 0.78],
        horizontal_spacing=0.02,
        vertical_spacing=0.02,
        subplot_titles=["", "Trades/event", "PnL/event (USD)", ""],
    )

    # -- main heatmap (row 2, col 1) --
    fig.add_trace(
        go.Heatmap(
            x=x_centers,
            y=y_centers,
            z=H_plot,
            text=hover,
            hoverinfo="text",
            colorscale="YlOrRd",
            colorbar=dict(
                title="Events",
                len=0.6,
                y=0.3,
                thickness=14,
            ),
            zsmooth=False,  # raw counts, no interpolation
        ),
        row=2, col=1,
    )

    # zero-profit line
    fig.add_hline(y=0, line_color="rgba(0,100,200,0.6)",
                  line_dash="dash", line_width=1.5, row=2, col=1)

    # scatter overlay: small semi-transparent dots so outlier structure shows
    # only plot events in range; out-of-range are folded into edge bins already
    in_range_mask = (n_trades <= TRADE_CAP) & (pnl >= PNL_LO) & (pnl <= PNL_HI)
    fig.add_trace(
        go.Scatter(
            x=n_trades[in_range_mask].astype(float),
            y=pnl[in_range_mask],
            mode="markers",
            marker=dict(
                size=3,
                color="rgba(0, 0, 0, 0.18)",
                line=dict(width=0),
            ),
            name="events",
            text=[ids[i] for i in range(N) if in_range_mask[i]],
            customdata=np.stack([
                n_trades[in_range_mask],
                pnl[in_range_mask],
                pf[in_range_mask],
                wr[in_range_mask],
            ], axis=1),
            hovertemplate=(
                "<b>%{text}</b><br>"
                "Trades: %{customdata[0]:.0f}<br>"
                "PnL: $%{customdata[1]:.2f}<br>"
                "PF: %{customdata[2]:.3f}<br>"
                "Win rate: %{customdata[3]:.1%}<extra></extra>"
            ),
        ),
        row=2, col=1,
    )

    # -- top marginal: trades histogram (row 1, col 1) --
    t_counts, _ = np.histogram(x, bins=x_edges)
    fig.add_trace(
        go.Bar(
            x=x_centers,
            y=t_counts,
            marker_color="rgba(100, 100, 200, 0.55)",
            showlegend=False,
            hovertemplate="Trades: %{x:.0f}<br>Events: %{y}<extra></extra>",
        ),
        row=1, col=1,
    )

    # -- right marginal: PnL histogram (row 2, col 2) --
    p_counts, _ = np.histogram(y, bins=y_edges)
    fig.add_trace(
        go.Bar(
            x=p_counts,
            y=y_centers,
            orientation="h",
            marker_color=[
                "rgba(214,39,40,0.55)" if yc < 0 else "rgba(44,160,44,0.55)"
                for yc in y_centers
            ],
            showlegend=False,
            hovertemplate="PnL: $%{y:.0f}<br>Events: %{x}<extra></extra>",
        ),
        row=2, col=2,
    )

    # ---- layout ----
    n_outside = int(np.sum(~in_range_mask))
    title_str = (
        "Trades vs PnL per Event — Heat Density (1,088 events)<br>"
        f"<sup>X capped at {TRADE_CAP} trades, Y capped at [${PNL_LO}, ${PNL_HI}]"
        f" — {n_outside} events folded into edge bins</sup>"
    )

    fig.update_layout(
        title=dict(text=title_str, x=0.04, font=dict(size=14)),
        height=700,
        template="plotly_white",
        showlegend=False,
        margin=dict(l=60, r=20, t=80, b=50),
        bargap=0,
    )
    fig.update_xaxes(title_text="Trades per event", row=2, col=1,
                     range=[0, TRADE_CAP])
    fig.update_yaxes(title_text="Total PnL per event (USD)", row=2, col=1,
                     range=[PNL_LO, PNL_HI])
    fig.update_xaxes(showticklabels=False, row=1, col=1)
    fig.update_yaxes(showticklabels=False, row=2, col=2)
    # remove subplot title placeholders for empty quadrant
    fig.layout.annotations[0].text = ""  # top-right empty quadrant title

    out = os.path.join(CHARTS_DIR, "10_trades_vs_pnl_heatmap.html")
    fig.write_html(out, include_plotlyjs="cdn")
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    os.makedirs(CHARTS_DIR, exist_ok=True)

    print("Generating chart 08 — per-event PnL distribution...")
    p = chart_08_event_pnl_distribution()
    print(f"  -> {p}")

    print("Generating chart 09 — trades per event distribution...")
    p = chart_09_trades_per_event()
    print(f"  -> {p}")

    print("Generating chart 10 — trades vs PnL heatmap...")
    p = chart_10_trades_vs_pnl_heatmap()
    print(f"  -> {p}")

    print("Done.")
