"""
Phase H4 supplemental charts — per-event distributions (pct basis).

Outputs (results/phase_h/h4_full_val/charts/):
  11_event_pnl_pct_distribution.html
  12_trades_per_event_pct.html
  13_trades_vs_pnl_pct_heatmap.html
"""
import json
import os
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

EVENT_SUMMARY_PATH = r"d:\Trading Research\hawkes-ofi-impact\results\phase_h\h4_full_val\event_level_summary.json"
CHARTS_DIR = r"d:\Trading Research\hawkes-ofi-impact\results\phase_h\h4_full_val\charts"

with open(EVENT_SUMMARY_PATH) as f:
    events = json.load(f)

pnl_pct  = np.array([e["total_pnl_pct"]  for e in events])
n_trades = np.array([e["n_trades"]        for e in events])
pf       = np.array([e["profit_factor"]   for e in events])
wr       = np.array([e["win_rate"]        for e in events])
ids      = [e["event_id"] for e in events]
N        = len(events)


# ---------------------------------------------------------------------------
# Chart 11 — Per-event PnL % distribution
# ---------------------------------------------------------------------------

def chart_11_event_pnl_pct_distribution() -> str:
    wins   = pnl_pct[pnl_pct >  0]
    losses = pnl_pct[pnl_pct <= 0]

    # ~5 pct bins from -110 to 700
    bin_edges = np.arange(-110, 705, 5)

    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.72, 0.28],
        vertical_spacing=0.10,
        subplot_titles=[
            "Per-Event Total PnL % Distribution — 1,088 events",
            "Cumulative % of events by PnL %",
        ],
    )

    fig.add_trace(
        go.Histogram(
            x=losses,
            name="Loss events",
            xbins=dict(start=bin_edges[0], end=bin_edges[-1], size=5),
            marker_color="rgba(214, 39, 40, 0.75)",
            hovertemplate="PnL%% bucket: %{x}<br>Count: %{y}<extra></extra>",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Histogram(
            x=wins,
            name="Win events",
            xbins=dict(start=bin_edges[0], end=bin_edges[-1], size=5),
            marker_color="rgba(44, 160, 44, 0.75)",
            hovertemplate="PnL%% bucket: %{x}<br>Count: %{y}<extra></extra>",
        ),
        row=1, col=1,
    )

    mean_val   = float(np.mean(pnl_pct))
    median_val = float(np.median(pnl_pct))
    p5_val     = float(np.percentile(pnl_pct, 5))

    for val, label, color, dash in [
        (median_val, f"Median {median_val:.1f}%", "#1f77b4", "solid"),
        (mean_val,   f"Mean {mean_val:.1f}%",     "#ff7f0e", "dash"),
        (p5_val,     f"5th pct {p5_val:.1f}%",    "#9467bd", "dot"),
    ]:
        fig.add_vline(x=val, line_color=color, line_dash=dash,
                      annotation_text=label, annotation_font_color=color,
                      annotation_position="top right", row=1, col=1)

    sorted_pct = np.sort(pnl_pct)
    ecdf_y     = np.arange(1, N + 1) / N * 100
    fig.add_trace(
        go.Scatter(
            x=sorted_pct,
            y=ecdf_y,
            mode="lines",
            name="Cumulative %",
            line=dict(color="#1f77b4", width=2),
            fill="tozeroy",
            fillcolor="rgba(31,119,180,0.12)",
            hovertemplate="PnL%%: %{x:.2f}<br>Cumulative: %{y:.1f}%%<extra></extra>",
        ),
        row=2, col=1,
    )
    fig.add_vline(x=0, line_color="rgba(214,39,40,0.5)", line_dash="dash",
                  row=2, col=1)

    win_pct = 100 * np.sum(pnl_pct > 0) / N
    fig.add_annotation(
        xref="paper", yref="paper", x=0.98, y=0.97,
        text=(
            f"<b>Events: {N}</b><br>"
            f"Win rate: {win_pct:.1f}%<br>"
            f"Total PnL%%: {np.sum(pnl_pct):,.0f}<br>"
            f"Mean: {mean_val:.1f}%% | Median: {median_val:.1f}%%<br>"
            f"Worst: {np.min(pnl_pct):.1f}%% | Best: {np.max(pnl_pct):.1f}%%"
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
    fig.update_xaxes(title_text="Total PnL %% per event", row=1, col=1,
                     range=[-115, 705])
    fig.update_xaxes(title_text="Total PnL %% per event", row=2, col=1,
                     range=[-115, 705])
    fig.update_yaxes(title_text="# events", row=1, col=1)
    fig.update_yaxes(title_text="Cumulative %%", row=2, col=1)

    out = os.path.join(CHARTS_DIR, "11_event_pnl_pct_distribution.html")
    fig.write_html(out, include_plotlyjs="cdn")
    return out


# ---------------------------------------------------------------------------
# Chart 12 — Trades per event + mean PnL% per bucket
# ---------------------------------------------------------------------------

def chart_12_trades_per_event_pct() -> str:
    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.68, 0.32],
        vertical_spacing=0.10,
        subplot_titles=[
            "Trades per Event Distribution — 1,088 events",
            "Mean PnL %% per event by trades-per-event bucket",
        ],
    )

    bin_edges = list(range(0, 510, 10)) + [int(n_trades.max()) + 1]
    counts, edges = np.histogram(n_trades, bins=bin_edges)
    centers = [(edges[i] + edges[i + 1]) / 2 for i in range(len(counts))]

    n_bins  = len(counts)
    colours = [
        f"hsl({200 + int(120 * i / max(n_bins - 1, 1))},60%,50%)"
        for i in range(n_bins)
    ]

    fig.add_trace(
        go.Bar(
            x=centers, y=counts,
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

    med_t = float(np.median(n_trades))
    mea_t = float(np.mean(n_trades))
    for val, lbl, col, dash in [
        (med_t, f"Median {med_t:.0f}", "#1f77b4", "solid"),
        (mea_t, f"Mean {mea_t:.0f}",   "#ff7f0e", "dash"),
    ]:
        fig.add_vline(x=val, line_color=col, line_dash=dash,
                      annotation_text=lbl, annotation_font_color=col,
                      annotation_position="top right", row=1, col=1)

    bucket_means = []
    bucket_sems  = []
    for i in range(len(counts)):
        lo, hi = edges[i], edges[i + 1]
        mask   = (n_trades >= lo) & (n_trades < hi)
        subset = pnl_pct[mask]
        if len(subset) > 0:
            bucket_means.append(float(np.mean(subset)))
            bucket_sems.append(float(np.std(subset) / max(np.sqrt(len(subset)), 1)))
        else:
            bucket_means.append(0.0)
            bucket_sems.append(0.0)

    bar_colors = [
        "rgba(44,160,44,0.7)" if v >= 0 else "rgba(214,39,40,0.7)"
        for v in bucket_means
    ]

    fig.add_trace(
        go.Bar(
            x=centers, y=bucket_means,
            error_y=dict(type="data", array=bucket_sems, visible=True,
                         color="rgba(100,100,100,0.5)", thickness=1),
            name="Mean PnL%%",
            marker_color=bar_colors,
            customdata=np.stack([edges[:-1], edges[1:],
                                  bucket_means, bucket_sems], axis=1),
            hovertemplate=(
                "Trades: %{customdata[0]:.0f}–%{customdata[1]:.0f}<br>"
                "Mean PnL%%: %{customdata[2]:.2f}%%<br>"
                "SE: %{customdata[3]:.2f}<extra></extra>"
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
    fig.update_yaxes(title_text="Mean PnL %% per event", row=2, col=1)

    out = os.path.join(CHARTS_DIR, "12_trades_per_event_pct.html")
    fig.write_html(out, include_plotlyjs="cdn")
    return out


# ---------------------------------------------------------------------------
# Chart 13 — 2D heatmap: trades vs PnL% per event
# ---------------------------------------------------------------------------

def chart_13_trades_vs_pnl_pct_heatmap() -> str:
    TRADE_CAP = 500
    PNL_LO    = -110
    PNL_HI    = 300   # p97 is ~200%, cap at 300 keeps density high
    N_BINS_X  = 30    # ~17 trades/bin
    N_BINS_Y  = 41    # ~10 pct/bin within [-110, 300]

    x = np.clip(n_trades, 0, TRADE_CAP).astype(float)
    y = np.clip(pnl_pct, PNL_LO, PNL_HI)

    x_edges = np.linspace(0, TRADE_CAP, N_BINS_X + 1)
    y_edges = np.linspace(PNL_LO, PNL_HI, N_BINS_Y + 1)

    H, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges])
    H_plot  = H.T  # shape (N_BINS_Y, N_BINS_X)

    x_centers = (x_edges[:-1] + x_edges[1:]) / 2
    y_centers = (y_edges[:-1] + y_edges[1:]) / 2

    hover = []
    for j in range(N_BINS_Y):
        row_text = []
        for i in range(N_BINS_X):
            cnt = int(H_plot[j, i])
            row_text.append(
                f"Trades: {x_edges[i]:.0f}–{x_edges[i+1]:.0f}<br>"
                f"PnL: {y_edges[j]:.0f}%%–{y_edges[j+1]:.0f}%%<br>"
                f"Events: {cnt}"
            )
        hover.append(row_text)

    fig = make_subplots(
        rows=2, cols=2,
        column_widths=[0.78, 0.22],
        row_heights=[0.22, 0.78],
        horizontal_spacing=0.02,
        vertical_spacing=0.02,
        subplot_titles=["", "", "", ""],
    )

    # main heatmap
    fig.add_trace(
        go.Heatmap(
            x=x_centers,
            y=y_centers,
            z=H_plot,
            text=hover,
            hoverinfo="text",
            colorscale="YlOrRd",
            colorbar=dict(title="Events", len=0.6, y=0.3, thickness=14),
            zsmooth=False,
        ),
        row=2, col=1,
    )

    # zero-profit line
    fig.add_hline(y=0, line_color="rgba(0,100,200,0.6)",
                  line_dash="dash", line_width=1.5, row=2, col=1)

    # scatter overlay
    in_range = (n_trades <= TRADE_CAP) & (pnl_pct >= PNL_LO) & (pnl_pct <= PNL_HI)
    fig.add_trace(
        go.Scatter(
            x=n_trades[in_range].astype(float),
            y=pnl_pct[in_range],
            mode="markers",
            marker=dict(size=3, color="rgba(0,0,0,0.18)", line=dict(width=0)),
            text=[ids[i] for i in range(N) if in_range[i]],
            customdata=np.stack([
                n_trades[in_range],
                pnl_pct[in_range],
                pf[in_range],
                wr[in_range],
            ], axis=1),
            hovertemplate=(
                "<b>%{text}</b><br>"
                "Trades: %{customdata[0]:.0f}<br>"
                "PnL: %{customdata[1]:.2f}%%<br>"
                "PF: %{customdata[2]:.3f}<br>"
                "Win rate: %{customdata[3]:.1%%}<extra></extra>"
            ),
            showlegend=False,
        ),
        row=2, col=1,
    )

    # top marginal: trades histogram
    t_counts, _ = np.histogram(x, bins=x_edges)
    fig.add_trace(
        go.Bar(
            x=x_centers, y=t_counts,
            marker_color="rgba(100,100,200,0.55)",
            showlegend=False,
            hovertemplate="Trades: %{x:.0f}<br>Events: %{y}<extra></extra>",
        ),
        row=1, col=1,
    )

    # right marginal: PnL% histogram
    p_counts, _ = np.histogram(y, bins=y_edges)
    fig.add_trace(
        go.Bar(
            x=p_counts, y=y_centers,
            orientation="h",
            marker_color=[
                "rgba(214,39,40,0.55)" if yc < 0 else "rgba(44,160,44,0.55)"
                for yc in y_centers
            ],
            showlegend=False,
            hovertemplate="PnL%%: %{y:.1f}<br>Events: %{x}<extra></extra>",
        ),
        row=2, col=2,
    )

    n_outside = int(np.sum(~in_range))
    title_str = (
        "Trades vs PnL %% per Event — Heat Density (1,088 events)<br>"
        f"<sup>X capped at {TRADE_CAP} trades, Y capped at [{PNL_LO}%%, {PNL_HI}%%]"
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
    fig.update_yaxes(title_text="Total PnL %% per event", row=2, col=1,
                     range=[PNL_LO, PNL_HI])
    fig.update_xaxes(showticklabels=False, row=1, col=1)
    fig.update_yaxes(showticklabels=False, row=2, col=2)

    out = os.path.join(CHARTS_DIR, "13_trades_vs_pnl_pct_heatmap.html")
    fig.write_html(out, include_plotlyjs="cdn")
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    os.makedirs(CHARTS_DIR, exist_ok=True)

    print("Generating chart 11 — per-event PnL pct distribution...")
    print(f"  -> {chart_11_event_pnl_pct_distribution()}")

    print("Generating chart 12 — trades per event + mean pnl pct...")
    print(f"  -> {chart_12_trades_per_event_pct()}")

    print("Generating chart 13 — trades vs pnl pct heatmap...")
    print(f"  -> {chart_13_trades_vs_pnl_pct_heatmap()}")

    print("Done.")
