#!/usr/bin/env python3
"""Phase U chart generation (T11).

Produces 7 Plotly HTML charts to results/phase_u/100_val_seed42/charts/:
  chart_01_pnl_distribution.html       - PnL histogram by exit reason
  chart_02_cumulative_pnl.html         - Cumulative PnL over time
  chart_03_hold_time_distribution.html - Hold time by exit reason
  chart_04_session_breakdown.html      - PF/win rate by session bucket
  chart_05_gap_gate_analysis.html      - Gap gate stats + intraday% distribution
  chart_06_exit_reason_breakdown.html  - Exit reason count + mean PnL bar chart
  chart_07_sensitivity_heatmap.html    - EXIT_D sensitivity sweep PF heatmap
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def load_data(base_dir: Path, sensitivity_dir: Path):
    per_trade = pd.read_parquet(base_dir / "per_trade.parquet")
    with open(base_dir / "run_summary.json") as f:
        summary = json.load(f)
    grid = None
    grid_path = sensitivity_dir / "grid_summary.json"
    if grid_path.exists():
        with open(grid_path) as f:
            grid = json.load(f)
    return per_trade, summary, grid


def chart_pnl_distribution(df: pd.DataFrame, out_path: Path) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    reasons = sorted(df["exit_reason"].unique())
    colors = {"exit_d": "#FF7F0E", "luld_proximity": "#9467BD",
               "epg_window_close": "#1F77B4", "session_end": "#2CA02C"}

    fig = make_subplots(rows=len(reasons) + 1, cols=1,
                        subplot_titles=[f"PnL % — {r}" for r in reasons] + ["All trades"],
                        vertical_spacing=0.06)

    for i, reason in enumerate(reasons, 1):
        sub = df[df["exit_reason"] == reason]["pnl_pct"]
        c = colors.get(reason, "#7F7F7F")
        fig.add_trace(go.Histogram(x=sub, name=reason, marker_color=c,
                                   nbinsx=40, showlegend=True), row=i, col=1)
        fig.add_vline(x=0, line_dash="dash", line_color="gray", row=i, col=1)

    fig.add_trace(go.Histogram(x=df["pnl_pct"], name="all", marker_color="#17BECF",
                               nbinsx=60, showlegend=True), row=len(reasons) + 1, col=1)
    fig.add_vline(x=0, line_dash="dash", line_color="gray",
                  row=len(reasons) + 1, col=1)

    fig.update_layout(title="Phase U — PnL Distribution by Exit Reason",
                      height=250 * (len(reasons) + 1), showlegend=True)
    fig.write_html(str(out_path))
    print(f"  Written: {out_path.name}")


def chart_cumulative_pnl(df: pd.DataFrame, out_path: Path) -> None:
    import plotly.graph_objects as go

    df_sorted = df.sort_values("entry_ts").copy()
    df_sorted["cum_pnl"] = df_sorted["pnl_pct"].cumsum()

    fig = go.Figure()
    for reason, c in [("exit_d", "#FF7F0E"), ("luld_proximity", "#9467BD"),
                       ("epg_window_close", "#1F77B4"), ("session_end", "#2CA02C")]:
        sub = df_sorted[df_sorted["exit_reason"] == reason]
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=sub.index, y=sub["cum_pnl"],
            mode="markers", name=reason, marker=dict(color=c, size=5),
        ))

    fig.add_trace(go.Scatter(
        x=df_sorted.index, y=df_sorted["cum_pnl"],
        mode="lines", name="cumulative", line=dict(color="black", width=1.5),
    ))
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(title="Phase U — Cumulative PnL (trade order)",
                      xaxis_title="Trade #", yaxis_title="Cumulative PnL %",
                      height=450)
    fig.write_html(str(out_path))
    print(f"  Written: {out_path.name}")


def chart_hold_time(df: pd.DataFrame, out_path: Path) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    reasons = sorted(df["exit_reason"].unique())
    colors = {"exit_d": "#FF7F0E", "luld_proximity": "#9467BD",
               "epg_window_close": "#1F77B4", "session_end": "#2CA02C"}
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=["Hold time (seconds)", "Hold time vs PnL %"])

    for reason in reasons:
        sub = df[df["exit_reason"] == reason]
        c = colors.get(reason, "#7F7F7F")
        fig.add_trace(go.Histogram(x=sub["hold_sec"], name=reason,
                                   marker_color=c, nbinsx=30, opacity=0.7),
                      row=1, col=1)
        fig.add_trace(go.Scatter(x=sub["hold_sec"], y=sub["pnl_pct"],
                                  mode="markers", name=reason,
                                  marker=dict(color=c, size=4), showlegend=False),
                      row=1, col=2)

    fig.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=2)
    fig.update_layout(title="Phase U — Hold Time Distribution",
                      height=450, barmode="overlay")
    fig.write_html(str(out_path))
    print(f"  Written: {out_path.name}")


def chart_session_breakdown(summary: dict, out_path: Path) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    sb = summary.get("session_breakdown", {})
    if not sb:
        print(f"  Skip {out_path.name}: no session_breakdown data")
        return

    buckets = list(sb.keys())
    pf_vals = [sb[b]["profit_factor"] for b in buckets]
    win_vals = [sb[b]["win_rate"] for b in buckets]
    n_vals   = [sb[b]["n_trades"] for b in buckets]
    mean_pnl = [sb[b]["mean_pnl_pct"] for b in buckets]

    fig = make_subplots(rows=1, cols=3,
                        subplot_titles=["Profit Factor", "Win Rate %", "Mean PnL %"])
    colors = ["#1F77B4", "#FF7F0E", "#2CA02C"]
    fig.add_trace(go.Bar(x=buckets, y=pf_vals, name="PF",
                          marker_color=colors[:len(buckets)], text=[f"{v:.3f}" for v in pf_vals],
                          textposition="outside"), row=1, col=1)
    fig.add_hline(y=1.0, line_dash="dash", line_color="gray", row=1, col=1)
    fig.add_trace(go.Bar(x=buckets, y=win_vals, name="Win%",
                          marker_color=colors[:len(buckets)], text=[f"{v:.1f}%" for v in win_vals],
                          textposition="outside", showlegend=False), row=1, col=2)
    fig.add_trace(go.Bar(x=buckets, y=mean_pnl, name="Mean PnL",
                          marker_color=colors[:len(buckets)], text=[f"{v:.3f}%" for v in mean_pnl],
                          textposition="outside", showlegend=False), row=1, col=3)

    total_label = [f"{b}<br>n={n}" for b, n in zip(buckets, n_vals)]
    for col_idx in range(1, 4):
        fig.update_xaxes(tickvals=buckets, ticktext=total_label, row=1, col=col_idx)

    fig.update_layout(title="Phase U — Session Bucket Breakdown", height=450)
    fig.write_html(str(out_path))
    print(f"  Written: {out_path.name}")


def chart_gap_gate(df: pd.DataFrame, summary: dict, out_path: Path) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    gg = summary.get("gap_gate", {})
    intrad = gg.get("intraday_pct_at_entry", {})

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=["Gap gate stats", "Intraday % at entry distribution"])

    labels = ["Pass edges", "Blocked by gap (window expired)", "Queued entries", "Total trades"]
    vals = [
        gg.get("pass_edges_total", 0),
        gg.get("blocked_by_gap", 0),
        gg.get("queued_entries", 0),
        summary.get("n_trades", 0),
    ]
    fig.add_trace(go.Bar(x=labels, y=vals,
                          marker_color=["#1F77B4", "#D62728", "#FF7F0E", "#2CA02C"],
                          text=[str(v) for v in vals], textposition="outside"),
                  row=1, col=1)

    fig.add_trace(go.Histogram(x=df["intraday_pct_at_entry"] * 100,
                                nbinsx=30, marker_color="#1F77B4", name="intraday%"),
                  row=1, col=2)
    fig.add_vline(x=30.0, line_dash="dash", line_color="red", row=1, col=2,
                  annotation_text="30% threshold", annotation_position="top right")

    fig.update_layout(title="Phase U — Gap Gate Analysis", height=450, showlegend=False)
    fig.write_html(str(out_path))
    print(f"  Written: {out_path.name}")


def chart_exit_reason_breakdown(df: pd.DataFrame, out_path: Path) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    reasons = sorted(df["exit_reason"].unique())
    colors = {"exit_d": "#FF7F0E", "luld_proximity": "#9467BD",
               "epg_window_close": "#1F77B4", "session_end": "#2CA02C"}
    color_list = [colors.get(r, "#7F7F7F") for r in reasons]

    n_trades_by_reason = [len(df[df["exit_reason"] == r]) for r in reasons]
    mean_pnl_by_reason = [float(df[df["exit_reason"] == r]["pnl_pct"].mean()) for r in reasons]
    win_rate_by_reason = [float((df[df["exit_reason"] == r]["pnl_pct"] > 0).mean() * 100)
                           for r in reasons]

    fig = make_subplots(rows=1, cols=3,
                        subplot_titles=["Trade count", "Mean PnL %", "Win rate %"])
    fig.add_trace(go.Bar(x=reasons, y=n_trades_by_reason, marker_color=color_list,
                          text=n_trades_by_reason, textposition="outside"), row=1, col=1)
    fig.add_trace(go.Bar(x=reasons, y=mean_pnl_by_reason, marker_color=color_list,
                          text=[f"{v:.3f}%" for v in mean_pnl_by_reason],
                          textposition="outside", showlegend=False), row=1, col=2)
    fig.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=2)
    fig.add_trace(go.Bar(x=reasons, y=win_rate_by_reason, marker_color=color_list,
                          text=[f"{v:.1f}%" for v in win_rate_by_reason],
                          textposition="outside", showlegend=False), row=1, col=3)

    fig.update_layout(title="Phase U — Exit Reason Breakdown", height=450, showlegend=False)
    fig.write_html(str(out_path))
    print(f"  Written: {out_path.name}")


def chart_sensitivity_heatmap(grid: dict, out_path: Path) -> None:
    import plotly.graph_objects as go

    if grid is None:
        print(f"  Skip {out_path.name}: no sensitivity grid data")
        return

    thetas = grid["theta_grid"]
    taus   = grid["tau_grid"]
    combos = {(c["theta"], c["tau_min_sec"]): c for c in grid["combos"]}

    # Build PF matrix (rows=theta, cols=tau_min)
    pf_matrix = []
    n_exits_matrix = []
    for theta in thetas:
        row_pf = []
        row_ne = []
        for tau in taus:
            c = combos.get((theta, tau), {})
            row_pf.append(c.get("profit_factor") or 0.0)
            row_ne.append(c.get("n_exit_d_fired", 0))
        pf_matrix.append(row_pf)
        n_exits_matrix.append(row_ne)

    pf_arr = np.array(pf_matrix)

    # Annotate with n_exit_d fired
    text_matrix = []
    for i, theta in enumerate(thetas):
        row = []
        for j, tau in enumerate(taus):
            c = combos.get((theta, tau), {})
            pf = c.get("profit_factor") or 0.0
            ne = c.get("n_exit_d_fired", 0)
            row.append(f"PF={pf:.3f}<br>n_exit_d={ne}")
        text_matrix.append(row)

    fig = go.Figure(data=go.Heatmap(
        z=pf_arr,
        x=[f"tau={t}s" for t in taus],
        y=[f"theta={th:.2f}" for th in thetas],
        colorscale="RdYlGn",
        zmid=1.0,
        text=text_matrix,
        texttemplate="%{text}",
        hovertemplate="theta=%{y} tau=%{x}<br>%{text}<extra></extra>",
    ))
    fig.add_shape(
        type="rect",
        x0=-0.5, x1=len(taus) - 0.5,
        y0=thetas.index(0.75) - 0.5, y1=thetas.index(0.75) + 0.5,
        line=dict(color="black", width=2),
        fillcolor="rgba(0,0,0,0)",
    )
    fig.update_layout(
        title="Phase U EXIT_D Sensitivity — Profit Factor (black box = Phase U default theta=0.75)",
        xaxis_title="tau_min (seconds)",
        yaxis_title="theta (intensity imbalance threshold)",
        height=500,
    )
    fig.write_html(str(out_path))
    print(f"  Written: {out_path.name}")


def parse_args():
    p = argparse.ArgumentParser(description="Phase U chart generation (T11)")
    p.add_argument("--base-results-dir", type=str,
                   default="results/phase_u/100_val_seed42")
    p.add_argument("--sensitivity-dir", type=str,
                   default="results/phase_u/sensitivity")
    p.add_argument("--output-dir", type=str, default=None,
                   help="Override output dir (default: base_results_dir/charts)")
    return p.parse_args()


def main():
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    base_dir  = repo_root / args.base_results_dir
    sens_dir  = repo_root / args.sensitivity_dir
    out_dir   = (repo_root / args.output_dir
                 if args.output_dir else base_dir / "charts")
    out_dir.mkdir(parents=True, exist_ok=True)

    per_trade, summary, grid = load_data(base_dir, sens_dir)
    print(f"Loaded {len(per_trade)} trades. Generating 7 charts to {out_dir} ...")

    chart_pnl_distribution(per_trade, out_dir / "chart_01_pnl_distribution.html")
    chart_cumulative_pnl(per_trade, out_dir / "chart_02_cumulative_pnl.html")
    chart_hold_time(per_trade, out_dir / "chart_03_hold_time_distribution.html")
    chart_session_breakdown(summary, out_dir / "chart_04_session_breakdown.html")
    chart_gap_gate(per_trade, summary, out_dir / "chart_05_gap_gate_analysis.html")
    chart_exit_reason_breakdown(per_trade, out_dir / "chart_06_exit_reason_breakdown.html")
    chart_sensitivity_heatmap(grid, out_dir / "chart_07_sensitivity_heatmap.html")

    print("Done.")


if __name__ == "__main__":
    main()
