"""
Phase F — MFE/MAE Excursion Charts

Saves each chart as a self-contained HTML file (Plotly JS bundled inline)
in results/phase_f/charts/. Open any file in a browser with no server required.

Usage:
    python calibration/phase_f_charts.py
"""

import json
import pathlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ── paths ────────────────────────────────────────────────────────────────────
ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results" / "phase_f"
TRADES_PATH = RESULTS_DIR / "phase_f_trades.parquet"
SCATTER_PATH = RESULTS_DIR / "phase_f_scatter_sample.parquet"
SUMMARY_PATH = RESULTS_DIR / "phase_f_summary.json"
CHARTS_DIR = RESULTS_DIR / "charts"

# ── colors ───────────────────────────────────────────────────────────────────
EXIT_COLORS = {
    "EXIT_1": "#e74c3c",
    "EXIT_2": "#2ecc71",
    "EXIT_3": "#3498db",
    "EXIT_4": "#9b59b6",
}
OUTCOME_COLORS = {"win": "#2ecc71", "loss": "#e74c3c"}
PLOTLY_TEMPLATE = "plotly_white"


def load_data():
    df = pd.read_parquet(TRADES_PATH)
    scatter = pd.read_parquet(SCATTER_PATH)
    with open(SUMMARY_PATH) as f:
        summary = json.load(f)

    assert abs(len(df) - 15557) <= 10, f"Trade count {len(df)} outside 15,557 ± 10"
    assert df.mfe_pct.isna().sum() == 0, "NaN in mfe_pct"
    assert df.mae_pct.isna().sum() == 0, "NaN in mae_pct"
    assert (df.mfe_pct < df.mae_pct).sum() == 0, "MFE < MAE found (sign error)"

    df["outcome"] = np.where(df["pnl_pct"] > 0, "win", "loss")
    return df, scatter, summary


def save(fig: go.Figure, name: str) -> None:
    path = CHARTS_DIR / name
    fig.write_html(str(path), include_plotlyjs=True, full_html=True)
    print(f"  {path.name}  ({path.stat().st_size // 1024} KB)")


# ── Chart 1 ──────────────────────────────────────────────────────────────────

def chart1_mae_box(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for etype in ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]:
        sub = df[df.exit_type == etype]
        fig.add_trace(go.Box(y=sub.mae_pct, name=etype,
                             marker_color=EXIT_COLORS[etype], boxpoints=False))
    fig.update_layout(title="MAE Distribution by Exit Type",
                      yaxis_title="MAE (%)", xaxis_title="Exit Type",
                      template=PLOTLY_TEMPLATE, height=500)
    return fig


# ── Chart 2 ──────────────────────────────────────────────────────────────────

def chart2_mfe_box(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for etype in ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]:
        sub = df[df.exit_type == etype]
        fig.add_trace(go.Box(y=sub.mfe_pct, name=etype,
                             marker_color=EXIT_COLORS[etype], boxpoints=False))
    fig.update_layout(title="MFE Distribution by Exit Type",
                      yaxis_title="MFE (%)", xaxis_title="Exit Type",
                      template=PLOTLY_TEMPLATE, height=500)
    return fig


# ── Chart 3 ──────────────────────────────────────────────────────────────────

def chart3_scatter_by_exit(scatter: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for etype in ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]:
        sub = scatter[scatter.exit_type == etype]
        fig.add_trace(go.Scattergl(x=sub.mae_pct, y=sub.mfe_pct, mode="markers",
                                   marker=dict(size=3, color=EXIT_COLORS[etype], opacity=0.4),
                                   name=etype))
    extent = max(abs(scatter.mae_pct.min()), abs(scatter.mfe_pct.max()), 3)
    fig.add_trace(go.Scatter(x=[-extent, 0], y=[extent, 0], mode="lines",
                             line=dict(color="gray", dash="dash", width=1),
                             name="y = -x"))
    fig.update_layout(title="MFE vs MAE — All Exit Types",
                      xaxis_title="MAE (%)", yaxis_title="MFE (%)",
                      template=PLOTLY_TEMPLATE, height=600)
    return fig


# ── Chart 4 ──────────────────────────────────────────────────────────────────

def chart4_scatter_by_outcome(scatter: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for outcome in ["loss", "win"]:
        sub = scatter[scatter.outcome == outcome]
        fig.add_trace(go.Scattergl(x=sub.mae_pct, y=sub.mfe_pct, mode="markers",
                                   marker=dict(size=3, color=OUTCOME_COLORS[outcome], opacity=0.4),
                                   name=outcome.capitalize()))
    extent = max(abs(scatter.mae_pct.min()), abs(scatter.mfe_pct.max()), 3)
    fig.add_trace(go.Scatter(x=[-extent, 0], y=[extent, 0], mode="lines",
                             line=dict(color="gray", dash="dash", width=1),
                             name="y = -x"))
    fig.update_layout(title="MFE vs MAE — Win vs Loss",
                      xaxis_title="MAE (%)", yaxis_title="MFE (%)",
                      template=PLOTLY_TEMPLATE, height=600)
    return fig


# ── Chart 5 ──────────────────────────────────────────────────────────────────

def chart5_exit1_loss_mae_hist(df: pd.DataFrame) -> go.Figure:
    sub = df[(df.exit_type == "EXIT_1") & (df.pnl_pct < 0)]
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=sub.mae_pct, xbins=dict(size=0.05),
                               marker_color="#e74c3c", opacity=0.8, name="EXIT_1 losses"))
    for val in [-0.20, -0.40, -0.75]:
        fig.add_vline(x=val, line_dash="dash", line_color="#888",
                      annotation_text=f"{val:.2f}%", annotation_position="top")
    fig.update_layout(title="EXIT_1 Losses — MAE Distribution",
                      xaxis_title="MAE (%)", yaxis_title="Count",
                      template=PLOTLY_TEMPLATE, height=450)
    return fig


# ── Chart 6 ──────────────────────────────────────────────────────────────────

def chart6_exit1_loss_mfe_hist(df: pd.DataFrame) -> go.Figure:
    sub = df[(df.exit_type == "EXIT_1") & (df.pnl_pct < 0)]
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=sub.mfe_pct, xbins=dict(size=0.05),
                               marker_color="#e67e22", opacity=0.8, name="EXIT_1 losses"))
    fig.add_vline(x=0.20, line_dash="dash", line_color="#888",
                  annotation_text="0.20%", annotation_position="top")
    fig.update_layout(title="EXIT_1 Losses — MFE Before Reversal",
                      xaxis_title="MFE (%)", yaxis_title="Count",
                      template=PLOTLY_TEMPLATE, height=450)
    return fig


# ── Chart 7 ──────────────────────────────────────────────────────────────────

def chart7_winner_mae_hist(df: pd.DataFrame) -> go.Figure:
    sub = df[df.pnl_pct > 0]
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=sub.mae_pct, xbins=dict(size=0.05),
                               marker_color="#2ecc71", opacity=0.8, name="Winners"))
    for val in [-0.20, -0.40]:
        fig.add_vline(x=val, line_dash="dash", line_color="#888",
                      annotation_text=f"{val:.2f}%", annotation_position="top")
    fig.update_layout(title="Winners — Max Adverse Excursion",
                      xaxis_title="MAE (%)", yaxis_title="Count",
                      template=PLOTLY_TEMPLATE, height=450)
    return fig


# ── Chart 8 ──────────────────────────────────────────────────────────────────

def chart8_exit1_pnl_vs_mae(df: pd.DataFrame) -> go.Figure:
    sub = df[df.exit_type == "EXIT_1"]
    fig = go.Figure()
    for outcome in ["loss", "win"]:
        s = sub[sub.outcome == outcome]
        fig.add_trace(go.Scattergl(x=s.mae_pct, y=s.pnl_pct, mode="markers",
                                   marker=dict(size=3, color=OUTCOME_COLORS[outcome], opacity=0.4),
                                   name=outcome.capitalize()))
    fig.update_layout(title="EXIT_1 — PnL vs MAE",
                      xaxis_title="MAE (%)", yaxis_title="PnL (%)",
                      template=PLOTLY_TEMPLATE, height=500)
    return fig


# ── Chart 9 ──────────────────────────────────────────────────────────────────

def chart9_exit1_pnl_vs_mfe(df: pd.DataFrame) -> go.Figure:
    sub = df[df.exit_type == "EXIT_1"]
    fig = go.Figure()
    for outcome in ["loss", "win"]:
        s = sub[sub.outcome == outcome]
        fig.add_trace(go.Scattergl(x=s.mfe_pct, y=s.pnl_pct, mode="markers",
                                   marker=dict(size=3, color=OUTCOME_COLORS[outcome], opacity=0.4),
                                   name=outcome.capitalize()))
    fig.update_layout(title="EXIT_1 — PnL vs MFE",
                      xaxis_title="MFE (%)", yaxis_title="PnL (%)",
                      template=PLOTLY_TEMPLATE, height=500)
    return fig


# ── Chart 10 ─────────────────────────────────────────────────────────────────

def chart10_mae_heatmap(df: pd.DataFrame) -> go.Figure:
    lo = float(np.percentile(df.mae_pct, 1))
    hi = float(np.percentile(df.mae_pct, 99))
    step = max(round((hi - lo) / 15, 2), 0.05)
    bins = np.arange(lo, hi + step, step)
    bin_labels = [f"{b:.2f}" for b in bins[:-1]]
    rows, row_labels = [], []
    for etype in ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]:
        for outcome in ["win", "loss"]:
            sub = df[(df.exit_type == etype) & (df.outcome == outcome)]
            counts, _ = np.histogram(sub.mae_pct.clip(lo, hi), bins=bins)
            rows.append(counts)
            row_labels.append(f"{etype} {outcome}")
    z = np.array(rows)
    fig = go.Figure(data=go.Heatmap(
        z=z, x=bin_labels, y=row_labels, colorscale="Greys",
        text=z, texttemplate="%{text}",
        hovertemplate="MAE bin: %{x}<br>Group: %{y}<br>Count: %{z}<extra></extra>",
    ))
    fig.update_layout(title="Trade Count Heatmap — Exit Type × Outcome × MAE",
                      xaxis_title="MAE bin (%)",
                      template=PLOTLY_TEMPLATE, height=450)
    return fig


# ── Chart 11 ─────────────────────────────────────────────────────────────────

def chart11_mfe_heatmap(df: pd.DataFrame) -> go.Figure:
    lo = float(np.percentile(df.mfe_pct, 1))
    hi = float(np.percentile(df.mfe_pct, 99))
    step = max(round((hi - lo) / 15, 2), 0.05)
    bins = np.arange(lo, hi + step, step)
    bin_labels = [f"{b:.2f}" for b in bins[:-1]]
    rows, row_labels = [], []
    for etype in ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]:
        for outcome in ["win", "loss"]:
            sub = df[(df.exit_type == etype) & (df.outcome == outcome)]
            counts, _ = np.histogram(sub.mfe_pct.clip(lo, hi), bins=bins)
            rows.append(counts)
            row_labels.append(f"{etype} {outcome}")
    z = np.array(rows)
    fig = go.Figure(data=go.Heatmap(
        z=z, x=bin_labels, y=row_labels, colorscale="Greys",
        text=z, texttemplate="%{text}",
        hovertemplate="MFE bin: %{x}<br>Group: %{y}<br>Count: %{z}<extra></extra>",
    ))
    fig.update_layout(title="Trade Count Heatmap — Exit Type × Outcome × MFE",
                      xaxis_title="MFE bin (%)",
                      template=PLOTLY_TEMPLATE, height=450)
    return fig


# ── Chart 12 ─────────────────────────────────────────────────────────────────

def chart12_exit1_holdtime_vs_mae(df: pd.DataFrame) -> go.Figure:
    sub = df[(df.exit_type == "EXIT_1") & (df.pnl_pct < 0)]
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=sub.hold_time_sec, y=sub.mae_pct, mode="markers",
                               marker=dict(size=3, color="#e74c3c", opacity=0.4),
                               name="EXIT_1 losses"))
    fig.update_layout(title="EXIT_1 Losses — Hold Time vs MAE",
                      xaxis_title="Hold Time (sec)", yaxis_title="MAE (%)",
                      template=PLOTLY_TEMPLATE, height=500)
    return fig


# ── Chart 13 ─────────────────────────────────────────────────────────────────

def chart13_ofi_quartile_mae(df: pd.DataFrame) -> go.Figure:
    df = df.copy()
    df["ofi_q"] = pd.qcut(df.ofi_norm_at_entry, 4, labels=["Q1", "Q2", "Q3", "Q4"])
    fig = go.Figure()
    for outcome in ["loss", "win"]:
        for q in ["Q1", "Q2", "Q3", "Q4"]:
            sub = df[(df.ofi_q == q) & (df.outcome == outcome)]
            fig.add_trace(go.Box(y=sub.mae_pct, name=f"{q} {outcome}",
                                 marker_color=OUTCOME_COLORS[outcome], boxpoints=False))
    fig.update_layout(title="MAE by OFI_norm Quartile",
                      yaxis_title="MAE (%)",
                      template=PLOTLY_TEMPLATE, height=500)
    return fig


# ── Chart 14 — raw percentile tables ─────────────────────────────────────────

def chart14_percentile_tables(summary: dict) -> None:
    """Save a standalone HTML file with all summary tables (no Plotly needed)."""

    def tbl(rows: list[list], headers: list[str]) -> str:
        h = "<tr>" + "".join(f"<th>{c}</th>" for c in headers) + "</tr>"
        body = "".join(
            "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
            for row in rows
        )
        return f"<table>{h}{body}</table>"

    parts = ["<h2>Step 3A — MAE Percentiles by Exit Type</h2>"]
    step3a = summary["step_3a_mae_mfe_by_exit"]
    pct_keys = ["p10", "p25", "p50", "p75", "p90"]
    rows = []
    for et in ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]:
        ed = step3a[et]
        mae = ed["mae_percentiles"]
        rows.append([et, ed["count"]] + [mae.get(k, "") for k in pct_keys])
    parts.append(tbl(rows, ["Exit Type", "n"] + pct_keys))

    parts.append("<h2>Step 3A — MFE Percentiles by Exit Type</h2>")
    rows = []
    for et in ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]:
        ed = step3a[et]
        mfe = ed["mfe_percentiles"]
        rows.append([et, ed["count"]] + [mfe.get(k, "") for k in pct_keys])
    parts.append(tbl(rows, ["Exit Type", "n"] + pct_keys))

    parts.append("<h2>Step 3C — EXIT_1 Loss Deep Dive</h2>")
    s3c = summary["step_3c_exit1_loss_deep_dive"]
    pct_keys_ext = ["p10", "p25", "p50", "p75", "p90", "p95"]
    for label, key in [("PnL", "pnl_percentiles"), ("MAE", "mae_percentiles"), ("MFE", "mfe_percentiles")]:
        pcts = s3c.get(key, {})
        parts.append(f"<h3>{label} Percentiles (n={s3c['count']})</h3>")
        parts.append(tbl([[pcts.get(k, "") for k in pct_keys_ext]], pct_keys_ext))
    parts.append("<h3>Critical Fractions</h3>")
    parts.append(tbl(
        [["frac_mfe_lt_005", s3c.get("frac_mfe_lt_005", "")],
         ["frac_mfe_gt_020", s3c.get("frac_mfe_gt_020", "")],
         ["frac_exit_near_worst", s3c.get("frac_exit_near_worst", "")]],
        ["Metric", "Value"]
    ))

    parts.append("<h2>Step 3D — EXIT_1 by OFI Quartile</h2>")
    s3d = summary["step_3d_exit1_by_ofi_quartile"]
    rows = []
    for q in ["Q1", "Q2", "Q3", "Q4"]:
        qd = s3d[q]
        rows.append([q, qd.get("n", ""), qd.get("median_mae", ""), qd.get("median_pnl", "")])
    parts.append(tbl(rows, ["Quartile", "n", "Median MAE (%)", "Median PnL (%)"]))
    parts.append(f"<p>MAE range across quartiles: {s3d.get('mae_range_across_quartiles_bps', '?')} bps</p>")

    parts.append("<h2>Step 3E — Winner Drawdown</h2>")
    s3e = summary["step_3e_winner_drawdown"]
    mae_pcts = s3e.get("mae_percentiles", {})
    parts.append(f"<h3>MAE Percentiles (n={s3e['count']})</h3>")
    parts.append(tbl([[mae_pcts.get(k, "") for k in pct_keys]], pct_keys))
    parts.append(tbl(
        [["frac_mae_lt_neg020", s3e.get("frac_mae_lt_neg020", "")],
         ["frac_mae_lt_neg040", s3e.get("frac_mae_lt_neg040", "")]],
        ["Metric", "Value"]
    ))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Phase F — Percentile Tables</title>
<style>
  body {{ font-family: -apple-system, sans-serif; max-width: 900px; margin: 40px auto; padding: 20px; }}
  table {{ border-collapse: collapse; margin: 10px 0 20px 0; font-size: 13px; }}
  th, td {{ border: 1px solid #ccc; padding: 4px 10px; text-align: right; }}
  th {{ background: #f0f0f0; text-align: center; }}
  td:first-child, th:first-child {{ text-align: left; }}
</style>
</head>
<body>
<h1>Phase F — Raw Percentile Tables</h1>
{"".join(parts)}
</body>
</html>"""

    path = CHARTS_DIR / "chart_14_percentile_tables.html"
    path.write_text(html, encoding="utf-8")
    print(f"  {path.name}  ({path.stat().st_size // 1024} KB)")


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    df, scatter, summary = load_data()
    print(f"  {len(df):,} trades, {len(scatter):,} scatter sample")

    print("Writing charts...")
    save(chart1_mae_box(df),                  "chart_01_mae_box.html")
    save(chart2_mfe_box(df),                  "chart_02_mfe_box.html")
    save(chart3_scatter_by_exit(scatter),      "chart_03_scatter_by_exit.html")
    save(chart4_scatter_by_outcome(scatter),   "chart_04_scatter_by_outcome.html")
    save(chart5_exit1_loss_mae_hist(df),       "chart_05_exit1_loss_mae.html")
    save(chart6_exit1_loss_mfe_hist(df),       "chart_06_exit1_loss_mfe.html")
    save(chart7_winner_mae_hist(df),           "chart_07_winner_mae.html")
    save(chart8_exit1_pnl_vs_mae(df),          "chart_08_exit1_pnl_mae.html")
    save(chart9_exit1_pnl_vs_mfe(df),          "chart_09_exit1_pnl_mfe.html")
    save(chart10_mae_heatmap(df),              "chart_10_mae_heatmap.html")
    save(chart11_mfe_heatmap(df),              "chart_11_mfe_heatmap.html")
    save(chart12_exit1_holdtime_vs_mae(df),    "chart_12_exit1_holdtime_mae.html")
    save(chart13_ofi_quartile_mae(df),         "chart_13_ofi_quartile_mae.html")
    chart14_percentile_tables(summary)

    print(f"\nDone. Charts in: {CHARTS_DIR}")


if __name__ == "__main__":
    main()
