"""
Phase F v2 — Trade Feature Correlation & Excursion Analysis

Step 3: Correlation analysis
Step 4: Generate all 50 charts

Usage:
    python calibration/phase_f_v2_analysis.py
    python calibration/phase_f_v2_analysis.py --results-dir results/phase_f_v2_1
"""

import argparse
import json
import math
import pathlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

# ── paths (defaults, overridable via --results-dir) ──────────────────────────
ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results" / "phase_f_v2"
TRADES_PATH = RESULTS_DIR / "backtest_val_trades.json"
CHARTS_DIR = RESULTS_DIR / "charts"
CORR_PATH = RESULTS_DIR / "phase_f_v2_correlations.json"

# ── colors (consistent throughout) ───────────────────────────────────────────
EXIT_COLORS = {
    "EXIT_1": "#e74c3c",
    "EXIT_2": "#2ecc71",
    "EXIT_3": "#3498db",
    "EXIT_4": "#9b59b6",
}
OUTCOME_COLORS = {"win": "#2ecc71", "loss": "#e74c3c"}
PLOTLY_TEMPLATE = "plotly_white"

FEATURES = [
    "e_at_entry", "e_dot_at_entry", "n_base_at_entry", "lambda_total_at_entry",
    "lambda_buy_at_entry", "lambda_sell_at_entry", "ofi_norm_at_entry",
    "quote_imbalance_at_entry", "microprice_dev_at_entry", "spread_bps_at_entry",
    "vol_accel_at_entry", "time_of_day_sec", "gap_pct",
]

TARGETS = ["pnl_pct", "mfe_pct", "mae_pct"]

# Column name mapping for the trade JSON → analysis dataframe
FIELD_RENAMES = {"E_at_entry": "e_at_entry", "hold_time_sec": "hold_sec"}


def load_trades() -> pd.DataFrame:
    """Load trades JSON, filter to actual trades, build DataFrame."""
    with open(TRADES_PATH) as f:
        raw = json.load(f)
    trades = [r for r in raw if r.get("status") == "trade"]
    df = pd.DataFrame(trades)

    # Rename fields
    df = df.rename(columns=FIELD_RENAMES)

    # Derive outcome
    df["outcome"] = np.where(df["pnl_pct"] > 0, "win", "loss")

    # Derive hold_sec if not present
    if "hold_sec" not in df.columns and "hold_time_sec" in df.columns:
        df["hold_sec"] = df["hold_time_sec"]
    elif "hold_sec" not in df.columns:
        df["hold_sec"] = df["exit_t_sec"] - df["entry_t_sec"]

    return df


def save(fig: go.Figure, name: str) -> None:
    path = CHARTS_DIR / name
    fig.write_html(str(path), include_plotlyjs=True, full_html=True)
    print(f"  {path.name}  ({path.stat().st_size // 1024} KB)")


# ══════════════════════════════════════════════════════════════════════
#  Step 3 — Correlation Analysis
# ══════════════════════════════════════════════════════════════════════

def compute_correlations(df: pd.DataFrame) -> dict:
    """Compute Pearson and Spearman for all (feature, target) pairs."""

    def _corr_block(sub: pd.DataFrame) -> dict:
        pearson = {}
        spearman = {}
        for feat in FEATURES:
            if feat not in sub.columns:
                continue
            for tgt in TARGETS:
                key = f"{feat}__{tgt}"
                valid = sub[[feat, tgt]].dropna()
                if len(valid) < 10 or valid[feat].std() == 0 or valid[tgt].std() == 0:
                    pearson[key] = {"r": None, "p": None}
                    spearman[key] = {"rho": None, "p": None}
                    continue
                r, p = stats.pearsonr(valid[feat], valid[tgt])
                pearson[key] = {"r": round(float(r), 6), "p": float(p)}
                rho, p2 = stats.spearmanr(valid[feat], valid[tgt])
                spearman[key] = {"rho": round(float(rho), 6), "p": float(p2)}
        return {"pearson": pearson, "spearman": spearman}

    result = {"all_trades": _corr_block(df), "by_exit_type": {}}
    for et in ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]:
        sub = df[df.exit_type == et]
        result["by_exit_type"][et] = _corr_block(sub)

    return result


# ══════════════════════════════════════════════════════════════════════
#  Step 4 — Charts
# ══════════════════════════════════════════════════════════════════════

# ── Section 1: Correlation Heatmaps ──────────────────────────────────

def _corr_heatmap(corr_block: dict, method: str, title: str) -> go.Figure:
    """Build a heatmap from a pearson or spearman correlation block."""
    key_field = "r" if method == "pearson" else "rho"
    block = corr_block[method]

    features_present = [f for f in FEATURES if f"{f}__{TARGETS[0]}" in block]
    z = []
    hover = []
    for feat in features_present:
        row = []
        hrow = []
        for tgt in TARGETS:
            key = f"{feat}__{tgt}"
            entry = block.get(key, {})
            val = entry.get(key_field, None)
            p = entry.get("p", None)
            row.append(val if val is not None else 0)
            hrow.append(f"p={p:.2e}" if p is not None else "n/a")
        z.append(row)
        hover.append(hrow)

    # Data-driven color range
    flat = [v for row in z for v in row if v is not None and v != 0]
    vmax = max(abs(v) for v in flat) if flat else 0.3
    vmax = max(vmax, 0.05)  # floor to avoid degenerate scale

    fig = go.Figure(data=go.Heatmap(
        z=z, x=TARGETS, y=features_present,
        colorscale="RdBu_r", zmid=0, zmin=-vmax, zmax=vmax,
        text=[[f"{v:.4f}" for v in row] for row in z],
        texttemplate="%{text}",
        customdata=hover,
        hovertemplate="Feature: %{y}<br>Target: %{x}<br>Corr: %{z:.4f}<br>%{customdata}<extra></extra>",
    ))
    fig.update_layout(title=title, template=PLOTLY_TEMPLATE, height=500, width=700)
    return fig


def chart01_pearson_all(corr: dict) -> go.Figure:
    return _corr_heatmap(corr["all_trades"], "pearson",
                         "Pearson Correlation — All Trades — Features vs pnl_pct / mfe_pct / mae_pct")


def chart02_spearman_all(corr: dict) -> go.Figure:
    return _corr_heatmap(corr["all_trades"], "spearman",
                         "Spearman Correlation — All Trades")


def _corr_heatmap_by_exit(corr: dict, method: str, title: str) -> go.Figure:
    key_field = "r" if method == "pearson" else "rho"
    exits = ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]
    fig = make_subplots(rows=2, cols=2, subplot_titles=exits,
                        horizontal_spacing=0.15, vertical_spacing=0.15)

    # Find global min/max for consistent colorscale
    all_vals = []
    for et in exits:
        block = corr["by_exit_type"][et][method]
        for feat in FEATURES:
            for tgt in TARGETS:
                key = f"{feat}__{tgt}"
                v = block.get(key, {}).get(key_field, None)
                if v is not None:
                    all_vals.append(v)
    vmax = max(abs(v) for v in all_vals) if all_vals else 0.3
    vmax = max(vmax, 0.1)

    features_present = [f for f in FEATURES
                        if f"{f}__{TARGETS[0]}" in corr["by_exit_type"]["EXIT_1"][method]]

    for idx, et in enumerate(exits):
        row, col = divmod(idx, 2)
        block = corr["by_exit_type"][et][method]
        z = []
        for feat in features_present:
            r = []
            for tgt in TARGETS:
                key = f"{feat}__{tgt}"
                v = block.get(key, {}).get(key_field, 0)
                r.append(v if v is not None else 0)
            z.append(r)

        fig.add_trace(go.Heatmap(
            z=z, x=TARGETS, y=features_present,
            colorscale="RdBu_r", zmid=0, zmin=-vmax, zmax=vmax,
            text=[[f"{v:.3f}" for v in r] for r in z],
            texttemplate="%{text}",
            showscale=(idx == 0),
        ), row=row + 1, col=col + 1)

    fig.update_layout(title=title, template=PLOTLY_TEMPLATE, height=900, width=900)
    return fig


def chart03_pearson_by_exit(corr: dict) -> go.Figure:
    return _corr_heatmap_by_exit(corr, "pearson", "Pearson Correlation by Exit Type")


def chart04_spearman_by_exit(corr: dict) -> go.Figure:
    return _corr_heatmap_by_exit(corr, "spearman", "Spearman Correlation by Exit Type")


# ── Section 2: Feature Distributions by Outcome (Charts 05–17) ──────

def _clip_range(series: pd.Series, lo_pct: float = 1, hi_pct: float = 99):
    """Return (lo, hi) clip bounds from percentiles of non-NaN data."""
    clean = series.dropna()
    if len(clean) == 0:
        return None, None
    return float(np.percentile(clean, lo_pct)), float(np.percentile(clean, hi_pct))


def _feature_dist_by_outcome(df: pd.DataFrame, feat: str) -> go.Figure:
    lo, hi = _clip_range(df[feat])
    fig = go.Figure()
    for outcome in ["win", "loss"]:
        vals = df.loc[df.outcome == outcome, feat].dropna()
        if len(vals) == 0:
            continue
        if lo is not None:
            vals = vals.clip(lo, hi)
        fig.add_trace(go.Histogram(
            x=vals, histnorm="probability density", opacity=0.6, nbinsx=50,
            marker_color=OUTCOME_COLORS[outcome], name=outcome.capitalize(),
        ))
    fig.update_layout(
        title=f"{feat} — Distribution: Win vs Loss",
        xaxis_title=feat, yaxis_title="Density",
        barmode="overlay", template=PLOTLY_TEMPLATE, height=400,
    )
    if lo is not None:
        fig.update_xaxes(range=[lo, hi])
    return fig


# ── Section 3: Feature Distributions by Exit Type (Charts 18–30) ────

def _feature_dist_by_exit(df: pd.DataFrame, feat: str) -> go.Figure:
    lo, hi = _clip_range(df[feat])
    fig = go.Figure()
    for et in ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]:
        vals = df.loc[df.exit_type == et, feat].dropna()
        if len(vals) == 0:
            continue
        if lo is not None:
            vals = vals.clip(lo, hi)
        fig.add_trace(go.Histogram(
            x=vals, histnorm="probability density", opacity=0.5, nbinsx=50,
            marker_color=EXIT_COLORS[et], name=et,
        ))
    fig.update_layout(
        title=f"{feat} — Distribution by Exit Type",
        xaxis_title=feat, yaxis_title="Density",
        barmode="overlay", template=PLOTLY_TEMPLATE, height=400,
    )
    if lo is not None:
        fig.update_xaxes(range=[lo, hi])
    return fig


# ── Section 4: MFE/MAE Distributions ────────────────────────────────

def chart31_mae_box_exit(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for et in ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]:
        sub = df[df.exit_type == et]
        fig.add_trace(go.Box(y=sub.mae_pct, name=et,
                             marker_color=EXIT_COLORS[et], boxpoints=False))
    fig.update_layout(title="MAE Distribution by Exit Type",
                      yaxis_title="MAE (%)", template=PLOTLY_TEMPLATE, height=500)
    return fig


def chart32_mfe_box_exit(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for et in ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]:
        sub = df[df.exit_type == et]
        fig.add_trace(go.Box(y=sub.mfe_pct, name=et,
                             marker_color=EXIT_COLORS[et], boxpoints=False))
    fig.update_layout(title="MFE Distribution by Exit Type",
                      yaxis_title="MFE (%)", template=PLOTLY_TEMPLATE, height=500)
    return fig


def chart33_mae_box_outcome(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for oc in ["win", "loss"]:
        sub = df[df.outcome == oc]
        fig.add_trace(go.Box(y=sub.mae_pct, name=oc.capitalize(),
                             marker_color=OUTCOME_COLORS[oc], boxpoints=False))
    fig.update_layout(title="MAE Distribution by Outcome",
                      yaxis_title="MAE (%)", template=PLOTLY_TEMPLATE, height=500)
    return fig


def chart34_mfe_box_outcome(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for oc in ["win", "loss"]:
        sub = df[df.outcome == oc]
        fig.add_trace(go.Box(y=sub.mfe_pct, name=oc.capitalize(),
                             marker_color=OUTCOME_COLORS[oc], boxpoints=False))
    fig.update_layout(title="MFE Distribution by Outcome",
                      yaxis_title="MFE (%)", template=PLOTLY_TEMPLATE, height=500)
    return fig


def _stratified_sample(df: pd.DataFrame, n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Stratified subsample proportional to exit type counts."""
    rng = np.random.default_rng(seed)
    samples = []
    for et in df.exit_type.unique():
        sub = df[df.exit_type == et]
        frac = len(sub) / len(df)
        k = max(1, int(round(n * frac)))
        k = min(k, len(sub))
        samples.append(sub.sample(n=k, random_state=rng.integers(1e9)))
    return pd.concat(samples, ignore_index=True)


def chart35_scatter_exit(df: pd.DataFrame) -> go.Figure:
    sample = _stratified_sample(df)
    fig = go.Figure()
    for et in ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]:
        sub = sample[sample.exit_type == et]
        fig.add_trace(go.Scattergl(x=sub.mae_pct, y=sub.mfe_pct, mode="markers",
                                   marker=dict(size=3, color=EXIT_COLORS[et], opacity=0.4),
                                   name=et))
    extent = max(abs(sample.mae_pct.min()), abs(sample.mfe_pct.max()), 3)
    fig.add_trace(go.Scatter(x=[-extent, 0], y=[extent, 0], mode="lines",
                             line=dict(color="gray", dash="dash", width=1), name="y = -x"))
    fig.update_layout(title="MFE vs MAE — By Exit Type",
                      xaxis_title="MAE (%)", yaxis_title="MFE (%)",
                      template=PLOTLY_TEMPLATE, height=600)
    return fig


def chart36_scatter_outcome(df: pd.DataFrame) -> go.Figure:
    sample = _stratified_sample(df)
    fig = go.Figure()
    for oc in ["loss", "win"]:
        sub = sample[sample.outcome == oc]
        fig.add_trace(go.Scattergl(x=sub.mae_pct, y=sub.mfe_pct, mode="markers",
                                   marker=dict(size=3, color=OUTCOME_COLORS[oc], opacity=0.4),
                                   name=oc.capitalize()))
    extent = max(abs(sample.mae_pct.min()), abs(sample.mfe_pct.max()), 3)
    fig.add_trace(go.Scatter(x=[-extent, 0], y=[extent, 0], mode="lines",
                             line=dict(color="gray", dash="dash", width=1), name="y = -x"))
    fig.update_layout(title="MFE vs MAE — By Outcome",
                      xaxis_title="MAE (%)", yaxis_title="MFE (%)",
                      template=PLOTLY_TEMPLATE, height=600)
    return fig


def chart37_mae_heatmap(df: pd.DataFrame) -> go.Figure:
    lo = float(np.percentile(df.mae_pct, 1))
    hi = float(np.percentile(df.mae_pct, 99))
    step = max(round((hi - lo) / 15, 2), 0.05)
    bins = np.arange(lo, hi + step, step)
    bin_labels = [f"{b:.2f}" for b in bins[:-1]]
    rows, row_labels = [], []
    for et in ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]:
        for oc in ["win", "loss"]:
            sub = df[(df.exit_type == et) & (df.outcome == oc)]
            counts, _ = np.histogram(sub.mae_pct.clip(lo, hi), bins=bins)
            rows.append(counts)
            row_labels.append(f"{et} {oc}")
    z = np.array(rows)
    fig = go.Figure(data=go.Heatmap(
        z=z, x=bin_labels, y=row_labels, colorscale="Greys",
        text=z, texttemplate="%{text}",
    ))
    fig.update_layout(title="Trade Count Heatmap — Exit Type × Outcome × MAE",
                      xaxis_title="MAE bin (%)", template=PLOTLY_TEMPLATE, height=450)
    return fig


def chart38_mfe_heatmap(df: pd.DataFrame) -> go.Figure:
    lo = float(np.percentile(df.mfe_pct, 1))
    hi = float(np.percentile(df.mfe_pct, 99))
    step = max(round((hi - lo) / 15, 2), 0.05)
    bins = np.arange(lo, hi + step, step)
    bin_labels = [f"{b:.2f}" for b in bins[:-1]]
    rows, row_labels = [], []
    for et in ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]:
        for oc in ["win", "loss"]:
            sub = df[(df.exit_type == et) & (df.outcome == oc)]
            counts, _ = np.histogram(sub.mfe_pct.clip(lo, hi), bins=bins)
            rows.append(counts)
            row_labels.append(f"{et} {oc}")
    z = np.array(rows)
    fig = go.Figure(data=go.Heatmap(
        z=z, x=bin_labels, y=row_labels, colorscale="Greys",
        text=z, texttemplate="%{text}",
    ))
    fig.update_layout(title="Trade Count Heatmap — Exit Type × Outcome × MFE",
                      xaxis_title="MFE bin (%)", template=PLOTLY_TEMPLATE, height=450)
    return fig


# ── Section 5: PnL Distributions ────────────────────────────────────

def chart39_pnl_by_exit(df: pd.DataFrame) -> go.Figure:
    lo, hi = _clip_range(df.pnl_pct)
    fig = go.Figure()
    for et in ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]:
        sub = df[df.exit_type == et]
        fig.add_trace(go.Histogram(
            x=sub.pnl_pct.clip(lo, hi), histnorm="probability density", opacity=0.5, nbinsx=80,
            marker_color=EXIT_COLORS[et], name=et,
        ))
    fig.update_layout(title="PnL Distribution by Exit Type",
                      xaxis_title="PnL (%)", yaxis_title="Density",
                      barmode="overlay", template=PLOTLY_TEMPLATE, height=450)
    fig.update_xaxes(range=[lo, hi])
    return fig


def chart40_pnl_by_outcome(df: pd.DataFrame) -> go.Figure:
    lo, hi = _clip_range(df.pnl_pct)
    fig = go.Figure()
    for oc in ["win", "loss"]:
        sub = df[df.outcome == oc]
        fig.add_trace(go.Histogram(
            x=sub.pnl_pct.clip(lo, hi), histnorm="probability density", opacity=0.6, nbinsx=80,
            marker_color=OUTCOME_COLORS[oc], name=oc.capitalize(),
        ))
    fig.update_layout(title="PnL Distribution by Outcome",
                      xaxis_title="PnL (%)", yaxis_title="Density",
                      barmode="overlay", template=PLOTLY_TEMPLATE, height=450)
    fig.update_xaxes(range=[lo, hi])
    return fig


def chart41_hold_by_exit(df: pd.DataFrame) -> go.Figure:
    lo, hi = _clip_range(df.hold_sec)
    fig = go.Figure()
    for et in ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]:
        sub = df[df.exit_type == et]
        fig.add_trace(go.Histogram(
            x=sub.hold_sec.clip(lo, hi), histnorm="probability density", opacity=0.5, nbinsx=50,
            marker_color=EXIT_COLORS[et], name=et,
        ))
    fig.update_layout(title="Hold Time Distribution by Exit Type",
                      xaxis_title="Hold Time (sec)", yaxis_title="Density",
                      barmode="overlay", template=PLOTLY_TEMPLATE, height=450)
    fig.update_xaxes(range=[lo, hi])
    return fig


# ── Section 6: Gap % Analysis ───────────────────────────────────────

def chart42_gap_by_outcome(df: pd.DataFrame) -> go.Figure:
    valid = df.dropna(subset=["gap_pct"])
    n_missing = len(df) - len(valid)
    pct_missing = n_missing / len(df) * 100
    title = "Gap % from Prior Close — Win vs Loss"
    if pct_missing > 20:
        title += f" (NaN excluded — {n_missing} trades missing prev_close)"
    fig = go.Figure()
    for oc in ["win", "loss"]:
        sub = valid[valid.outcome == oc]
        fig.add_trace(go.Histogram(
            x=sub.gap_pct, histnorm="probability density", opacity=0.6, nbinsx=50,
            marker_color=OUTCOME_COLORS[oc], name=oc.capitalize(),
        ))
    fig.update_layout(title=title, xaxis_title="Gap %", yaxis_title="Density",
                      barmode="overlay", template=PLOTLY_TEMPLATE, height=450)
    return fig


def chart43_gap_by_exit(df: pd.DataFrame) -> go.Figure:
    valid = df.dropna(subset=["gap_pct"])
    n_missing = len(df) - len(valid)
    pct_missing = n_missing / len(df) * 100
    title = "Gap % from Prior Close — By Exit Type"
    if pct_missing > 20:
        title += f" (NaN excluded — {n_missing} trades missing prev_close)"
    fig = go.Figure()
    for et in ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]:
        sub = valid[valid.exit_type == et]
        fig.add_trace(go.Histogram(
            x=sub.gap_pct, histnorm="probability density", opacity=0.5, nbinsx=50,
            marker_color=EXIT_COLORS[et], name=et,
        ))
    fig.update_layout(title=title, xaxis_title="Gap %", yaxis_title="Density",
                      barmode="overlay", template=PLOTLY_TEMPLATE, height=450)
    return fig


def chart44_gap_vs_pnl(df: pd.DataFrame) -> go.Figure:
    valid = df.dropna(subset=["gap_pct"])
    n_total = len(df)
    n_valid = len(valid)
    title = "Gap % vs PnL — By Exit Type"
    if n_valid == 0:
        title += f" (no gap data — {n_total} trades missing prev_close)"
    fig = go.Figure()
    for et in ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]:
        sub = valid[valid.exit_type == et]
        fig.add_trace(go.Scattergl(x=sub.gap_pct, y=sub.pnl_pct, mode="markers",
                                   marker=dict(size=3, color=EXIT_COLORS[et], opacity=0.4),
                                   name=et))
    fig.update_layout(title=title, xaxis_title="Gap %", yaxis_title="PnL (%)",
                      template=PLOTLY_TEMPLATE, height=500)
    return fig


def chart45_gap_vs_mae(df: pd.DataFrame) -> go.Figure:
    valid = df.dropna(subset=["gap_pct"])
    n_total = len(df)
    n_valid = len(valid)
    title = "Gap % vs MAE — By Outcome"
    if n_valid == 0:
        title += f" (no gap data — {n_total} trades missing prev_close)"
    fig = go.Figure()
    for oc in ["loss", "win"]:
        sub = valid[valid.outcome == oc]
        fig.add_trace(go.Scattergl(x=sub.gap_pct, y=sub.mae_pct, mode="markers",
                                   marker=dict(size=3, color=OUTCOME_COLORS[oc], opacity=0.4),
                                   name=oc.capitalize()))
    fig.update_layout(title=title, xaxis_title="Gap %", yaxis_title="MAE (%)",
                      template=PLOTLY_TEMPLATE, height=500)
    return fig


# ── Section 7: Joint Feature Heatmaps ───────────────────────────────

def _top_correlators(corr: dict, target: str, method: str, n: int = 2) -> list[str]:
    """Find features with highest |correlation| against a target."""
    key_field = "rho" if method == "spearman" else "r"
    block = corr["all_trades"][method]
    ranked = []
    for feat in FEATURES:
        key = f"{feat}__{target}"
        v = block.get(key, {}).get(key_field, None)
        if v is not None:
            ranked.append((abs(v), feat))
    ranked.sort(reverse=True)
    return [feat for _, feat in ranked[:n]]


def chart46_feat_a_vs_pnl(df: pd.DataFrame, feat_a: str) -> go.Figure:
    valid = df[[feat_a, "pnl_pct"]].dropna()
    x_lo, x_hi = _clip_range(valid[feat_a])
    y_lo, y_hi = _clip_range(valid.pnl_pct)
    fig = go.Figure(data=go.Histogram2d(
        x=valid[feat_a].clip(x_lo, x_hi), y=valid.pnl_pct.clip(y_lo, y_hi),
        nbinsx=20, nbinsy=20, colorscale="Greys",
    ))
    fig.update_layout(title=f"{feat_a} vs pnl_pct — 2D Density",
                      xaxis_title=feat_a, yaxis_title="pnl_pct (%)",
                      template=PLOTLY_TEMPLATE, height=500)
    fig.update_xaxes(range=[x_lo, x_hi])
    fig.update_yaxes(range=[y_lo, y_hi])
    return fig


def chart47_feat_b_vs_pnl(df: pd.DataFrame, feat_b: str) -> go.Figure:
    valid = df[[feat_b, "pnl_pct"]].dropna()
    x_lo, x_hi = _clip_range(valid[feat_b])
    y_lo, y_hi = _clip_range(valid.pnl_pct)
    fig = go.Figure(data=go.Histogram2d(
        x=valid[feat_b].clip(x_lo, x_hi), y=valid.pnl_pct.clip(y_lo, y_hi),
        nbinsx=20, nbinsy=20, colorscale="Greys",
    ))
    fig.update_layout(title=f"{feat_b} vs pnl_pct — 2D Density",
                      xaxis_title=feat_b, yaxis_title="pnl_pct (%)",
                      template=PLOTLY_TEMPLATE, height=500)
    fig.update_xaxes(range=[x_lo, x_hi])
    fig.update_yaxes(range=[y_lo, y_hi])
    return fig


def chart48_feat_a_vs_b(df: pd.DataFrame, feat_a: str, feat_b: str) -> go.Figure:
    sample = _stratified_sample(df)
    fig = go.Figure()
    for oc in ["loss", "win"]:
        sub = sample[sample.outcome == oc].dropna(subset=[feat_a, feat_b])
        fig.add_trace(go.Scattergl(x=sub[feat_a], y=sub[feat_b], mode="markers",
                                   marker=dict(size=3, color=OUTCOME_COLORS[oc], opacity=0.4),
                                   name=oc.capitalize()))
    fig.update_layout(title=f"{feat_a} vs {feat_b} — By Outcome",
                      xaxis_title=feat_a, yaxis_title=feat_b,
                      template=PLOTLY_TEMPLATE, height=500)
    return fig


# ── Section 8: Time of Day ──────────────────────────────────────────

def chart49_pnl_by_tod(df: pd.DataFrame) -> go.Figure:
    pnl_lo, pnl_hi = _clip_range(df.pnl_pct)
    tod_lo, tod_hi = _clip_range(df.time_of_day_sec, 0, 100)
    fig = go.Figure(data=go.Histogram2d(
        x=df.time_of_day_sec, y=df.pnl_pct.clip(pnl_lo, pnl_hi),
        nbinsx=32, nbinsy=20, colorscale="YlOrRd",
    ))
    fig.update_layout(title="PnL by Time of Day",
                      xaxis_title="Time of Day (sec since 04:00 ET)",
                      yaxis_title="PnL (%)",
                      template=PLOTLY_TEMPLATE, height=500)
    fig.update_xaxes(range=[tod_lo, tod_hi])
    fig.update_yaxes(range=[pnl_lo, pnl_hi])
    return fig


def chart50_winrate_by_tod(df: pd.DataFrame) -> go.Figure:
    # Data-driven 30-min bins covering actual data range
    tod_min = float(df.time_of_day_sec.min())
    tod_max = float(df.time_of_day_sec.max())
    bin_start = int(tod_min // 1800) * 1800
    bin_end = (int(tod_max // 1800) + 2) * 1800
    bins = np.arange(bin_start, bin_end, 1800)

    bin_labels = []
    for b in bins[:-1]:
        h = int(b // 3600) + 4
        m = int((b % 3600) // 60)
        bin_labels.append(f"{h:02d}:{m:02d}")

    df_binned = df.copy()
    df_binned["tod_bin"] = pd.cut(df_binned.time_of_day_sec, bins=bins, labels=bin_labels, right=False)
    grouped = df_binned.groupby("tod_bin", observed=True)
    wr = grouped.apply(lambda g: (g.pnl_pct > 0).mean() * 100)
    counts = grouped.size()

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=wr.index.astype(str), y=wr.values,
        marker_color="#3498db",
        customdata=counts.values,
        hovertemplate="Time: %{x}<br>Win Rate: %{y:.1f}%<br>Trades: %{customdata}<extra></extra>",
    ))
    fig.add_hline(y=50, line_dash="dash", line_color="gray")
    fig.update_layout(title="Win Rate by Time of Day (30-min bins)",
                      xaxis_title="Time (ET)", yaxis_title="Win Rate (%)",
                      template=PLOTLY_TEMPLATE, height=450)
    return fig


# ══════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════

def main():
    global RESULTS_DIR, TRADES_PATH, CHARTS_DIR, CORR_PATH
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default=None,
                        help="Override results directory (e.g. results/phase_f_v2_1)")
    args = parser.parse_args()
    if args.results_dir:
        RESULTS_DIR = ROOT / args.results_dir
        TRADES_PATH = RESULTS_DIR / "backtest_val_trades.json"
        CHARTS_DIR = RESULTS_DIR / "charts"
        CORR_PATH = RESULTS_DIR / "phase_f_v2_correlations.json"

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading trades...")
    df = load_trades()
    print(f"  {len(df):,} trades, {df.exit_type.value_counts().to_dict()}")

    # ── Reproducibility check ──
    n_trades = len(df)
    pf_wins = df.loc[df.pnl_pct > 0, "pnl_pct"].sum()
    pf_losses = abs(df.loc[df.pnl_pct < 0, "pnl_pct"].sum())
    pf = pf_wins / max(pf_losses, 1e-10)
    exit1_count = (df.exit_type == "EXIT_1").sum()
    print(f"  Repro check: n={n_trades}, PF={pf:.4f}, EXIT_1={exit1_count}")

    # v2.2 baseline: 14,898 trades, PF=1.5313, EXIT_1=5,338 (mu-fix EPG)
    if abs(n_trades - 14898) > 149:
        raise RuntimeError(f"REPRO FAIL: trade count {n_trades} vs 14,898 (>{149} diff)")
    if abs(pf - 1.5313) > 0.02:
        raise RuntimeError(f"REPRO FAIL: PF {pf:.4f} vs 1.5313 (>{0.02} diff)")
    if abs(exit1_count - 5338) > 53:
        raise RuntimeError(f"REPRO FAIL: EXIT_1 count {exit1_count} vs 5,338 (>{53} diff)")
    print("  PASS — reproducibility confirmed")

    # ── NaN checks ──
    non_optional = [f for f in FEATURES if f not in ("vol_accel_at_entry", "gap_pct")]
    for feat in non_optional:
        if feat not in df.columns:
            print(f"  WARNING: {feat} not in columns")
            continue
        nan_pct = df[feat].isna().mean() * 100
        if nan_pct > 0.5:
            raise RuntimeError(f"NaN FAIL: {feat} has {nan_pct:.2f}% NaN (>{0.5}%)")
    print("  PASS — NaN checks")

    # MFE >= MAE check
    if (df.mfe_pct < df.mae_pct).any():
        raise RuntimeError("SIGN ERROR: found trades with mfe_pct < mae_pct")
    print("  PASS — MFE >= MAE")

    # ── Gap coverage ──
    gap_valid = df.gap_pct.notna().sum()
    print(f"  Gap % coverage: {gap_valid}/{len(df)} ({gap_valid/len(df)*100:.1f}%)")

    # ── Step 3: Correlations ──
    print("\nComputing correlations...")
    # Add hold_sec to features for correlation
    features_for_corr = FEATURES + ["hold_sec"]
    corr = compute_correlations(df)
    with open(CORR_PATH, "w") as f:
        json.dump(corr, f, indent=2)
    print(f"  Saved: {CORR_PATH}")

    # ── Step 4: Charts ──
    print("\nGenerating charts...")

    # Section 1: Correlation heatmaps
    save(chart01_pearson_all(corr), "01_pearson_all.html")
    save(chart02_spearman_all(corr), "02_spearman_all.html")
    save(chart03_pearson_by_exit(corr), "03_pearson_by_exit.html")
    save(chart04_spearman_by_exit(corr), "04_spearman_by_exit.html")

    # Section 2: Feature distributions by outcome (charts 05-17)
    # hold_sec added as 14th feature = chart 18 slot... but spec says 13 charts (05-17)
    # The spec has 13 features in the list, so exactly charts 05-17
    for i, feat in enumerate(FEATURES):
        num = i + 5
        fig = _feature_dist_by_outcome(df, feat)
        save(fig, f"{num:02d}_feature_dist_{feat}.html")

    # Section 3: Feature distributions by exit type (charts 18-30)
    for i, feat in enumerate(FEATURES):
        num = i + 18
        fig = _feature_dist_by_exit(df, feat)
        save(fig, f"{num:02d}_feature_exit_{feat}.html")

    # Section 4: MFE/MAE distributions
    save(chart31_mae_box_exit(df), "31_mae_box_exit.html")
    save(chart32_mfe_box_exit(df), "32_mfe_box_exit.html")
    save(chart33_mae_box_outcome(df), "33_mae_box_outcome.html")
    save(chart34_mfe_box_outcome(df), "34_mfe_box_outcome.html")
    save(chart35_scatter_exit(df), "35_scatter_exit.html")
    save(chart36_scatter_outcome(df), "36_scatter_outcome.html")
    save(chart37_mae_heatmap(df), "37_mae_heatmap.html")
    save(chart38_mfe_heatmap(df), "38_mfe_heatmap.html")

    # Section 5: PnL distributions
    save(chart39_pnl_by_exit(df), "39_pnl_by_exit.html")
    save(chart40_pnl_by_outcome(df), "40_pnl_by_outcome.html")
    save(chart41_hold_by_exit(df), "41_hold_by_exit.html")

    # Section 6: Gap analysis
    save(chart42_gap_by_outcome(df), "42_gap_by_outcome.html")
    save(chart43_gap_by_exit(df), "43_gap_by_exit.html")
    save(chart44_gap_vs_pnl(df), "44_gap_vs_pnl.html")
    save(chart45_gap_vs_mae(df), "45_gap_vs_mae.html")

    # Section 7: Joint feature heatmaps
    top2 = _top_correlators(corr, "pnl_pct", "spearman", 2)
    feat_a, feat_b = top2[0], top2[1]
    print(f"  Top Spearman correlators vs pnl_pct: {feat_a}, {feat_b}")
    save(chart46_feat_a_vs_pnl(df, feat_a), f"46_2d_{feat_a}_pnl.html")
    save(chart47_feat_b_vs_pnl(df, feat_b), f"47_2d_{feat_b}_pnl.html")
    save(chart48_feat_a_vs_b(df, feat_a, feat_b), f"48_joint_{feat_a}_{feat_b}.html")

    # Section 8: Time of day
    save(chart49_pnl_by_tod(df), "49_pnl_by_tod.html")
    save(chart50_winrate_by_tod(df), "50_winrate_by_tod.html")

    # ── Save parquet for downstream use ──
    parquet_cols = (
        ["ticker", "date", "event_idx", "trade_seq", "exit_type", "pnl_pct",
         "hold_sec", "entry_mid", "exit_mid", "entry_spread", "exit_spread",
         "mfe_pct", "mae_pct", "outcome"] + FEATURES
    )
    existing_cols = [c for c in parquet_cols if c in df.columns]
    parquet_name = RESULTS_DIR.name + "_trades.parquet"
    df[existing_cols].to_parquet(RESULTS_DIR / parquet_name, index=False)
    print(f"\n  Saved: {parquet_name} ({len(df):,} trades)")

    print(f"\nDone. {len(list(CHARTS_DIR.glob('*.html')))} charts in {CHARTS_DIR}")


if __name__ == "__main__":
    main()
