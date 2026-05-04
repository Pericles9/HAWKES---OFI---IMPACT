"""
Phase G3 — Feature Correlation Analysis

Computes Pearson and Spearman correlations for all entry features
(existing + 5 new from G2) against pnl_pct, mfe_pct, mae_pct.
Generates 10 standalone Plotly HTML charts.

Usage:
    python calibration/phase_g3_correlations.py
"""
import json
import math
import pathlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parent.parent
G2_PARQUET = ROOT / "results" / "phase_g" / "features" / "phase_g_trades.parquet"
OUT_DIR = ROOT / "results" / "phase_g" / "correlations"
CHARTS_DIR = OUT_DIR / "charts"
CORR_PATH = OUT_DIR / "phase_g_correlations.json"

TEMPLATE = "plotly_white"
EXIT_COLORS = {
    "EXIT_1": "#e74c3c", "EXIT_2": "#2ecc71",
    "EXIT_3": "#3498db", "EXIT_4": "#9b59b6",
}
OUTCOME_COLORS = {"win": "#2ecc71", "loss": "#e74c3c"}

# New G2 features
NEW_FEATURES = ["E_margin", "burst_age_sec", "sell_ratio", "e_peak_ratio", "burst_count"]

# All features (existing + new)
EXISTING_FEATURES = [
    "e_at_entry", "e_dot_at_entry", "n_base_at_entry", "lambda_total_at_entry",
    "lambda_buy_at_entry", "lambda_sell_at_entry", "ofi_norm_at_entry",
    "quote_imbalance_at_entry", "microprice_dev_at_entry", "spread_bps_at_entry",
    "vol_accel_at_entry", "time_of_day_sec", "gap_pct",
]
ALL_FEATURES = EXISTING_FEATURES + NEW_FEATURES

TARGETS = ["pnl_pct", "mfe_pct", "mae_pct"]


def load_df() -> pd.DataFrame:
    df = pd.read_parquet(str(G2_PARQUET))
    # Validate new columns present
    missing = [c for c in NEW_FEATURES if c not in df.columns]
    if missing:
        raise RuntimeError(f"ESCALATE: Missing G2 feature columns: {missing}")

    # Rename E_at_entry / hold_time_sec if needed
    if "E_at_entry" in df.columns and "e_at_entry" not in df.columns:
        df = df.rename(columns={"E_at_entry": "e_at_entry"})
    if "hold_time_sec" in df.columns and "hold_sec" not in df.columns:
        df = df.rename(columns={"hold_time_sec": "hold_sec"})

    df["outcome"] = np.where(df["pnl_pct"] > 0, "win", "loss")
    return df


def _corr_block(sub: pd.DataFrame, features: list[str]) -> dict:
    pearson = {}
    spearman = {}
    for feat in features:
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


def compute_correlations(df: pd.DataFrame) -> dict:
    result = {
        "all_trades": _corr_block(df, ALL_FEATURES),
        "by_exit_type": {},
    }
    for et in ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]:
        sub = df[df.exit_type == et]
        result["by_exit_type"][et] = _corr_block(sub, ALL_FEATURES)

    # Extra: E_margin and burst_age vs hold_sec
    hold_corrs = {}
    for feat in ["E_margin", "burst_age_sec"]:
        if feat in df.columns and "hold_sec" in df.columns:
            valid = df[[feat, "hold_sec"]].dropna()
            if len(valid) >= 10:
                rho, p = stats.spearmanr(valid[feat], valid["hold_sec"])
                hold_corrs[feat] = {"rho": round(float(rho), 6), "p": float(p)}
    result["new_features_vs_hold_sec"] = hold_corrs

    return result


def save(fig: go.Figure, name: str) -> None:
    path = CHARTS_DIR / name
    fig.write_html(str(path), include_plotlyjs=True, full_html=True)
    print(f"  {path.name}  ({path.stat().st_size // 1024} KB)")


# ── Charts ─────────────────────────────────────────────────────────────────


def _corr_heatmap_new(corr_block: dict, method: str, subset: str) -> go.Figure:
    key_field = "r" if method == "pearson" else "rho"
    block = corr_block[method]
    features = [f for f in NEW_FEATURES if f"{f}__{TARGETS[0]}" in block]
    z, hover = [], []
    for feat in features:
        row_z, row_h = [], []
        for tgt in TARGETS:
            key = f"{feat}__{tgt}"
            val = block.get(key, {}).get(key_field)
            row_z.append(val if val is not None else 0.0)
            p_val = block.get(key, {}).get("p")
            row_h.append(
                f"{feat} vs {tgt}<br>{method}={val:.4f}<br>p={p_val:.2e}"
                if val is not None else f"{feat} vs {tgt}<br>n/a"
            )
        z.append(row_z)
        hover.append(row_h)

    fig = go.Figure(go.Heatmap(
        z=z, x=TARGETS, y=features,
        colorscale="RdBu", zmid=0,
        text=[[f"{v:.3f}" for v in row] for row in z],
        texttemplate="%{text}",
        hovertext=hover, hovertemplate="%{hovertext}<extra></extra>",
        zmin=-0.3, zmax=0.3,
    ))
    fig.update_layout(
        title=f"New Features Correlation ({method.title()}) — {subset}",
        template=TEMPLATE, height=400,
    )
    return fig


def chart_01_heatmap_all(corr: dict):
    fig = _corr_heatmap_new(corr["all_trades"], "spearman", "All Trades")
    save(fig, "01_correlation_heatmap_all.html")


def chart_02_heatmap_exit2(corr: dict):
    fig = _corr_heatmap_new(corr["by_exit_type"]["EXIT_2"], "spearman", "EXIT_2 Only")
    save(fig, "02_correlation_heatmap_exit2.html")


def _feature_dist_by_outcome(df: pd.DataFrame, feat: str, title: str) -> go.Figure:
    fig = go.Figure()
    for outcome, color in OUTCOME_COLORS.items():
        sub = df[df.outcome == outcome][feat].dropna()
        fig.add_trace(go.Violin(
            y=sub, name=outcome, box_visible=True, meanline_visible=True,
            marker_color=color, opacity=0.7,
        ))
    fig.update_layout(title=title, yaxis_title=feat, template=TEMPLATE,
                      violinmode="group")
    return fig


def chart_03_e_margin_by_outcome(df: pd.DataFrame):
    fig = _feature_dist_by_outcome(df, "E_margin", "E_margin by Outcome")
    save(fig, "03_e_margin_by_outcome.html")


def chart_04_burst_age_by_outcome(df: pd.DataFrame):
    fig = _feature_dist_by_outcome(df, "burst_age_sec", "burst_age_sec by Outcome")
    save(fig, "04_burst_age_by_outcome.html")


def chart_05_sell_ratio_by_outcome(df: pd.DataFrame):
    fig = _feature_dist_by_outcome(df, "sell_ratio", "sell_ratio by Outcome")
    save(fig, "05_sell_ratio_by_outcome.html")


def chart_06_e_peak_ratio_by_outcome(df: pd.DataFrame):
    fig = _feature_dist_by_outcome(df, "e_peak_ratio", "e_peak_ratio by Outcome")
    save(fig, "06_e_peak_ratio_by_outcome.html")


def chart_07_burst_count_by_outcome(df: pd.DataFrame):
    fig = _feature_dist_by_outcome(df, "burst_count", "burst_count by Outcome")
    save(fig, "07_burst_count_by_outcome.html")


def _scatter_exit2_vs_pnl(df: pd.DataFrame, feat: str, title: str) -> go.Figure:
    sub = df[df.exit_type == "EXIT_2"][[feat, "pnl_pct"]].dropna()
    fig = go.Figure(go.Scattergl(
        x=sub[feat], y=sub["pnl_pct"],
        mode="markers",
        marker=dict(
            size=4, opacity=0.5,
            color=sub["pnl_pct"],
            colorscale=[[0, "#e74c3c"], [0.5, "#aaaaaa"], [1.0, "#2ca02c"]],
            cmid=0, showscale=True,
            colorbar=dict(title="PnL %"),
        ),
        hovertemplate=f"{feat}=%{{x:.3f}}<br>PnL=%{{y:.2f}}%<extra></extra>",
    ))
    fig.update_layout(
        title=title, xaxis_title=feat, yaxis_title="PnL %",
        template=TEMPLATE,
    )
    return fig


def chart_08_e_margin_vs_pnl_exit2(df: pd.DataFrame):
    fig = _scatter_exit2_vs_pnl(df, "E_margin", "E_margin vs PnL % (EXIT_2 only)")
    save(fig, "08_e_margin_vs_pnl_exit2.html")


def chart_09_burst_age_vs_pnl_exit2(df: pd.DataFrame):
    fig = _scatter_exit2_vs_pnl(df, "burst_age_sec", "burst_age_sec vs PnL % (EXIT_2 only)")
    save(fig, "09_burst_age_vs_pnl_exit2.html")


def _compute_s_score(row) -> float:
    """Entry quality score S from Phase G4 spec."""
    E_at_entry = row.get("e_at_entry", row.get("E_at_entry", None))
    lambda_sell = row.get("lambda_sell_at_entry", 0.0)
    lambda_total = row.get("lambda_total_at_entry", 0.0)
    burst_age = row.get("burst_age_sec", 0.0)

    if E_at_entry is None or math.isnan(float(E_at_entry)):
        return float("nan")

    # S_e
    E_margin = (float(E_at_entry) - 1.2) / max(float(E_at_entry), 1e-10)
    s_e = max(0.25, min(1.0, E_margin / 0.50))

    # S_s
    if float(lambda_total) <= 0:
        s_s = 1.0
    else:
        sell_ratio = float(lambda_sell) / float(lambda_total)
        s_s = 0.75 if sell_ratio > 0.45 else 1.0

    # S_a
    age = float(burst_age) if burst_age is not None and not math.isnan(float(burst_age)) else 0.0
    if age > 30:
        s_a = 0.50
    elif age > 15:
        s_a = 0.75
    else:
        s_a = 1.0

    return max(0.25, s_e * s_s * s_a)


def chart_10_s_score_vs_pnl(df: pd.DataFrame):
    e_col = "e_at_entry" if "e_at_entry" in df.columns else "E_at_entry"
    df = df.copy()
    df["S_score"] = df.apply(_compute_s_score, axis=1)

    valid = df[["S_score", "pnl_pct"]].dropna()

    fig = go.Figure(go.Scattergl(
        x=valid["S_score"], y=valid["pnl_pct"],
        mode="markers",
        marker=dict(
            size=3, opacity=0.4,
            color=valid["pnl_pct"],
            colorscale=[[0, "#e74c3c"], [0.5, "#aaaaaa"], [1.0, "#2ca02c"]],
            cmid=0, showscale=True,
            colorbar=dict(title="PnL %"),
        ),
        hovertemplate="S=%{x:.3f}<br>PnL=%{y:.2f}%<extra></extra>",
    ))
    fig.update_layout(
        title="S Score (entry quality) vs PnL % — All Trades",
        xaxis_title="S (position sizing score)",
        yaxis_title="PnL %",
        template=TEMPLATE,
    )
    save(fig, "10_s_score_vs_pnl.html")

    # Compute and print S score Spearman correlation
    rho, p = stats.spearmanr(valid["S_score"], valid["pnl_pct"])
    print(f"  S_score vs pnl_pct: Spearman rho={rho:.4f}, p={p:.2e}")
    if abs(rho) > 0.5:
        print(f"  ESCALATE: S_score |rho|={abs(rho):.4f} > 0.5 — unusually strong signal, review before proceeding")


def main():
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading phase_g_trades.parquet...")
    df = load_df()
    print(f"  {len(df):,} trades")

    # Escalation: check new columns
    missing = [c for c in NEW_FEATURES if c not in df.columns]
    if missing:
        raise RuntimeError(f"ESCALATE: Missing columns: {missing}")

    print("\nComputing correlations...")
    corr = compute_correlations(df)
    with open(CORR_PATH, "w") as f:
        json.dump(corr, f, indent=2)
    print(f"  Saved: {CORR_PATH}")

    print("\nGenerating charts...")
    chart_01_heatmap_all(corr)
    chart_02_heatmap_exit2(corr)
    chart_03_e_margin_by_outcome(df)
    chart_04_burst_age_by_outcome(df)
    chart_05_sell_ratio_by_outcome(df)
    chart_06_e_peak_ratio_by_outcome(df)
    chart_07_burst_count_by_outcome(df)
    chart_08_e_margin_vs_pnl_exit2(df)
    chart_09_burst_age_vs_pnl_exit2(df)
    chart_10_s_score_vs_pnl(df)

    print(f"\nDone. 10 charts in {CHARTS_DIR}")


if __name__ == "__main__":
    main()
