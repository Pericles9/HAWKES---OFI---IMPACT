#!/usr/bin/env python3
"""
Phase L3 -- Entry Gate Stack Research: Model + Analysis
=========================================================
Loads results/phase_l3/opportunity_set.parquet and produces:
  - Entry-level and event-level Spearman correlations (Bonferroni-corrected)
  - GBT (GradientBoostingRegressor) with GroupKFold CV, groups=event_id
  - Feature importances (bar chart)
  - Partial dependence curves for all 16 features (individual HTML charts)
  - Hawkes LL window comparison (25/50/100/200)
  - Summary JSON

Usage:
    python -m calibration.phase_l3_model
    python -m calibration.phase_l3_model --input results/phase_l3/opportunity_set.parquet
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.schemas.mom_db import CONFIG_DIR


# ── Constants ────────────────────────────────────────────────────────────────

PHASE_NAME  = "phase_l3_model"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "phase_l3"
LOG_DIR     = Path(__file__).resolve().parent.parent / "logs"

TARGET_COL  = "mfe_30s"
GROUP_COL   = "event_id"

FEATURE_COLS = [
    # Hawkes state (E_val dropped — collinear with E_margin; gate3_continuous dropped — marginal)
    "n_base",
    "E_margin",
    "e_peak_ratio",
    "lambda_hat_accel",
    # Hawkes LL
    "hawkes_ll_25",
    "hawkes_ll_50",
    "hawkes_ll_100",
    "hawkes_ll_200",
    # OFI/flow (sell_ratio_30s dropped — screen fail)
    "ofi_norm_10s",
    "ofi_bin_consistency",
    "cvd_slope_since_T",
    # Market structure
    "spread_pct",
    "trade_arrival_rate_10s",
    "burst_age_sec",
]

HAWKES_LL_COLS = ["hawkes_ll_25", "hawkes_ll_50", "hawkes_ll_100", "hawkes_ll_200"]

# GBT config (full run)
GBT_PARAMS = {
    "n_estimators":    500,
    "max_depth":       5,
    "learning_rate":   0.05,
    "subsample":       0.8,
    "min_samples_leaf": 50,
    "random_state":    42,
}

# Gate candidates for partial dependence (full run only)
PD_GATE_CANDIDATES = ["hawkes_ll_50", "e_peak_ratio", "spread_pct"]
# Lightweight GBT for screen run
GBT_SCREEN_PARAMS = {
    "n_estimators":    50,
    "max_depth":       4,
    "learning_rate":   0.05,
    "subsample":       0.8,
    "min_samples_leaf": 20,
    "random_state":    42,
}
N_FOLDS = 5

# Screen thresholds
SCREEN_RHO_MIN     = 0.05   # |event_rho| must be >= this to pass screen
SCREEN_DROP_RANK   = 12     # GBT importance rank > this AND |rho| < SCREEN_RHO_MIN -> drop candidate

# Bonferroni threshold
N_FEATURES              = len(FEATURE_COLS)
BONFERRONI_ALPHA        = 0.05 / N_FEATURES
ENTRY_LEVEL_ALPHA       = 0.001   # conservative threshold for entry-level (inflated N)


# ── Logging ──────────────────────────────────────────────────────────────────

def setup_logging() -> logging.Logger:
    LOG_DIR.mkdir(exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"{PHASE_NAME}_{ts}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(),
        ],
    )
    logger = logging.getLogger(PHASE_NAME)
    logger.info(f"Logging to {log_path}")
    return logger


log = setup_logging()


# ── Atomic write helpers ──────────────────────────────────────────────────────

def _write_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, default=_json_default)
    os.replace(str(tmp), str(path))
    log.info(f"Written: {path}")


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    raise TypeError(f"Not serializable: {type(obj)}")


# ── Spearman helpers ──────────────────────────────────────────────────────────

def _spearman_with_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 1000, seed: int = 42
                      ) -> dict:
    """Spearman rho + p-value + bootstrap 95% CI."""
    from scipy import stats as sp_stats

    mask = np.isfinite(x) & np.isfinite(y)
    xm, ym = x[mask], y[mask]
    n = len(xm)
    if n < 10:
        return {"rho": float("nan"), "p": float("nan"), "ci_lo": float("nan"),
                "ci_hi": float("nan"), "n": n}

    rho, p = sp_stats.spearmanr(xm, ym)

    rng = np.random.RandomState(seed)
    boot_rhos = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        r, _ = sp_stats.spearmanr(xm[idx], ym[idx])
        if math.isfinite(r):
            boot_rhos.append(r)

    if len(boot_rhos) < 10:
        ci_lo = ci_hi = float("nan")
    else:
        ci_lo = float(np.percentile(boot_rhos, 2.5))
        ci_hi = float(np.percentile(boot_rhos, 97.5))

    return {"rho": float(rho), "p": float(p), "ci_lo": ci_lo, "ci_hi": ci_hi, "n": n}


def _star(p: float, alpha: float) -> str:
    if not math.isfinite(p):
        return "?"
    if p < alpha / 10:
        return "***"
    if p < alpha:
        return "**"
    if p < alpha * 5:
        return "*"
    return "-"


# ── Spearman analysis ─────────────────────────────────────────────────────────

def run_spearman_analysis(df, feature_cols: list[str] | None = None) -> dict:
    """Entry-level and event-level Spearman correlations."""
    import pandas as pd

    if feature_cols is None:
        feature_cols = FEATURE_COLS

    bonf_alpha = 0.05 / len(feature_cols)

    log.info(f"Running Spearman correlations ({len(feature_cols)} features)...")

    target = df[TARGET_COL].values.astype(np.float64)

    entry_level = {}
    for col in feature_cols:
        x = df[col].values.astype(np.float64)
        r = _spearman_with_ci(x, target, n_boot=500)
        r["significant"] = (math.isfinite(r["p"]) and r["p"] < bonf_alpha)
        r["sig_entry_level"] = (math.isfinite(r["p"]) and r["p"] < ENTRY_LEVEL_ALPHA)
        entry_level[col] = r
        sig_mark = _star(r["p"], bonf_alpha)
        log.info(
            f"  [entry] {col:30s} rho={r['rho']:+.4f}  p={r['p']:.3e}  {sig_mark}  "
            f"n={r['n']:,}"
        )

    # Event-level: aggregate samples to event means, then correlate
    event_df = df.groupby(GROUP_COL).agg(
        {col: "mean" for col in feature_cols + [TARGET_COL]}
    ).reset_index()
    event_target = event_df[TARGET_COL].values.astype(np.float64)

    event_level = {}
    for col in feature_cols:
        x = event_df[col].values.astype(np.float64)
        r = _spearman_with_ci(x, event_target, n_boot=1000)
        r["significant"] = (math.isfinite(r["p"]) and r["p"] < bonf_alpha)
        event_level[col] = r
        sig_mark = _star(r["p"], bonf_alpha)
        log.info(
            f"  [event] {col:30s} rho={r['rho']:+.4f}  p={r['p']:.3e}  {sig_mark}  "
            f"n={r['n']}"
        )

    return {"entry_level": entry_level, "event_level": event_level}


# ── GBT model ─────────────────────────────────────────────────────────────────

def run_gbt_analysis(df, feature_cols: list[str] | None = None,
                     gbt_params: dict | None = None,
                     log1p_target: bool = False) -> dict:
    """GroupKFold GBT, feature importances, CV scores.

    log1p_target: if True, trains on log1p(max(MFE_30s, 0)) to compress the
    heavy right tail of MFE_30s.  CV R2 and MAE are reported in log1p space.
    Spearman correlations are computed separately on the original scale.
    """
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import r2_score
    import pandas as pd

    if feature_cols is None:
        feature_cols = FEATURE_COLS
    if gbt_params is None:
        gbt_params = GBT_PARAMS

    target_label = "log1p(max(MFE_30s,0))" if log1p_target else "MFE_30s"
    log.info(f"Running GBT GroupKFold analysis ({len(feature_cols)} features, "
             f"n_estimators={gbt_params['n_estimators']}, target={target_label})...")

    # Drop rows with any null in features or target
    use_cols = feature_cols + [TARGET_COL, GROUP_COL]
    clean = df[use_cols].dropna()
    log.info(f"  Clean rows for GBT: {len(clean):,} / {len(df):,}")

    X = clean[feature_cols].values.astype(np.float64)
    y_raw = clean[TARGET_COL].values.astype(np.float64)
    y = np.log1p(np.maximum(y_raw, 0.0)) if log1p_target else y_raw
    groups = clean[GROUP_COL].values

    gkf = GroupKFold(n_splits=N_FOLDS)

    from scipy.stats import spearmanr as _spearmanr

    cv_r2   = []
    cv_mae  = []
    cv_rho  = []

    # Full-data model for feature importances + PD
    model_full = GradientBoostingRegressor(**gbt_params)

    fold_results = []
    for fold_idx, (tr_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
        X_tr, X_val = X[tr_idx], X[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]

        m = GradientBoostingRegressor(**gbt_params)
        m.fit(X_tr, y_tr)
        preds = m.predict(X_val)

        r2_val  = float(r2_score(y_val, preds))
        mae_val = float(np.mean(np.abs(preds - y_val)))
        # Spearman rho between predicted and actual (in log1p space if applicable)
        rho_val, _ = _spearmanr(preds, y_val)
        rho_val = float(rho_val)
        cv_r2.append(r2_val)
        cv_mae.append(mae_val)
        cv_rho.append(rho_val)
        log.info(f"  Fold {fold_idx+1}/{N_FOLDS}: Spearman_rho={rho_val:.4f}  R2={r2_val:.4f}  MAE={mae_val:.4f}")

        fold_results.append({
            "fold": fold_idx + 1,
            "n_train": len(tr_idx),
            "n_val": len(val_idx),
            "spearman_rho": rho_val,
            "r2": r2_val,
            "mae": mae_val,
        })

    log.info(f"  CV Spearman rho: mean={np.mean(cv_rho):.4f} std={np.std(cv_rho):.4f}")
    log.info(f"  CV R2: mean={np.mean(cv_r2):.4f} std={np.std(cv_r2):.4f}")
    log.info(f"  CV MAE: mean={np.mean(cv_mae):.4f} std={np.std(cv_mae):.4f}")

    # Full model
    log.info("Fitting full model on all data...")
    model_full.fit(X, y)
    importances = model_full.feature_importances_

    importance_ranked = sorted(
        zip(feature_cols, importances.tolist()),
        key=lambda x: x[1], reverse=True,
    )
    for fname, imp in importance_ranked:
        log.info(f"  {fname:30s}  importance={imp:.4f}")

    return {
        "cv_spearman_rho_mean": float(np.mean(cv_rho)),
        "cv_spearman_rho_std":  float(np.std(cv_rho)),
        "cv_r2_mean":   float(np.mean(cv_r2)),
        "cv_r2_std":    float(np.std(cv_r2)),
        "cv_mae_mean":  float(np.mean(cv_mae)),
        "cv_mae_std":   float(np.std(cv_mae)),
        "fold_results": fold_results,
        "feature_importances": {f: float(imp) for f, imp in zip(feature_cols, importances)},
        "importance_ranked": [(f, float(imp)) for f, imp in importance_ranked],
        "n_samples_clean": len(clean),
        "log1p_target": log1p_target,
        "target_label": target_label,
        "_model": model_full,   # not serialized to JSON
        "_X": X,
        "_feature_cols": feature_cols,
    }


# ── Partial dependence ────────────────────────────────────────────────────────

def compute_partial_dependence(
    model,
    X: np.ndarray,
    feature_idx: int,
    n_grid: int = 50,
    n_sample: int = 5000,
) -> tuple[np.ndarray, np.ndarray]:
    """Manual partial dependence: grid of feature values vs mean predicted target."""
    rng = np.random.RandomState(42)
    if len(X) > n_sample:
        idx = rng.choice(len(X), n_sample, replace=False)
        X_sub = X[idx].copy()
    else:
        X_sub = X.copy()

    x_vals = X_sub[:, feature_idx]
    finite = x_vals[np.isfinite(x_vals)]
    if len(finite) < 10:
        return np.array([]), np.array([])

    grid = np.percentile(finite, np.linspace(5, 95, n_grid))
    grid = np.unique(grid)

    pd_means = []
    for gv in grid:
        X_mod = X_sub.copy()
        X_mod[:, feature_idx] = gv
        preds = model.predict(X_mod)
        pd_means.append(float(np.mean(preds)))

    return grid, np.array(pd_means)


# ── Charting ──────────────────────────────────────────────────────────────────

def _save_html(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(path))
    log.info(f"Chart: {path}")


def make_feature_importance_chart(importance_ranked: list, out_dir: Path,
                                   target_label: str = "MFE_30s") -> None:
    import plotly.graph_objects as go

    features = [x[0] for x in importance_ranked]
    imps     = [x[1] for x in importance_ranked]

    fig = go.Figure(go.Bar(
        x=imps,
        y=features,
        orientation="h",
        marker_color="steelblue",
    ))
    fig.update_layout(
        title=f"GBT Feature Importances (target={target_label}, GroupKFold CV)",
        xaxis_title="Mean Decrease in Impurity",
        yaxis_title="Feature",
        height=max(400, 25 * len(features)),
        yaxis=dict(autorange="reversed"),
    )
    _save_html(fig, out_dir / "charts" / "01_feature_importances.html")


def _pd_shape_label(grid: np.ndarray, pd_means: np.ndarray) -> str:
    """Classify PD curve shape: monotone-increasing, monotone-decreasing, or inverted-U."""
    if len(pd_means) < 4:
        return "insufficient data"
    peak_idx = int(np.argmax(pd_means))
    trough_idx = int(np.argmin(pd_means))
    # Monotone if peak/trough is at an endpoint
    n = len(pd_means)
    if peak_idx == n - 1 and trough_idx == 0:
        return "monotone-increasing"
    if peak_idx == 0 and trough_idx == n - 1:
        return "monotone-decreasing"
    # Inverted-U: peak is not at an endpoint
    if peak_idx not in (0, n - 1):
        pct_rank = 100.0 * peak_idx / (n - 1)
        return f"inverted-U (peak at ~{pct_rank:.0f}th pct of observed range)"
    return "non-monotone"


def make_partial_dependence_charts(
    model,
    X: np.ndarray,
    feature_cols: list[str],
    out_dir: Path,
    target_label: str = "MFE_30s",
    gate_candidates: list[str] | None = None,
) -> dict[str, str]:
    """Produce PD charts for gate_candidates only (or all features if gate_candidates is None).
    Returns dict of {feature: shape_label}."""
    import plotly.graph_objects as go

    targets = gate_candidates if gate_candidates is not None else feature_cols
    shape_labels: dict[str, str] = {}

    for fname in targets:
        if fname not in feature_cols:
            log.warning(f"PD: {fname} not in feature_cols — skipping")
            continue
        fi = feature_cols.index(fname)
        grid, pd_means = compute_partial_dependence(model, X, fi)
        if len(grid) == 0:
            log.warning(f"PD: no data for {fname}")
            continue

        shape = _pd_shape_label(grid, pd_means)
        shape_labels[fname] = shape
        log.info(f"  PD shape [{fname}]: {shape}")

        fig = go.Figure(go.Scatter(
            x=grid,
            y=pd_means,
            mode="lines+markers",
            line=dict(color="steelblue", width=2),
        ))
        fig.update_layout(
            title=f"Partial Dependence: {fname} -> {target_label} | Shape: {shape}",
            xaxis_title=fname,
            yaxis_title=f"Mean Predicted {target_label}",
            height=400,
        )
        _save_html(fig, out_dir / "charts" / f"10_pd_{fname}.html")

    return shape_labels


def make_hawkes_ll_comparison_chart(spearman_results: dict, out_dir: Path) -> None:
    """Bar chart comparing feature importances and correlations for LL window sizes."""
    import plotly.graph_objects as go

    windows      = [25, 50, 100, 200]
    event_rhos   = [spearman_results["event_level"].get(f"hawkes_ll_{w}", {}).get("rho", 0) for w in windows]
    entry_rhos   = [spearman_results["entry_level"].get(f"hawkes_ll_{w}", {}).get("rho", 0) for w in windows]

    fig = go.Figure()
    fig.add_trace(go.Bar(x=[str(w) for w in windows], y=event_rhos, name="event-level rho", marker_color="steelblue"))
    fig.add_trace(go.Bar(x=[str(w) for w in windows], y=entry_rhos, name="entry-level rho", marker_color="coral", opacity=0.6))
    fig.update_layout(
        title="Hawkes LL Window Comparison: Spearman rho vs MFE_30s",
        xaxis_title="LL Window (trades)",
        yaxis_title="Spearman rho",
        barmode="group",
        height=400,
    )
    _save_html(fig, out_dir / "charts" / "05_hawkes_ll_window_comparison.html")


def make_correlation_bar_chart(spearman_results: dict, out_dir: Path) -> None:
    """Horizontal bar chart: event-level rho per feature with 95% CI."""
    import plotly.graph_objects as go

    el  = spearman_results["event_level"]
    cols_sorted = sorted(FEATURE_COLS, key=lambda c: abs(el.get(c, {}).get("rho", 0)), reverse=True)

    rhos   = [el.get(c, {}).get("rho",   0) or 0 for c in cols_sorted]
    ci_lo  = [el.get(c, {}).get("ci_lo", 0) or 0 for c in cols_sorted]
    ci_hi  = [el.get(c, {}).get("ci_hi", 0) or 0 for c in cols_sorted]
    sig    = [el.get(c, {}).get("significant", False) for c in cols_sorted]

    colors = ["steelblue" if s else "lightgray" for s in sig]
    err_lo = [r - lo for r, lo in zip(rhos, ci_lo)]
    err_hi = [hi - r  for r, hi in zip(rhos, ci_hi)]

    fig = go.Figure(go.Bar(
        x=rhos,
        y=cols_sorted,
        orientation="h",
        marker_color=colors,
        error_x=dict(
            type="data",
            symmetric=False,
            array=err_hi,
            arrayminus=err_lo,
        ),
    ))
    fig.update_layout(
        title="Event-level Spearman rho vs MFE_30s (Bonferroni-corrected, 95% CI)",
        xaxis_title="Spearman rho",
        yaxis_title="Feature",
        height=max(400, 25 * len(cols_sorted)),
        yaxis=dict(autorange="reversed"),
    )
    _save_html(fig, out_dir / "charts" / "06_event_correlations_bar.html")


def make_entry_correlations_bar_chart(spearman_results: dict, out_dir: Path) -> None:
    """Horizontal bar chart: entry-level rho per feature (T4b)."""
    import plotly.graph_objects as go

    el = spearman_results["entry_level"]
    cols_sorted = sorted(FEATURE_COLS, key=lambda c: abs(el.get(c, {}).get("rho", 0)), reverse=True)

    rhos   = [el.get(c, {}).get("rho", 0) or 0 for c in cols_sorted]
    colors = ["steelblue" if abs(r) >= 0.05 else "lightgray" for r in rhos]

    fig = go.Figure(go.Bar(
        x=rhos,
        y=cols_sorted,
        orientation="h",
        marker_color=colors,
    ))
    fig.update_layout(
        title="Entry-level Spearman rho vs MFE_30s (all 14 features, n=3.1M samples)",
        xaxis_title="Spearman rho",
        yaxis_title="Feature",
        height=max(400, 25 * len(cols_sorted)),
        yaxis=dict(autorange="reversed"),
    )
    _save_html(fig, out_dir / "charts" / "07_entry_correlations_bar.html")


def make_target_distribution_chart(y: np.ndarray, out_dir: Path) -> None:
    """Histogram of MFE_30s target values."""
    import plotly.graph_objects as go

    finite_y = y[np.isfinite(y)]
    fig = go.Figure(go.Histogram(
        x=finite_y,
        nbinsx=100,
        marker_color="steelblue",
    ))
    fig.update_layout(
        title=f"MFE_30s Distribution (n={len(finite_y):,})",
        xaxis_title="MFE_30s",
        yaxis_title="Count",
        height=400,
    )
    _save_html(fig, out_dir / "charts" / "00_mfe_distribution.html")


def make_scatter_charts(df, feature_cols: list[str], out_dir: Path) -> None:
    """Scatter plot of each feature vs MFE_30s (event-level means)."""
    import plotly.graph_objects as go
    import pandas as pd

    event_df = df.groupby(GROUP_COL).agg(
        {col: "mean" for col in feature_cols + [TARGET_COL]}
    ).reset_index()

    for fi, fname in enumerate(feature_cols):
        x = event_df[fname].values.astype(np.float64)
        y = event_df[TARGET_COL].values.astype(np.float64)
        mask = np.isfinite(x) & np.isfinite(y)

        fig = go.Figure(go.Scatter(
            x=x[mask], y=y[mask],
            mode="markers",
            marker=dict(size=5, color="steelblue", opacity=0.5),
        ))
        fig.update_layout(
            title=f"Event-level {fname} vs MFE_30s (n={mask.sum()})",
            xaxis_title=fname,
            yaxis_title="MFE_30s (event mean)",
            height=400,
        )
        chart_idx = 30 + fi
        _save_html(fig, out_dir / "charts" / f"{chart_idx:02d}_scatter_{fname}.html")


# ── Screen analysis helpers ───────────────────────────────────────────────────

def make_screen_rho_chart(
    spearman_results: dict,
    gbt_importance_ranked: list,
    feature_cols: list[str],
    out_dir: Path,
) -> None:
    """Dual-panel screen chart: event-level rho bar (left) + GBT importance bar (right)."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    el = spearman_results["event_level"]

    # Sort features by |event rho| descending
    sorted_feats = sorted(feature_cols, key=lambda c: abs(el.get(c, {}).get("rho", 0) or 0), reverse=True)

    rhos   = [el.get(c, {}).get("rho", 0) or 0   for c in sorted_feats]
    ci_lo  = [el.get(c, {}).get("ci_lo", 0) or 0 for c in sorted_feats]
    ci_hi  = [el.get(c, {}).get("ci_hi", 0) or 0 for c in sorted_feats]

    # Color: green if passes screen (|rho| >= SCREEN_RHO_MIN), else light gray
    colors_rho = [
        "steelblue" if abs(r) >= SCREEN_RHO_MIN else "lightgray"
        for r in rhos
    ]
    err_lo = [r - lo for r, lo in zip(rhos, ci_lo)]
    err_hi = [hi - r  for r, hi in zip(rhos, ci_hi)]

    # GBT importance in same feature order
    imp_dict = {f: imp for f, imp in gbt_importance_ranked}
    imps = [imp_dict.get(c, 0.0) for c in sorted_feats]
    imp_rank = {f: i + 1 for i, (f, _) in enumerate(
        sorted(gbt_importance_ranked, key=lambda x: x[1], reverse=True)
    )}
    colors_imp = [
        "coral" if imp_rank.get(c, 99) > SCREEN_DROP_RANK else "steelblue"
        for c in sorted_feats
    ]

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Event-level Spearman rho vs MFE_30s", "GBT Feature Importance"),
        shared_yaxes=True,
        horizontal_spacing=0.05,
    )

    fig.add_trace(go.Bar(
        x=rhos,
        y=sorted_feats,
        orientation="h",
        marker_color=colors_rho,
        error_x=dict(type="data", symmetric=False, array=err_hi, arrayminus=err_lo),
        name="event rho",
    ), row=1, col=1)

    fig.add_trace(go.Bar(
        x=imps,
        y=sorted_feats,
        orientation="h",
        marker_color=colors_imp,
        name="GBT importance",
    ), row=1, col=2)

    n_feats = len(sorted_feats)
    fig.update_layout(
        title="Phase L3 Screen: Feature Signal Strength (blue=screen_pass, gray/coral=candidate_drop)",
        height=max(500, 28 * n_feats),
        yaxis=dict(autorange="reversed"),
        yaxis2=dict(autorange="reversed"),
        showlegend=False,
    )
    _save_html(fig, out_dir / "charts" / "01_screen_rho_summary.html")


def build_screen_summary(
    spearman_results: dict,
    gbt_importance_ranked: list,
    feature_cols: list[str],
) -> dict:
    """Build per-feature screen summary: rho, p, importance_rank, screen_pass, drop_candidate."""
    el = spearman_results["event_level"]
    imp_rank = {f: i + 1 for i, (f, _) in enumerate(
        sorted(gbt_importance_ranked, key=lambda x: x[1], reverse=True)
    )}

    features = {}
    for col in feature_cols:
        r = el.get(col, {})
        rho = r.get("rho", float("nan")) or float("nan")
        p   = r.get("p",   float("nan")) or float("nan")
        rank = imp_rank.get(col, len(feature_cols))
        abs_rho = abs(rho) if math.isfinite(rho) else 0.0
        screen_pass     = abs_rho >= SCREEN_RHO_MIN
        drop_candidate  = (not screen_pass) and (rank > SCREEN_DROP_RANK)
        features[col] = {
            "event_rho":      rho,
            "event_p":        p,
            "importance_rank": rank,
            "screen_pass":    screen_pass,
            "drop_candidate": drop_candidate,
        }

    screen_pass_list = [c for c, v in features.items() if v["screen_pass"]]
    drop_list        = [c for c, v in features.items() if v["drop_candidate"]]

    return {
        "features":          features,
        "screen_pass_list":  screen_pass_list,
        "drop_candidate_list": drop_list,
        "screen_rho_min":    SCREEN_RHO_MIN,
        "screen_drop_rank":  SCREEN_DROP_RANK,
        "n_pass":            len(screen_pass_list),
        "n_drop":            len(drop_list),
    }


# ── Main ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Phase L3 model analysis")
    p.add_argument("--input", type=Path,
                   default=None,
                   help="Input parquet path (default: auto-selected based on --screen-only)")
    p.add_argument("--output", type=str, default=None,
                   help="Output directory (default: results/phase_l3/ or results/phase_l3/screen/ with --screen-only)")
    p.add_argument("--screen-only", action="store_true",
                   help="Screen mode: lightweight GBT (n=50), no PD/scatter charts, produces screen_summary.json")
    p.add_argument("--features", type=str, nargs="*", default=None,
                   help="Feature subset to use (space-separated names); default: all 17")
    return p.parse_args()


def main():
    args = parse_args()

    import pandas as pd

    # Resolve output directory
    is_screen = args.screen_only
    if args.output:
        out_dir = Path(args.output)
    elif is_screen:
        out_dir = RESULTS_DIR / "screen"
    else:
        out_dir = RESULTS_DIR

    # Resolve input path
    if args.input is not None:
        input_path = args.input
    elif is_screen:
        # Try to find the 200-event screen parquet by default
        screen_dir = RESULTS_DIR / "screen"
        candidates = sorted(screen_dir.glob("opportunity_set_*.parquet")) if screen_dir.exists() else []
        if candidates:
            input_path = candidates[-1]
            log.info(f"Auto-selected screen input: {input_path}")
        else:
            input_path = screen_dir / "opportunity_set_200.parquet"
    else:
        input_path = RESULTS_DIR / "opportunity_set.parquet"

    # Resolve feature list
    if args.features:
        unknown = [f for f in args.features if f not in FEATURE_COLS]
        if unknown:
            print(f"ERROR: unknown features: {unknown}")
            print(f"Valid features: {FEATURE_COLS}")
            return 1
        feature_cols = args.features
        log.info(f"Using {len(feature_cols)} features (from --features flag)")
    else:
        feature_cols = FEATURE_COLS
        log.info(f"Using all {len(feature_cols)} features")

    n_feats = len(feature_cols)
    bonferroni_alpha = 0.05 / n_feats

    # Load data
    log.info(f"Loading: {input_path}")
    if not input_path.exists():
        print(f"ERROR: {input_path} not found. Run phase_l3_opportunity_set first.")
        return 1

    df = pd.read_parquet(str(input_path))
    log.info(f"Loaded {len(df):,} rows x {len(df.columns)} cols")

    # Drop rows with null target
    n_before = len(df)
    df = df[df[TARGET_COL].notna()].reset_index(drop=True)
    log.info(f"Rows after dropping null target: {len(df):,} (dropped {n_before - len(df):,})")

    if len(df) < 100:
        print(f"ERROR: only {len(df)} rows after filtering. Not enough to model.")
        return 1

    log.info(f"Unique events: {df[GROUP_COL].nunique()}")
    log.info(f"Target (MFE_30s): mean={df[TARGET_COL].mean():.4f}  "
             f"std={df[TARGET_COL].std():.4f}  "
             f"p50={df[TARGET_COL].median():.4f}")

    # T1a — feature null rate hard stop (> 5% after load)
    log.info("T1a: Checking feature null rates after load...")
    null_violations = []
    for col in feature_cols:
        if col not in df.columns:
            log.error(f"T1a HARD STOP: column {col} missing from parquet")
            return 1
        null_rate = float(df[col].isna().mean())
        log.info(f"  null_rate[{col}] = {null_rate:.4f}")
        if null_rate > 0.05:
            null_violations.append((col, null_rate))
    if null_violations:
        print("\nT1a HARD STOP: Feature null rate > 5% after load:")
        for col, rate in null_violations:
            print(f"  {col}: {rate:.1%}")
        return 1
    log.info("T1a: All feature null rates <= 5% — PASS")

    # 1. Spearman correlations
    spearman_results = run_spearman_analysis(df, feature_cols=feature_cols)

    # 2. GBT model (full mode uses log1p target to compress heavy right tail)
    gbt_params = GBT_SCREEN_PARAMS if is_screen else GBT_PARAMS
    gbt_results = run_gbt_analysis(df, feature_cols=feature_cols, gbt_params=gbt_params,
                                   log1p_target=(not is_screen))
    model  = gbt_results.pop("_model")
    X_full = gbt_results.pop("_X")
    _feature_cols_out = gbt_results.pop("_feature_cols")
    target_label = gbt_results.get("target_label", TARGET_COL)

    # 3. Charts
    (out_dir / "charts").mkdir(parents=True, exist_ok=True)

    if is_screen:
        # Screen mode: only the dual-panel screen chart
        log.info("Screen mode: producing screen_rho_summary chart only (no PD/scatter)")
        make_screen_rho_chart(spearman_results, gbt_results["importance_ranked"], feature_cols, out_dir)
    else:
        # Full mode: all charts
        y_all = df[TARGET_COL].values.astype(np.float64)
        make_target_distribution_chart(y_all, out_dir)
        make_feature_importance_chart(gbt_results["importance_ranked"], out_dir,
                                      target_label=target_label)
        pd_shape_labels = make_partial_dependence_charts(
            model, X_full, _feature_cols_out, out_dir,
            target_label=target_label,
            gate_candidates=PD_GATE_CANDIDATES,
        )
        make_hawkes_ll_comparison_chart(spearman_results, out_dir)
        make_correlation_bar_chart(spearman_results, out_dir)
        make_entry_correlations_bar_chart(spearman_results, out_dir)
        make_scatter_charts(df, feature_cols, out_dir)

    # 4. Build screen summary (screen mode only) — compute once, use twice
    screen_summary = None
    if is_screen:
        screen_summary = build_screen_summary(
            spearman_results, gbt_results["importance_ranked"], feature_cols
        )

    # 5. Write JSON outputs
    _write_json(
        {
            "feature_correlations_entry_level": spearman_results["entry_level"],
            "feature_correlations_event_level": spearman_results["event_level"],
            "bonferroni_alpha": bonferroni_alpha,
            "n_features": n_feats,
        },
        out_dir / "correlation_summary.json",
    )
    _write_json(
        {k: v for k, v in gbt_results.items() if not k.startswith("_")},
        out_dir / "gbt_summary.json",
    )
    if screen_summary is not None:
        _write_json(screen_summary, out_dir / "screen_summary.json")

    # 6. Console summary
    mode_tag = " [SCREEN]" if is_screen else ""
    print(f"\n=== Phase L3 Model Results{mode_tag} ===")
    print(f"Samples: {len(df):,} | Events: {df[GROUP_COL].nunique()}")
    n_est = gbt_params["n_estimators"]
    print(f"GBT target: {target_label}")
    if not is_screen:
        print(f"\nCV Fold Results (Spearman rho | R2 | MAE):")
        for fr in gbt_results["fold_results"]:
            print(f"  Fold {fr['fold']}: rho={fr['spearman_rho']:+.4f}  R2={fr['r2']:.4f}  MAE={fr['mae']:.4f}")
        print(f"  Mean:  rho={gbt_results['cv_spearman_rho_mean']:+.4f} +/- {gbt_results['cv_spearman_rho_std']:.4f}")
        print(f"         R2={gbt_results['cv_r2_mean']:.4f} +/- {gbt_results['cv_r2_std']:.4f}")
        print(f"         MAE={gbt_results['cv_mae_mean']:.4f} +/- {gbt_results['cv_mae_std']:.4f}")
    else:
        print(f"GBT CV R2:  {gbt_results['cv_r2_mean']:.4f} +/- {gbt_results['cv_r2_std']:.4f}  (n_estimators={n_est})")
        print(f"GBT CV MAE: {gbt_results['cv_mae_mean']:.4f} +/- {gbt_results['cv_mae_std']:.4f}")

    print(f"\nBonferroni threshold: p < {bonferroni_alpha:.4e} ({n_feats} features)")
    print("\nFeatures by event-level |rho| (desc):")
    el = spearman_results["event_level"]
    top_by_rho = sorted(feature_cols, key=lambda c: abs(el.get(c, {}).get("rho", 0) or 0), reverse=True)
    imp_rank_lookup = {f: i + 1 for i, (f, _) in enumerate(
        sorted(gbt_results["importance_ranked"], key=lambda x: x[1], reverse=True)
    )}
    for fname in top_by_rho:
        r = el.get(fname, {})
        rho_val = r.get("rho", float("nan"))
        p_val   = r.get("p",   float("nan"))
        if is_screen:
            abs_rho = abs(rho_val) if math.isfinite(rho_val) else 0.0
            pass_tag = "PASS" if abs_rho >= SCREEN_RHO_MIN else "drop"
            imp_rank_val = imp_rank_lookup.get(fname, "-")
            print(f"  [{pass_tag}] {fname:30s}  rho={rho_val:+.4f}  p={p_val:.3e}  imp_rank={imp_rank_val}")
        else:
            sig = "*" if r.get("significant", False) else " "
            imp_rank_val = imp_rank_lookup.get(fname, "-")
            entry_rho = spearman_results["entry_level"].get(fname, {}).get("rho", float("nan"))
            print(f"  {sig} {fname:30s}  event_rho={rho_val:+.4f}  entry_rho={entry_rho:+.4f}  p={p_val:.3e}  imp_rank={imp_rank_val}")

    if screen_summary is not None:
        print(f"\nScreen pass ({screen_summary['n_pass']} features, |rho|>={SCREEN_RHO_MIN}):")
        for f in screen_summary["screen_pass_list"]:
            print(f"    {f}")
        if screen_summary["drop_candidate_list"]:
            print(f"\nDrop candidates ({screen_summary['n_drop']} features, "
                  f"|rho|<{SCREEN_RHO_MIN} AND imp_rank>{SCREEN_DROP_RANK}):")
            for f in screen_summary["drop_candidate_list"]:
                print(f"    {f}")
    else:
        print("\nTop 5 features by GBT importance:")
        for fname, imp in gbt_results["importance_ranked"][:5]:
            print(f"    {fname:30s}  {imp:.4f}")
        print("\nPartial Dependence Shapes (gate candidates):")
        for fname in PD_GATE_CANDIDATES:
            shape = pd_shape_labels.get(fname, "not computed")
            print(f"    {fname:30s}  {shape}")
        # Escalation checks
        cv_rho_mean = gbt_results.get("cv_spearman_rho_mean", float("nan"))
        ll50_rank   = imp_rank_lookup.get("hawkes_ll_50", 99)
        ll50_shape  = pd_shape_labels.get("hawkes_ll_50", "not computed")
        print("\n--- Escalation Check ---")
        rho_pass = math.isfinite(cv_rho_mean) and cv_rho_mean >= 0.05
        print(f"  CV Spearman rho mean: {cv_rho_mean:+.4f}  {'PASS' if rho_pass else 'HARD STOP (< 0.05)'}")
        rank_pass = ll50_rank <= 5
        print(f"  hawkes_ll_50 importance rank: {ll50_rank}  {'PASS' if rank_pass else 'HARD STOP (outside top 5)'}")
        # PD shape check: non-monotone peak below 75th pct
        if "inverted-U" in ll50_shape and "75th" not in ll50_shape:
            pct_str = ll50_shape.split("~")[1].split("th")[0] if "~" in ll50_shape else "?"
            pd_pass = False
            try:
                pct_val = float(pct_str)
                pd_pass = pct_val >= 75
            except ValueError:
                pass
        else:
            pd_pass = True
        print(f"  hawkes_ll_50 PD shape: {ll50_shape}  {'PASS' if pd_pass else 'HARD STOP (non-monotone peak < 75th pct)'}")

    print(f"\nResults written to: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
