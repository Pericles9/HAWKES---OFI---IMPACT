#!/usr/bin/env python3
"""
Phase L -- Momentum Exhaustion & Burstiness Research
=====================================================
Computes 6 event-level features from tick and trade data and correlates
them with event-level total PnL (USD).

Features:
  L1 cvd_slope         -- linear slope of CVD(t) in [T_event, T_event+300s]
  L2 cvd_div           -- Spearman(CVD, mid) at 30s intervals over 300s window
  L3 burstiness_cv     -- CV of inter-arrival times in [T_event, T_event+300s]
  L4 ofi_autocorr      -- lag-1 OFI autocorrelation in [T+300s, T+660s]
  L5 sell_ratio_cv     -- CV of sell_ratio_at_entry across entries per event
  L6 spread_slope      -- linear slope of spread_pct(t) in [T_event, T_event+300s]

Source trades: results/phase_e_v6/backtest_val_trades.json  (J4 full val)
Event PnL:     results/phase_h/h4_full_val/event_level_summary.json

Writes to: results/phase_l/
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import pickle
import sys
import tempfile
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loaders.trades import load_trades
from data.loaders.quotes import load_quotes
from data.schemas.mom_db import NS_PER_SECOND

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = _ROOT / "results" / "phase_l"
CHARTS_DIR = RESULTS_DIR / "charts"
LOG_DIR = _ROOT / "logs"
CHECKPOINT_DIR = _ROOT / "checkpoints"

TRADES_PATH = _ROOT / "results" / "phase_e_v6" / "backtest_val_trades.json"
EVENT_PNL_PATH = _ROOT / "results" / "phase_h" / "h4_full_val" / "event_level_summary.json"
HOLDOUT_PATH = _ROOT / "config" / "holdout_boundary.json"

PHASE_NAME = "phase_l_features"
WINDOW_SEC = 300.0        # L1/L2/L3/L6 window after T_event
L4_OFFSET_SEC = 300.0    # L4 window start (T_event + 300s)
L4_END_SEC = 660.0       # L4 window end (T_event + 660s)
MIN_TRADES = 10          # min trades for non-null feature
MIN_QUOTES = 10          # min quotes for non-null L6
CVD_INTERVALS = 11       # 0, 30, ..., 300s (11 points)
N_BOOTSTRAP = 1000       # resamples for CI
CHECKPOINT_INTERVAL = 50
BAR_SEC = 15             # candlestick bar width

FEATURE_COLS = [
    "cvd_slope",
    "cvd_div",
    "burstiness_cv",
    "ofi_autocorr",
    "sell_ratio_cv",
    "spread_slope",
]

FEATURE_LABELS = {
    "cvd_slope":    "CVD Slope (shares/s)",
    "cvd_div":      "CVD-Price Divergence (Spearman rho)",
    "burstiness_cv":"Inter-Arrival CV",
    "ofi_autocorr": "OFI Autocorrelation (lag-1)",
    "sell_ratio_cv":"Sell Ratio CV",
    "spread_slope": "Spread Slope (%/s)",
}


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(phase_name: str) -> logging.Logger:
    LOG_DIR.mkdir(exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"{phase_name}_{ts}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | pid=%(process)d | %(message)s",
        handlers=[
            logging.FileHandler(str(log_path), encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    logger = logging.getLogger(phase_name)
    logger.info(f"Logging to {log_path}")
    return logger


logger: logging.Logger = logging.getLogger(PHASE_NAME)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def write_json_atomic(data: dict | list, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, suffix=".tmp", delete=False, encoding="utf-8"
    ) as f:
        json.dump(data, f, indent=2, default=_json_default)
        tmp = Path(f.name)
    os.replace(str(tmp), str(path))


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


def _tick_test_sides(prices: np.ndarray) -> np.ndarray:
    """Lee-Ready tick-test. +1 uptick, -1 downtick, carry-forward on no-change."""
    n = len(prices)
    sides = np.empty(n, dtype=np.float64)
    if n == 0:
        return sides
    sides[0] = 1.0
    last = 1.0
    for i in range(1, n):
        if prices[i] > prices[i - 1]:
            last = 1.0
        elif prices[i] < prices[i - 1]:
            last = -1.0
        sides[i] = last
    return sides


# ---------------------------------------------------------------------------
# Test split assertion
# ---------------------------------------------------------------------------

def assert_test_split(event_dates: list[str]) -> None:
    if not HOLDOUT_PATH.exists():
        raise FileNotFoundError(f"Holdout boundary not found: {HOLDOUT_PATH}")
    with open(HOLDOUT_PATH) as f:
        boundary = json.load(f)
    boundary_date = boundary["test_split_start_date"]
    violations = [d for d in event_dates if d >= boundary_date]
    if violations:
        raise ValueError(
            f"TEST SPLIT VIOLATION: {len(violations)} events at or after "
            f"holdout boundary {boundary_date}. First: {violations[0]}"
        )
    logger.info(f"Test split assertion passed. Boundary: {boundary_date}")


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def save_checkpoint(phase: str, idx: int, state: dict) -> None:
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    path = CHECKPOINT_DIR / f"{phase}_checkpoint_{idx}.pkl"
    with open(path, "wb") as f:
        pickle.dump(state, f)
    logger.info(f"Checkpoint written at {idx} -> {path}")


def load_checkpoint(phase: str):
    paths = sorted(CHECKPOINT_DIR.glob(f"{phase}_checkpoint_*.pkl"))
    if not paths:
        return None
    latest = paths[-1]
    idx = int(latest.stem.split("_")[-1])
    with open(latest, "rb") as f:
        state = pickle.load(f)
    logger.info(f"Resuming from checkpoint: {idx} events ({latest})")
    return idx, state


def cleanup_checkpoints(phase: str) -> None:
    for p in CHECKPOINT_DIR.glob(f"{phase}_checkpoint_*.pkl"):
        p.unlink()
    logger.info(f"Checkpoints cleaned for {phase}")


# ---------------------------------------------------------------------------
# Feature computation -- worker
# ---------------------------------------------------------------------------

def _compute_features(
    td_timestamps, td_prices, td_sizes,
    qd_timestamps, qd_bid, qd_ask,
    T_event_ns: int,
) -> dict:
    """
    Compute L1/L2/L3/L4/L6 for one event.
    Returns dict with feature values (nan if not computable).
    """
    NS = NS_PER_SECOND
    end_ns = T_event_ns + int(WINDOW_SEC * NS)
    l4_lo_ns = T_event_ns + int(L4_OFFSET_SEC * NS)
    l4_hi_ns = T_event_ns + int(L4_END_SEC * NS)

    # ---- Window trade slice (L1, L2, L3) ----
    mask_w = (td_timestamps >= T_event_ns) & (td_timestamps <= end_ns)
    ts_w = td_timestamps[mask_w]
    pr_w = td_prices[mask_w]
    sz_w = td_sizes[mask_w].astype(np.float64)
    n_w = int(mask_w.sum())

    # ---- L1: CVD slope ----
    cvd_slope = float("nan")
    if n_w >= MIN_TRADES:
        sides_w = _tick_test_sides(pr_w)
        cvd_w = np.cumsum(sides_w * sz_w)
        elapsed_w = (ts_w - T_event_ns).astype(np.float64) / NS
        try:
            slope, _, _, _, _ = scipy.stats.linregress(elapsed_w, cvd_w)
            cvd_slope = float(slope)
        except Exception:
            pass

    # ---- L2: CVD-price divergence ----
    cvd_div = float("nan")
    if n_w >= MIN_TRADES and len(qd_timestamps) >= MIN_QUOTES:
        cvd_pts = []
        mid_pts = []
        for k in range(CVD_INTERVALS):
            t_k = T_event_ns + int(k * 30 * NS)
            # CVD at t_k = cumsum(sides * sizes) for [T_event, t_k]
            sub_mask = (td_timestamps >= T_event_ns) & (td_timestamps <= t_k)
            sub_pr = td_prices[sub_mask]
            sub_sz = td_sizes[sub_mask].astype(np.float64)
            if len(sub_pr) < 2:
                cvd_pts.append(float("nan"))
                mid_pts.append(float("nan"))
                continue
            sub_sides = _tick_test_sides(sub_pr)
            cvd_pts.append(float(np.sum(sub_sides * sub_sz)))
            # Nearest quote at or before t_k
            q_idx_arr = np.where(qd_timestamps <= t_k)[0]
            if len(q_idx_arr) == 0:
                mid_pts.append(float("nan"))
            else:
                idx = int(q_idx_arr[-1])
                b = float(qd_bid[idx])
                a = float(qd_ask[idx])
                mid = (b + a) / 2.0 if b > 0 and a > 0 else float("nan")
                mid_pts.append(mid)

        valid = [
            (c, m) for c, m in zip(cvd_pts, mid_pts)
            if not (math.isnan(c) or math.isnan(m))
        ]
        if len(valid) >= 5:
            c_arr = np.array([x[0] for x in valid])
            m_arr = np.array([x[1] for x in valid])
            try:
                rho, _ = scipy.stats.spearmanr(c_arr, m_arr)
                cvd_div = float(rho) if not math.isnan(rho) else float("nan")
            except Exception:
                pass

    # ---- L3: Inter-arrival burstiness ----
    burstiness_cv = float("nan")
    burstiness_fano = float("nan")
    if n_w >= MIN_TRADES:
        dt = np.diff(ts_w.astype(np.float64)) / NS  # seconds
        mean_dt = float(dt.mean())
        if mean_dt > 0:
            burstiness_cv = float(dt.std() / mean_dt)
            burstiness_fano = float(dt.var() / mean_dt)

    # ---- L4: OFI lag-1 autocorrelation [T_event+300s, T_event+660s] ----
    ofi_autocorr = float("nan")
    mask_l4 = (td_timestamps >= l4_lo_ns) & (td_timestamps < l4_hi_ns)
    pr_l4 = td_prices[mask_l4]
    if len(pr_l4) >= MIN_TRADES:
        sides_l4 = _tick_test_sides(pr_l4)
        if len(sides_l4) >= 2:
            try:
                corr = float(np.corrcoef(sides_l4[:-1], sides_l4[1:])[0, 1])
                ofi_autocorr = corr if not math.isnan(corr) else float("nan")
            except Exception:
                pass

    # ---- L6: Spread slope ----
    spread_slope = float("nan")
    q_mask_w = (qd_timestamps >= T_event_ns) & (qd_timestamps <= end_ns)
    q_ts_w = qd_timestamps[q_mask_w]
    q_bid_w = qd_bid[q_mask_w]
    q_ask_w = qd_ask[q_mask_w]
    valid_q = (q_bid_w > 0) & (q_ask_w > 0)
    q_ts_w = q_ts_w[valid_q]
    q_bid_w = q_bid_w[valid_q]
    q_ask_w = q_ask_w[valid_q]
    if len(q_ts_w) >= MIN_QUOTES:
        mid_q = (q_bid_w + q_ask_w) / 2.0
        spread_pct = np.where(mid_q > 0, (q_ask_w - q_bid_w) / mid_q * 100.0, np.nan)
        valid_sp = ~np.isnan(spread_pct)
        if valid_sp.sum() >= MIN_QUOTES:
            q_elapsed = (q_ts_w[valid_sp] - T_event_ns).astype(np.float64) / NS
            try:
                slope, _, _, _, _ = scipy.stats.linregress(q_elapsed, spread_pct[valid_sp])
                spread_slope = float(slope)
            except Exception:
                pass

    return {
        "cvd_slope":       cvd_slope,
        "cvd_div":         cvd_div,
        "burstiness_cv":   burstiness_cv,
        "burstiness_fano": burstiness_fano,
        "ofi_autocorr":    ofi_autocorr,
        "spread_slope":    spread_slope,
    }


def process_event(args: tuple) -> dict:
    """Worker: compute tick-data features for one event."""
    ticker, date, T_event_t_sec = args
    try:
        td = load_trades(ticker, date, 0.0)
        if td.n_trades < MIN_TRADES:
            return {
                "status": "null",
                "ticker": ticker,
                "date": date,
                "reason": f"only {td.n_trades} trades in session",
                **{c: float("nan") for c in FEATURE_COLS if c != "sell_ratio_cv"},
                "burstiness_fano": float("nan"),
            }

        NS = NS_PER_SECOND
        T_event_ns = int(td.timestamps[0]) + int(T_event_t_sec * NS)

        try:
            qd = load_quotes(ticker, date, 0.0)
            qd_ts = qd.timestamps
            qd_bid = qd.bid_prices
            qd_ask = qd.ask_prices
        except Exception:
            qd_ts = np.array([], dtype=np.int64)
            qd_bid = np.array([], dtype=np.float64)
            qd_ask = np.array([], dtype=np.float64)

        feats = _compute_features(
            td.timestamps, td.prices, td.sizes,
            qd_ts, qd_bid, qd_ask,
            T_event_ns,
        )
        return {"status": "success", "ticker": ticker, "date": date, **feats}

    except Exception as e:
        return {
            "status": "error",
            "ticker": ticker,
            "date": date,
            "error": str(e),
            "traceback": traceback.format_exc(),
            **{c: float("nan") for c in FEATURE_COLS if c != "sell_ratio_cv"},
            "burstiness_fano": float("nan"),
        }


# ---------------------------------------------------------------------------
# Chart generation
# ---------------------------------------------------------------------------

def _make_scatter(
    x_vals, y_vals, xlabel: str, ylabel: str, title: str, out_path: Path
) -> None:
    try:
        import plotly.graph_objects as go

        valid = [(x, y) for x, y in zip(x_vals, y_vals)
                 if not (math.isnan(x) or math.isnan(y))]
        if len(valid) < 5:
            return
        xv = np.array([v[0] for v in valid])
        yv = np.array([v[1] for v in valid])
        slope, intercept, r, p, _ = scipy.stats.linregress(xv, yv)
        xfit = np.linspace(xv.min(), xv.max(), 100)
        yfit = slope * xfit + intercept

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=xv.tolist(), y=yv.tolist(),
            mode="markers",
            marker=dict(size=5, opacity=0.6),
            name="events",
        ))
        fig.add_trace(go.Scatter(
            x=xfit.tolist(), y=yfit.tolist(),
            mode="lines", line=dict(color="red"),
            name=f"r={r:.3f} p={p:.2e}",
        ))
        fig.update_layout(
            title=title, xaxis_title=xlabel, yaxis_title=ylabel,
            width=700, height=500,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(out_path))
    except Exception as ex:
        logger.warning(f"Scatter chart failed for {title}: {ex}")


def _make_corr_bar(
    feature_names: list[str],
    corrs: list[float],
    ci_lo: list[float],
    ci_hi: list[float],
    out_path: Path,
) -> None:
    try:
        import plotly.graph_objects as go

        colors = ["green" if c > 0 else "red" for c in corrs]
        err_lo = [c - lo for c, lo in zip(corrs, ci_lo)]
        err_hi = [hi - c for c, hi in zip(corrs, ci_hi)]

        fig = go.Figure(go.Bar(
            x=feature_names,
            y=corrs,
            marker_color=colors,
            error_y=dict(
                type="data",
                symmetric=False,
                array=err_hi,
                arrayminus=err_lo,
            ),
        ))
        fig.add_hline(y=0, line_dash="dash", line_color="black")
        fig.update_layout(
            title="Feature Correlations vs Event PnL (Spearman rho, 95% bootstrap CI)",
            xaxis_title="Feature",
            yaxis_title="Spearman rho",
            width=800, height=500,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(out_path))
    except Exception as ex:
        logger.warning(f"Correlation bar chart failed: {ex}")


def _make_corr_heatmap(
    df: pd.DataFrame,
    feature_cols: list[str],
    out_path: Path,
) -> None:
    try:
        import plotly.graph_objects as go

        sub = df[feature_cols].dropna()
        if len(sub) < 10:
            return
        n = len(feature_cols)
        mat = np.full((n, n), float("nan"))
        for i, c1 in enumerate(feature_cols):
            for j, c2 in enumerate(feature_cols):
                valid = sub[[c1, c2]].dropna()
                if len(valid) >= 10:
                    result = scipy.stats.spearmanr(valid[c1].values, valid[c2].values)
                    rho_val = np.asarray(result[0]).flat[0]
                    mat[i, j] = float(rho_val) if not math.isnan(float(rho_val)) else float("nan")

        short_names = [FEATURE_LABELS.get(c, c).split("(")[0].strip() for c in feature_cols]
        fig = go.Figure(go.Heatmap(
            z=mat.tolist(),
            x=short_names,
            y=short_names,
            colorscale="RdBu",
            zmid=0,
            zmin=-1, zmax=1,
            text=[[f"{v:.2f}" if not math.isnan(v) else "" for v in row] for row in mat],
            texttemplate="%{text}",
        ))
        fig.update_layout(
            title="Pairwise Spearman Correlation Matrix — Phase L Features",
            width=700, height=600,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(out_path))
    except Exception as ex:
        logger.warning(f"Heatmap chart failed: {ex}")


def _make_quartile_violin(
    df: pd.DataFrame,
    feature_cols: list[str],
    pnl_col: str,
    out_path: Path,
) -> None:
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        n = len(feature_cols)
        fig = make_subplots(rows=2, cols=3, subplot_titles=[
            FEATURE_LABELS.get(c, c).split("(")[0].strip() for c in feature_cols
        ])

        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
        quartile_labels = ["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"]

        for idx, col in enumerate(feature_cols):
            row = idx // 3 + 1
            col_idx = idx % 3 + 1
            sub = df[[col, pnl_col]].dropna()
            if len(sub) < 20:
                continue
            sub = sub.copy()
            sub["quartile"] = pd.qcut(sub[col], q=4, labels=[1, 2, 3, 4])
            for q, (label, color) in enumerate(zip(quartile_labels, colors), start=1):
                vals = sub.loc[sub["quartile"] == q, pnl_col].values
                if len(vals) == 0:
                    continue
                fig.add_trace(
                    go.Violin(
                        y=vals.tolist(),
                        name=label,
                        legendgroup=label,
                        showlegend=(idx == 0),
                        box_visible=True,
                        meanline_visible=True,
                        fillcolor=color,
                        opacity=0.6,
                        line_color=color,
                    ),
                    row=row, col=col_idx,
                )

        fig.update_layout(
            title="Event PnL Distribution by Feature Quartile",
            height=800, width=1200,
            violinmode="group",
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(out_path))
    except Exception as ex:
        logger.warning(f"Quartile violin chart failed: {ex}")


def _build_ohlcv_bars(
    timestamps: np.ndarray,
    prices: np.ndarray,
    sizes: np.ndarray,
    start_ns: int,
    end_ns: int,
    bar_ns: int,
) -> list[dict]:
    """Build 15s OHLCV bars from tick data."""
    bars = []
    t = start_ns
    while t < end_ns:
        t_end = t + bar_ns
        mask = (timestamps >= t) & (timestamps < t_end)
        if mask.sum() > 0:
            p = prices[mask]
            s = sizes[mask]
            bars.append({
                "t_sec": float(t - start_ns) / NS_PER_SECOND,
                "open": float(p[0]),
                "high": float(p.max()),
                "low": float(p.min()),
                "close": float(p[-1]),
                "volume": int(s.sum()),
            })
        t = t_end
    return bars


def _make_candlestick_charts(
    selected_events: list[dict],
    df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """
    Generate 6 candlestick charts (one per feature).
    Each chart: 3 columns (events) x 6 rows (3 groups x 2 rows each: candle + signal).
    Events: top 3, median 3, bottom 3 by total_pnl_usd.
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        logger.warning("plotly not available; skipping candlestick charts")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    # Load tick data for the 9 selected events
    event_data = {}
    for ev in selected_events:
        ticker, date = ev["ticker"], ev["date"]
        key = (ticker, date)
        try:
            td = load_trades(ticker, date, 0.0)
            try:
                qd = load_quotes(ticker, date, 0.0)
            except Exception:
                qd = None

            T_event_t_sec = float(df.loc[
                (df["ticker"] == ticker) & (df["date"] == date), "T_event_t_sec"
            ].iloc[0])
            T_event_ns = int(td.timestamps[0]) + int(T_event_t_sec * NS_PER_SECOND)

            # Build bars for [T_event, T_event+660s]
            bar_ns = int(BAR_SEC * NS_PER_SECOND)
            end_ns = T_event_ns + int(L4_END_SEC * NS_PER_SECOND)
            bars = _build_ohlcv_bars(
                td.timestamps, td.prices, td.sizes,
                T_event_ns, end_ns, bar_ns,
            )
            event_data[key] = {
                "bars": bars,
                "td": td,
                "qd": qd,
                "T_event_ns": T_event_ns,
                "ticker": ticker,
                "date": date,
                "total_pnl_usd": float(df.loc[
                    (df["ticker"] == ticker) & (df["date"] == date), "total_pnl_usd"
                ].iloc[0]),
            }
        except Exception as ex:
            logger.warning(f"Failed to load data for {ticker} {date}: {ex}")

    if len(event_data) < 3:
        logger.warning("Too few events with data for candlestick charts; skipping")
        return

    # Group labels
    groups = [
        ("Top PnL", selected_events[:3]),
        ("Median PnL", selected_events[3:6]),
        ("Bottom PnL", selected_events[6:9]),
    ]

    for feat_idx, feat_col in enumerate(FEATURE_COLS):
        feat_label = FEATURE_LABELS.get(feat_col, feat_col).split("(")[0].strip()

        # 6 rows (2 per group) x 3 cols
        specs = []
        for g in range(3):
            specs.append([{"type": "candlestick"} for _ in range(3)])
            specs.append([{"type": "scatter"} for _ in range(3)])

        row_titles = []
        for g_label, _ in groups:
            row_titles.extend([g_label, feat_label])

        fig = make_subplots(
            rows=6, cols=3,
            specs=specs,
            row_heights=[0.15, 0.05, 0.15, 0.05, 0.15, 0.05],
            vertical_spacing=0.04,
            horizontal_spacing=0.04,
        )

        for g_idx, (g_label, evs) in enumerate(groups):
            for c_idx, ev in enumerate(evs):
                key = (ev["ticker"], ev["date"])
                if key not in event_data:
                    continue
                ed = event_data[key]
                bars = ed["bars"]
                if not bars:
                    continue

                t_secs = [b["t_sec"] for b in bars]
                opens = [b["open"] for b in bars]
                highs = [b["high"] for b in bars]
                lows = [b["low"] for b in bars]
                closes = [b["close"] for b in bars]

                candle_row = g_idx * 2 + 1
                signal_row = g_idx * 2 + 2
                col = c_idx + 1

                feat_val = float(df.loc[
                    (df["ticker"] == ev["ticker"]) & (df["date"] == ev["date"]),
                    feat_col
                ].iloc[0]) if feat_col in df.columns else float("nan")
                pnl_val = ed["total_pnl_usd"]
                title_str = (
                    f"{ev['ticker']} {ev['date']}<br>"
                    f"{feat_col}={feat_val:.3g} pnl=${pnl_val:.0f}"
                )

                fig.add_trace(
                    go.Candlestick(
                        x=t_secs,
                        open=opens,
                        high=highs,
                        low=lows,
                        close=closes,
                        name=title_str,
                        showlegend=False,
                        increasing_line_color="green",
                        decreasing_line_color="red",
                    ),
                    row=candle_row, col=col,
                )

                # Feature signal trace
                _add_feature_signal(
                    fig, ed, feat_col, ev["ticker"], ev["date"],
                    signal_row, col, df,
                )

        fig.update_layout(
            title=f"Phase L -- {feat_label} -- Candlestick Grid (Top / Median / Bottom PnL)",
            height=1200, width=1400,
            showlegend=False,
        )
        fig.update_xaxes(rangeslider_visible=False)
        chart_num = feat_idx + 10  # charts 10-15
        out_path = out_dir / f"{chart_num:02d}_{feat_col}_candlestick.html"
        try:
            fig.write_html(str(out_path))
            logger.info(f"Candlestick chart written: {out_path}")
        except Exception as ex:
            logger.warning(f"Failed to write candlestick chart {out_path}: {ex}")


def _add_feature_signal(
    fig, ed: dict, feat_col: str,
    ticker: str, date: str,
    row: int, col: int,
    df: pd.DataFrame,
) -> None:
    """Add feature-specific signal trace to the signal subplot."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        return

    td = ed["td"]
    qd = ed.get("qd")
    T_event_ns = ed["T_event_ns"]
    NS = NS_PER_SECOND
    end_ns = T_event_ns + int(WINDOW_SEC * NS)

    try:
        if feat_col == "cvd_slope":
            # CVD time series
            mask = (td.timestamps >= T_event_ns) & (td.timestamps <= end_ns)
            ts_w = td.timestamps[mask]
            pr_w = td.prices[mask]
            sz_w = td.sizes[mask].astype(np.float64)
            if len(ts_w) >= 2:
                sides = _tick_test_sides(pr_w)
                cvd = np.cumsum(sides * sz_w)
                t_secs = ((ts_w - T_event_ns).astype(float) / NS).tolist()
                fig.add_trace(go.Scatter(
                    x=t_secs, y=cvd.tolist(), mode="lines",
                    line=dict(color="blue", width=1), showlegend=False,
                ), row=row, col=col)

        elif feat_col == "cvd_div":
            # Normalized CVD and normalized mid
            if qd is not None and len(qd.timestamps) >= 2:
                cvd_pts, mid_pts, t_pts = [], [], []
                for k in range(CVD_INTERVALS):
                    t_k = T_event_ns + int(k * 30 * NS)
                    sub_mask = (td.timestamps >= T_event_ns) & (td.timestamps <= t_k)
                    pr_sub = td.prices[sub_mask]
                    sz_sub = td.sizes[sub_mask].astype(np.float64)
                    if len(pr_sub) >= 2:
                        sides_sub = _tick_test_sides(pr_sub)
                        cvd_pts.append(float(np.sum(sides_sub * sz_sub)))
                    else:
                        cvd_pts.append(float("nan"))
                    q_idx_arr = np.where(qd.timestamps <= t_k)[0]
                    if len(q_idx_arr) > 0:
                        idx = int(q_idx_arr[-1])
                        b, a = float(qd.bid_prices[idx]), float(qd.ask_prices[idx])
                        mid_pts.append((b + a) / 2.0 if b > 0 and a > 0 else float("nan"))
                    else:
                        mid_pts.append(float("nan"))
                    t_pts.append(float(k * 30))

                cvd_arr = np.array(cvd_pts, dtype=float)
                mid_arr = np.array(mid_pts, dtype=float)
                max_c = np.nanmax(np.abs(cvd_arr)) if np.any(~np.isnan(cvd_arr)) else 1.0
                mid0 = mid_arr[0] if not math.isnan(mid_arr[0]) else 1.0
                cvd_norm = cvd_arr / max_c if max_c > 0 else cvd_arr
                mid_norm = (mid_arr - mid0) / mid0 * 100 if mid0 > 0 else mid_arr

                fig.add_trace(go.Scatter(
                    x=t_pts, y=cvd_norm.tolist(),
                    mode="lines+markers", name="CVD (norm)",
                    line=dict(color="blue", width=1), showlegend=False,
                ), row=row, col=col)
                fig.add_trace(go.Scatter(
                    x=t_pts, y=mid_norm.tolist(),
                    mode="lines+markers", name="mid_pct_chg",
                    line=dict(color="orange", width=1), showlegend=False,
                ), row=row, col=col)

        elif feat_col == "burstiness_cv":
            # Inter-arrival times
            mask = (td.timestamps >= T_event_ns) & (td.timestamps <= end_ns)
            ts_w = td.timestamps[mask]
            if len(ts_w) >= 2:
                dt = np.diff(ts_w.astype(float)) / NS
                t_mids = ((ts_w[:-1] - T_event_ns).astype(float) / NS).tolist()
                fig.add_trace(go.Bar(
                    x=t_mids, y=dt.tolist(),
                    marker_color="purple", showlegend=False,
                    width=[float((ts_w[i+1] - ts_w[i]) / NS) for i in range(len(ts_w)-1)],
                ), row=row, col=col)

        elif feat_col == "ofi_autocorr":
            # OFI direction in [T_event+300s, T_event+660s]
            l4_lo = T_event_ns + int(L4_OFFSET_SEC * NS)
            l4_hi = T_event_ns + int(L4_END_SEC * NS)
            mask_l4 = (td.timestamps >= l4_lo) & (td.timestamps < l4_hi)
            ts_l4 = td.timestamps[mask_l4]
            pr_l4 = td.prices[mask_l4]
            if len(pr_l4) >= 2:
                sides_l4 = _tick_test_sides(pr_l4)
                t_secs = ((ts_l4 - T_event_ns).astype(float) / NS).tolist()
                colors = ["green" if s > 0 else "red" for s in sides_l4]
                fig.add_trace(go.Bar(
                    x=t_secs, y=sides_l4.tolist(),
                    marker_color=colors, showlegend=False,
                ), row=row, col=col)

        elif feat_col == "sell_ratio_cv":
            # sell_ratio_at_entry scatter from trade records
            event_trades = df.loc[
                (df["ticker"] == ticker) & (df["date"] == date), "entry_t_sec"
            ] if "entry_t_sec" in df.columns else pd.Series([], dtype=float)
            # sell_ratio scatter is not on the df -- mark N/A
            fig.add_trace(go.Scatter(
                x=[0], y=[0], mode="text",
                text=["(sell ratio CV — no time series)"],
                showlegend=False,
            ), row=row, col=col)

        elif feat_col == "spread_slope":
            # Spread pct time series
            if qd is not None:
                q_mask_w = (qd.timestamps >= T_event_ns) & (qd.timestamps <= end_ns)
                q_ts_w = qd.timestamps[q_mask_w]
                q_bid_w = qd.bid_prices[q_mask_w]
                q_ask_w = qd.ask_prices[q_mask_w]
                valid_q = (q_bid_w > 0) & (q_ask_w > 0)
                if valid_q.sum() >= 2:
                    mid_q = (q_bid_w[valid_q] + q_ask_w[valid_q]) / 2.0
                    sp_pct = (q_ask_w[valid_q] - q_bid_w[valid_q]) / mid_q * 100.0
                    t_secs = ((q_ts_w[valid_q] - T_event_ns).astype(float) / NS).tolist()
                    fig.add_trace(go.Scatter(
                        x=t_secs, y=sp_pct.tolist(), mode="lines",
                        line=dict(color="orange", width=1), showlegend=False,
                    ), row=row, col=col)

    except Exception as ex:
        logger.debug(f"Signal trace failed for {feat_col} {ticker} {date}: {ex}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase L -- Momentum Exhaustion & Burstiness Research")
    parser.add_argument("--max-events", type=int, default=None,
                        help="Limit to N events for smoke testing")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from latest checkpoint")
    parser.add_argument("--workers", type=int, default=6,
                        help="Parallel workers (default: 6)")
    parser.add_argument("--no-charts", action="store_true",
                        help="Skip chart generation")
    return parser.parse_args()


def main() -> None:
    global logger
    args = parse_args()
    logger = setup_logging(PHASE_NAME)
    t0 = time.time()

    # ---- L0: Load event PnL ----
    logger.info(f"Loading event PnL from {EVENT_PNL_PATH}")
    with open(EVENT_PNL_PATH) as f:
        raw_pnl = json.load(f)
    event_pnl: dict[tuple[str, str], dict] = {
        (e["ticker"], e["date"]): e for e in raw_pnl
    }
    logger.info(f"Loaded {len(event_pnl)} event PnL records")

    # ---- L0: Load backtest trades ----
    logger.info(f"Loading backtest trades from {TRADES_PATH}")
    with open(TRADES_PATH) as f:
        all_trades = json.load(f)
    logger.info(f"Loaded {len(all_trades)} trade records")

    # Group by event: keep first T_event_t_sec per (ticker, date)
    event_T: dict[tuple[str, str], float] = {}
    trades_by_event: dict[tuple[str, str], list] = defaultdict(list)
    for tr in all_trades:
        key = (tr["ticker"], tr["date"])
        if key not in event_T:
            event_T[key] = float(tr["T_event_t_sec"])
        trades_by_event[key].append(tr)

    # ---- Test split assertion ----
    all_dates = [date for _, date in event_T.keys()]
    assert_test_split(all_dates)

    # ---- L5: sell ratio CV (main process) ----
    logger.info("Computing L5 (sell ratio CV) in main process...")
    sell_ratio_cv: dict[tuple[str, str], float] = {}
    for key, trs in trades_by_event.items():
        ratios = [float(t["sell_ratio_at_entry"]) for t in trs
                  if t.get("sell_ratio_at_entry") is not None]
        if len(ratios) >= 5:
            arr = np.array(ratios)
            mean_sr = float(arr.mean())
            std_sr = float(arr.std())
            sell_ratio_cv[key] = std_sr / mean_sr if mean_sr > 1e-9 else float("nan")
        else:
            sell_ratio_cv[key] = float("nan")
    logger.info(f"L5 computed for {len(sell_ratio_cv)} events")

    # ---- Build event list ----
    # Only events that have PnL targets
    event_list = [
        (ticker, date, T_event_t_sec)
        for (ticker, date), T_event_t_sec in event_T.items()
        if (ticker, date) in event_pnl
    ]
    event_list.sort(key=lambda x: (x[0], x[1]))
    total_events = len(event_list)
    logger.info(f"Total events to process: {total_events}")

    if args.max_events:
        event_list = event_list[: args.max_events]
        logger.info(f"Limited to {args.max_events} events (smoke test)")

    # ---- Checkpoint resume ----
    completed: dict[tuple[str, str], dict] = {}
    start_idx = 0
    if args.resume:
        ckpt = load_checkpoint(PHASE_NAME)
        if ckpt:
            start_idx, state = ckpt
            completed = state.get("results", {})
            logger.info(f"Resumed with {len(completed)} events already done")

    completed_keys = set(completed.keys())
    remaining = [
        ev for ev in event_list
        if (ev[0], ev[1]) not in completed_keys
    ]
    logger.info(f"Events remaining to process: {len(remaining)}")

    # ---- Parallel feature computation ----
    t_par = time.time()
    n_errors = 0
    n_null = 0
    done = 0

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_event, ev): ev for ev in remaining}

        for future in as_completed(futures):
            ev = futures[future]
            key = (ev[0], ev[1])
            try:
                result = future.result()
            except Exception as e:
                logger.error(f"Worker exception {key}: {e}", exc_info=True)
                result = {
                    "status": "error", "ticker": ev[0], "date": ev[1], "error": str(e),
                    **{c: float("nan") for c in FEATURE_COLS if c != "sell_ratio_cv"},
                    "burstiness_fano": float("nan"),
                }

            if result["status"] == "error":
                n_errors += 1
                logger.error(
                    f"Error {key}: {result.get('error','')}\n"
                    f"{result.get('traceback','')[:500]}"
                )
            elif result["status"] == "null":
                n_null += 1
                logger.debug(f"Null result {key}: {result.get('reason','')}")

            completed[key] = result
            done += 1

            if done % CHECKPOINT_INTERVAL == 0:
                save_checkpoint(PHASE_NAME, done, {"results": completed})
                elapsed = time.time() - t_par
                rate = done / elapsed if elapsed > 0 else 0
                eta = (len(remaining) - done) / rate if rate > 0 else float("inf")
                logger.info(
                    f"Progress: {done}/{len(remaining)} | "
                    f"errors={n_errors} | rate={rate:.1f} ev/s | eta={eta/60:.1f}min"
                )

    logger.info(
        f"Parallel phase complete: {done} processed, {n_errors} errors, "
        f"{n_null} null in {time.time()-t_par:.1f}s"
    )

    # ---- Merge L5 and build rows ----
    rows = []
    for (ticker, date), result in completed.items():
        key = (ticker, date)
        if key not in event_pnl:
            continue
        pnl_rec = event_pnl[key]
        row = {
            "ticker": ticker,
            "date": date,
            "T_event_t_sec": event_T.get(key, float("nan")),
            "total_pnl_usd": float(pnl_rec.get("total_pnl_usd", float("nan"))),
            "n_trades_backtest": int(pnl_rec.get("n_trades", 0)),
            # tick features
            "cvd_slope":     result.get("cvd_slope", float("nan")),
            "cvd_div":       result.get("cvd_div", float("nan")),
            "burstiness_cv": result.get("burstiness_cv", float("nan")),
            "burstiness_fano": result.get("burstiness_fano", float("nan")),
            "ofi_autocorr":  result.get("ofi_autocorr", float("nan")),
            "spread_slope":  result.get("spread_slope", float("nan")),
            # L5
            "sell_ratio_cv": sell_ratio_cv.get(key, float("nan")),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    logger.info(f"Feature dataframe: {len(df)} rows, {len(df.columns)} columns")

    # ---- Escalation check ----
    logger.info("=== ESCALATION CHECK ===")
    tick_features = ["cvd_slope", "cvd_div", "burstiness_cv", "ofi_autocorr", "spread_slope"]
    null_report: dict[str, dict] = {}
    escalation_fired = False

    for col in tick_features + ["sell_ratio_cv"]:
        n_total = len(df)
        n_null_col = int(df[col].isna().sum())
        null_rate = n_null_col / n_total if n_total > 0 else 1.0
        null_report[col] = {"n_total": n_total, "n_null": n_null_col, "null_rate": null_rate}
        status = "PASS" if null_rate <= 0.20 else "FAIL"
        logger.info(f"  {col}: {n_null_col}/{n_total} null ({null_rate*100:.1f}%) -- {status}")
        if status == "FAIL" and col in tick_features:
            escalation_fired = True

    # Write null report before potential hard stop
    null_report_path = RESULTS_DIR / "null_report.json"
    write_json_atomic(null_report, null_report_path)
    logger.info(f"Null report written: {null_report_path}")

    if escalation_fired:
        logger.error(
            "HARD STOP: One or more tick-data features exceed 20%% null rate. "
            "Review null_report.json before proceeding."
        )
        cleanup_checkpoints(PHASE_NAME)
        sys.exit(1)

    logger.info("All escalation checks PASS -- proceeding to correlation analysis")

    # ---- Write parquet ----
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    parquet_path = RESULTS_DIR / "event_features_l.parquet"
    df.to_parquet(str(parquet_path), index=False)
    logger.info(f"Features written: {parquet_path}")

    # ---- Correlation analysis ----
    logger.info("=== CORRELATION ANALYSIS ===")
    corr_results: dict[str, dict] = {}
    all_feature_cols = FEATURE_COLS + ["burstiness_fano"]

    for col in all_feature_cols:
        sub = df[["total_pnl_usd", col]].dropna()
        n = len(sub)
        if n < 10:
            corr_results[col] = {"rho": float("nan"), "p": float("nan"), "n": n}
            continue
        rho, p = scipy.stats.spearmanr(sub["total_pnl_usd"].values, sub[col].values)
        corr_results[col] = {"rho": float(rho), "p": float(p), "n": int(n)}
        logger.info(f"  {col}: rho={rho:.4f} p={p:.3e} n={n}")

    # ---- Bootstrap CI ----
    logger.info(f"Bootstrap CI ({N_BOOTSTRAP} resamples)...")
    rng = np.random.default_rng(42)
    ci_results: dict[str, dict] = {}

    for col in FEATURE_COLS:
        sub = df[["total_pnl_usd", col]].dropna()
        n = len(sub)
        if n < 10:
            ci_results[col] = {"ci_lo": float("nan"), "ci_hi": float("nan"), "n": n}
            continue
        pnl_arr = sub["total_pnl_usd"].values
        feat_arr = sub[col].values
        boot_rhos = []
        for _ in range(N_BOOTSTRAP):
            idx = rng.integers(0, n, size=n)
            rho_b, _ = scipy.stats.spearmanr(pnl_arr[idx], feat_arr[idx])
            boot_rhos.append(float(rho_b))
        boot_arr = np.array(boot_rhos)
        ci_results[col] = {
            "ci_lo": float(np.nanpercentile(boot_arr, 2.5)),
            "ci_hi": float(np.nanpercentile(boot_arr, 97.5)),
            "n": n,
        }

    # ---- Write correlation summary ----
    corr_summary = {
        "correlations": corr_results,
        "bootstrap_ci": ci_results,
        "n_events": int(len(df)),
        "null_report": null_report,
    }
    corr_path = RESULTS_DIR / "feature_correlations.json"
    write_json_atomic(corr_summary, corr_path)
    logger.info(f"Correlation summary written: {corr_path}")

    # ---- Charts ----
    if not args.no_charts:
        CHARTS_DIR.mkdir(parents=True, exist_ok=True)
        logger.info("Generating charts...")

        # L8a-L8f: scatter plots
        for feat_idx, col in enumerate(FEATURE_COLS, start=1):
            x_vals = df[col].values.tolist()
            y_vals = df["total_pnl_usd"].values.tolist()
            label = FEATURE_LABELS.get(col, col)
            chart_path = CHARTS_DIR / f"{feat_idx:02d}_{col}_scatter.html"
            _make_scatter(
                x_vals, y_vals,
                xlabel=label,
                ylabel="Event Total PnL (USD)",
                title=f"{label} vs Event PnL",
                out_path=chart_path,
            )
            logger.info(f"Scatter chart: {chart_path}")

        # L8g: correlation bar with bootstrap CI
        feature_names = [FEATURE_LABELS.get(c, c).split("(")[0].strip() for c in FEATURE_COLS]
        corrs_vals = [corr_results.get(c, {}).get("rho", float("nan")) for c in FEATURE_COLS]
        ci_lo_vals = [ci_results.get(c, {}).get("ci_lo", float("nan")) for c in FEATURE_COLS]
        ci_hi_vals = [ci_results.get(c, {}).get("ci_hi", float("nan")) for c in FEATURE_COLS]
        _make_corr_bar(
            feature_names, corrs_vals, ci_lo_vals, ci_hi_vals,
            out_path=CHARTS_DIR / "07_feature_correlations_bar.html",
        )
        logger.info("Correlation bar chart written")

        # L8h: pairwise correlation matrix
        _make_corr_heatmap(
            df, FEATURE_COLS,
            out_path=CHARTS_DIR / "08_feature_correlation_matrix.html",
        )
        logger.info("Correlation heatmap written")

        # L8i: quartile violin
        _make_quartile_violin(
            df, FEATURE_COLS, "total_pnl_usd",
            out_path=CHARTS_DIR / "09_quartile_violin.html",
        )
        logger.info("Quartile violin chart written")

        # L8j: candlestick charts -- select 9 events
        all_feats_present = [col for col in FEATURE_COLS]
        df_valid = df.dropna(subset=all_feats_present)
        df_sorted = df_valid.sort_values("total_pnl_usd").reset_index(drop=True)

        if len(df_sorted) >= 9:
            n_ev = len(df_sorted)
            top3 = df_sorted.tail(3)[["ticker", "date"]].to_dict("records")
            med_idx = n_ev // 2
            med3 = df_sorted.iloc[med_idx-1: med_idx+2][["ticker", "date"]].to_dict("records")
            bot3 = df_sorted.head(3)[["ticker", "date"]].to_dict("records")
            selected_events = bot3 + med3 + top3  # bottom, median, top

            # Reverse the layout: top group first in display
            selected_events_display = top3 + med3 + bot3

            _make_candlestick_charts(
                selected_events_display, df,
                out_dir=CHARTS_DIR,
            )
            logger.info("Candlestick charts written")
        else:
            logger.warning(f"Only {len(df_sorted)} events with all features non-null; skipping candlestick charts")

    # ---- Cleanup ----
    cleanup_checkpoints(PHASE_NAME)

    # ---- Summary ----
    elapsed = time.time() - t0
    logger.info("=" * 60)
    logger.info("PHASE L COMPLETE")
    logger.info(f"Total runtime: {elapsed:.1f}s ({elapsed/3600:.2f}h)")
    logger.info(f"Events processed: {len(df)}")
    logger.info(f"Errors: {n_errors}")
    logger.info("")
    logger.info("FEATURE CORRELATIONS vs total_pnl_usd:")
    for col in FEATURE_COLS:
        r = corr_results.get(col, {})
        rho = r.get("rho", float("nan"))
        p = r.get("p", float("nan"))
        n = r.get("n", 0)
        ci = ci_results.get(col, {})
        ci_lo = ci.get("ci_lo", float("nan"))
        ci_hi = ci.get("ci_hi", float("nan"))
        sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
        logger.info(
            f"  {col:20s}: rho={rho:+.4f} {sig:3s} p={p:.2e} "
            f"95%CI=[{ci_lo:+.4f},{ci_hi:+.4f}] n={n}"
        )
    logger.info("")
    logger.info("OUTPUT FILES:")
    logger.info(f"  {RESULTS_DIR / 'event_features_l.parquet'}")
    logger.info(f"  {RESULTS_DIR / 'feature_correlations.json'}")
    logger.info(f"  {RESULTS_DIR / 'null_report.json'}")
    logger.info(f"  {CHARTS_DIR}/ (15 charts)")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
