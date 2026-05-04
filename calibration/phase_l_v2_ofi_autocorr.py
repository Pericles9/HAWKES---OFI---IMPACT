#!/usr/bin/env python3
"""
Phase L v2 -- Mid-Structure OFI Autocorrelation (EPG PASS Windows)
===================================================================
Recomputes ofi_autocorr at the correct mid-structure timescale (5s and 10s bins)
across all EPG PASS windows per event, replacing the Phase L tick-level metric.

Algorithm:
  1. Load event_level_summary.json and backtest_val_trades.json.
  2. Per event: replay ParticipationGate using known T_event_t_sec to reconstruct
     PASS windows (no Hawkes re-fit required -- T_event already known).
  3. Bin signed volume (side * size, tick-test) into 5s and 10s buckets within
     each PASS window. Require >=6 bins per window.
  4. Compute Pearson lag-1 autocorrelation per window; weighted mean to event level.
  5. Correlation analysis, diagnostic charts, candlestick charts.

Writes to: results/phase_l_v2/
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
from typing import Optional

import numpy as np
import pandas as pd
import scipy.stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loaders.trades import load_trades
from data.schemas.mom_db import NS_PER_SECOND

# Silence ConstantInputWarning from scipy
import warnings
warnings.filterwarnings("ignore", category=scipy.stats.ConstantInputWarning)

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = _ROOT / "results" / "phase_l_v2"
CHARTS_DIR = RESULTS_DIR / "charts"
LOG_DIR = _ROOT / "logs"
CHECKPOINT_DIR = _ROOT / "checkpoints"

TRADES_PATH = _ROOT / "results" / "phase_e_v6" / "backtest_val_trades.json"
EVENT_PNL_PATH = _ROOT / "results" / "phase_h" / "h4_full_val" / "event_level_summary.json"
PHASE_L_PARQUET = _ROOT / "results" / "phase_l" / "event_features_l.parquet"
HOLDOUT_PATH = _ROOT / "config" / "holdout_boundary.json"
EPG_PARAMS_PATH = _ROOT / "config" / "epg_params.json"

PHASE_NAME = "phase_l_v2_ofi_autocorr"

# EPG params (will be overridden from config at runtime)
EPG_HALF_LIFE_SEC = 300.0
EPG_PEAK_P = 0.65
EPG_WARMUP_SEC = 300.0

# Autocorrelation params
BIN_5S = 5.0
BIN_10S = 10.0
MIN_BINS_PER_WINDOW = 6   # minimum bins for a valid autocorrelation
MIN_PASS_WINDOWS = 1      # minimum PASS windows for non-null result

N_BOOTSTRAP = 1000
CHECKPOINT_INTERVAL = 50
BAR_SEC = 15.0            # candlestick bar width (seconds)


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
# EPG replay
# ---------------------------------------------------------------------------

def _replay_epg_states(
    t_sec: np.ndarray,
    prices: np.ndarray,
    sizes: np.ndarray,
    T_event_t_sec: float,
    half_life: float = EPG_HALF_LIFE_SEC,
    peak_p: float = EPG_PEAK_P,
    warmup_sec: float = EPG_WARMUP_SEC,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Replay ParticipationGate for trades at/after T_event.

    Returns (trade_t_sec, gate_state_int) for trades after T_event where:
      0 = WARMUP, 1 = PASS, 2 = FAIL
    """
    import math as _math
    LN2 = _math.log(2)
    decay_rate = LN2 / half_life

    # Filter to trades at/after T_event
    mask = t_sec >= T_event_t_sec
    t_post = t_sec[mask]
    pr_post = prices[mask]
    sz_post = sizes[mask]

    n = len(t_post)
    state_out = np.zeros(n, dtype=np.int8)   # 0=WARMUP, 1=PASS, 2=FAIL
    t_out = t_post.copy()

    lambda_v = 0.0
    lambda_v_peak = 0.0
    last_t = float(T_event_t_sec)

    for i in range(n):
        t = float(t_post[i])
        dv = float(pr_post[i]) * float(sz_post[i])
        dt = max(t - last_t, 0.0)

        decay = _math.exp(-decay_rate * dt)
        lambda_v = lambda_v * decay + dv * decay_rate
        last_t = t

        if lambda_v > lambda_v_peak:
            lambda_v_peak = lambda_v

        time_since_tevent = t - T_event_t_sec
        if time_since_tevent < warmup_sec:
            state_out[i] = 0   # WARMUP
        elif lambda_v >= peak_p * lambda_v_peak:
            state_out[i] = 1   # PASS
        else:
            state_out[i] = 2   # FAIL

    return t_out, state_out


def _extract_pass_windows(
    t_sec: np.ndarray,
    states: np.ndarray,
) -> list[tuple[float, float]]:
    """
    Extract contiguous PASS windows from per-trade gate states.
    Returns list of (start_t_sec, end_t_sec) inclusive.
    """
    windows = []
    in_pass = False
    w_start = 0.0

    for i in range(len(states)):
        if states[i] == 1 and not in_pass:
            w_start = float(t_sec[i])
            in_pass = True
        elif states[i] != 1 and in_pass:
            windows.append((w_start, float(t_sec[i - 1])))
            in_pass = False

    if in_pass:
        windows.append((w_start, float(t_sec[-1])))

    return windows


def _compute_binned_autocorr(
    t_sec: np.ndarray,
    prices: np.ndarray,
    sizes: np.ndarray,
    T_event_t_sec: float,
    pass_windows: list[tuple[float, float]],
    bin_sec: float,
) -> tuple[float, float, int]:
    """
    Compute weighted-average Pearson lag-1 autocorrelation of signed volume
    binned at bin_sec intervals across all PASS windows.

    Returns (weighted_ac, ac_std, n_windows_used).
    """
    sides = _tick_test_sides(prices)

    window_acs = []
    window_bin_counts = []

    for w_start, w_end in pass_windows:
        # Trades in this PASS window
        mask = (t_sec >= w_start) & (t_sec <= w_end)
        ts_w = t_sec[mask]
        sides_w = sides[mask]
        sizes_w = sizes[mask].astype(np.float64)

        if len(ts_w) == 0:
            continue

        # Assign bin indices (relative to T_event_t_sec)
        bin_idx = np.floor((ts_w - T_event_t_sec) / bin_sec).astype(np.int64)

        b_min = int(bin_idx.min())
        b_max = int(bin_idx.max())
        n_bins_span = b_max - b_min + 1

        if n_bins_span < MIN_BINS_PER_WINDOW:
            continue

        # Fill all bins in [b_min, b_max] with 0 by default
        bin_sums = np.zeros(n_bins_span, dtype=np.float64)
        for idx_i in range(len(ts_w)):
            k = int(bin_idx[idx_i]) - b_min
            bin_sums[k] += sides_w[idx_i] * sizes_w[idx_i]

        # Pearson lag-1 autocorrelation
        x = bin_sums[:-1]
        y = bin_sums[1:]
        if len(x) < 2:
            continue

        # Guard against constant inputs
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            continue

        rho = float(np.corrcoef(x, y)[0, 1])
        if math.isnan(rho):
            continue

        window_acs.append(rho)
        window_bin_counts.append(n_bins_span)

    if not window_acs:
        return float("nan"), float("nan"), 0

    weights = np.array(window_bin_counts, dtype=np.float64)
    weighted_ac = float(np.average(window_acs, weights=weights))
    ac_std = float(np.std(window_acs)) if len(window_acs) > 1 else float("nan")

    return weighted_ac, ac_std, len(window_acs)


# ---------------------------------------------------------------------------
# Worker function (runs in separate process)
# ---------------------------------------------------------------------------

def process_event(args: tuple) -> dict:
    """
    Compute Phase L v2 features for a single event.
    Returns dict with ofi_autocorr_5s, ofi_autocorr_10s, pass_window_ac_std,
    n_pass_windows, total_pass_seconds.
    """
    ticker, date, T_event_t_sec = args

    result = {
        "ticker": ticker,
        "date": date,
        "T_event_t_sec": T_event_t_sec,
        "ofi_autocorr_5s": float("nan"),
        "ofi_autocorr_10s": float("nan"),
        "pass_window_ac_std": float("nan"),
        "n_pass_windows": 0,
        "total_pass_seconds": 0.0,
        "n_pass_trades": 0,
        "status": "ok",
        "error": None,
    }

    try:
        td = load_trades(ticker, date, 0.0)

        if len(td.t_sec) < 2:
            result["status"] = "skip_no_trades"
            return result

        # Replay EPG
        t_out, states_out = _replay_epg_states(
            t_sec=td.t_sec,
            prices=td.prices,
            sizes=td.sizes.astype(np.float64),
            T_event_t_sec=T_event_t_sec,
        )

        pass_windows = _extract_pass_windows(t_out, states_out)

        if not pass_windows:
            result["n_pass_windows"] = 0
            result["status"] = "ok_no_pass"
            return result

        # Summary stats
        total_pass_sec = sum(w_end - w_start for w_start, w_end in pass_windows)
        n_pass_trades = int(np.sum(states_out == 1))

        result["n_pass_windows"] = len(pass_windows)
        result["total_pass_seconds"] = float(total_pass_sec)
        result["n_pass_trades"] = n_pass_trades

        # 5s autocorrelation
        ac_5s, ac_std_5s, n_used_5s = _compute_binned_autocorr(
            td.t_sec, td.prices, td.sizes, T_event_t_sec, pass_windows, BIN_5S
        )
        result["ofi_autocorr_5s"] = ac_5s
        result["pass_window_ac_std"] = ac_std_5s
        result["n_windows_used_5s"] = n_used_5s

        # 10s autocorrelation (secondary)
        ac_10s, _, _ = _compute_binned_autocorr(
            td.t_sec, td.prices, td.sizes, T_event_t_sec, pass_windows, BIN_10S
        )
        result["ofi_autocorr_10s"] = ac_10s

        # Save pass_windows for diagnostic chart (serializable list)
        result["pass_windows"] = [(float(a), float(b)) for a, b in pass_windows]

    except Exception as e:
        result["status"] = "error"
        result["error"] = str(e)
        result["traceback"] = traceback.format_exc()

    return result


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def _build_ohlcv_bars(
    t_sec: np.ndarray,
    prices: np.ndarray,
    sizes: np.ndarray,
    T_event_t_sec: float,
    bar_sec: float = BAR_SEC,
    window_sec: float = 900.0,
) -> tuple[list, list, list, list, list, list]:
    """Build OHLCV bars (relative seconds from T_event) up to window_sec."""
    t_rel = t_sec - T_event_t_sec
    mask = (t_rel >= 0) & (t_rel <= window_sec)
    t_r = t_rel[mask]
    pr = prices[mask]
    sz = sizes[mask]

    if len(t_r) == 0:
        return [], [], [], [], [], []

    bar_times, opens, highs, lows, closes, vols = [], [], [], [], [], []
    max_bar = int(t_r[-1] / bar_sec) + 1

    for b in range(max_bar):
        t0 = b * bar_sec
        t1 = t0 + bar_sec
        m = (t_r >= t0) & (t_r < t1)
        if not np.any(m):
            continue
        p_b = pr[m]
        s_b = sz[m]
        bar_times.append(t0 + bar_sec / 2)
        opens.append(float(p_b[0]))
        highs.append(float(p_b.max()))
        lows.append(float(p_b.min()))
        closes.append(float(p_b[-1]))
        vols.append(float(s_b.sum()))

    return bar_times, opens, highs, lows, closes, vols


def _make_scatter(
    df: pd.DataFrame, feature_col: str, pnl_col: str = "total_pnl_usd",
    title: str = "", xlabel: str = "", output_path: Optional[Path] = None,
) -> None:
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        valid = df[[feature_col, pnl_col]].dropna()
        x = valid[feature_col].values
        y = valid[pnl_col].values

        rho, pval = scipy.stats.spearmanr(x, y)
        rho_s = float(np.asarray(rho).flat[0])
        pval_s = float(np.asarray(pval).flat[0])

        sig = ""
        if pval_s < 0.001:
            sig = " (***)"
        elif pval_s < 0.01:
            sig = " (**)"
        elif pval_s < 0.05:
            sig = " (*)"

        fig = go.Figure(go.Scatter(
            x=x, y=y, mode="markers",
            marker=dict(size=4, opacity=0.5, color="steelblue"),
        ))
        fig.update_layout(
            title=f"{title}<br>Spearman rho={rho_s:.4f}, p={pval_s:.3e}{sig}, n={len(x)}",
            xaxis_title=xlabel,
            yaxis_title="Event PnL (USD)",
            height=500, width=700,
        )
        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.write_html(str(output_path))
    except Exception as e:
        logger.warning(f"Scatter chart failed for {feature_col}: {e}")


def _make_corr_bar(
    corr_data: list[dict], output_path: Path
) -> None:
    try:
        import plotly.graph_objects as go

        features = [d["feature"] for d in corr_data]
        rhos = [d["rho"] for d in corr_data]
        pvals = [d["p_value"] for d in corr_data]
        ci_lo = [d["ci_lo"] for d in corr_data]
        ci_hi = [d["ci_hi"] for d in corr_data]

        colors = []
        for p in pvals:
            if p < 0.001:
                colors.append("darkgreen")
            elif p < 0.01:
                colors.append("green")
            elif p < 0.05:
                colors.append("lightgreen")
            else:
                colors.append("lightgrey")

        err_lo = [rho - lo for rho, lo in zip(rhos, ci_lo)]
        err_hi = [hi - rho for rho, hi in zip(rhos, ci_hi)]

        fig = go.Figure(go.Bar(
            x=features, y=rhos,
            error_y=dict(
                type="data",
                symmetric=False,
                array=err_hi,
                arrayminus=err_lo,
            ),
            marker_color=colors,
        ))
        fig.update_layout(
            title="Phase L v2 Feature Correlations vs Event PnL (Spearman rho)",
            yaxis_title="Spearman rho",
            xaxis_title="Feature",
            height=500, width=900,
        )
        fig.add_hline(y=0, line_dash="dash", line_color="black")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(output_path))
    except Exception as e:
        logger.warning(f"Correlation bar chart failed: {e}")


def _make_pass_diagnostic(
    sample_events: list[dict],
    output_path: Path,
) -> None:
    """
    LV2-5 diagnostic chart: mid-price + EPG gate state for 6 sample events.
    Gate state: WARMUP=0.5, PASS=1.0, FAIL=0.0.
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        n = min(len(sample_events), 6)
        if n == 0:
            logger.warning("No sample events for diagnostic chart")
            return

        fig = make_subplots(
            rows=n, cols=1,
            subplot_titles=[
                f"{e['ticker']} {e['date']} (ac_5s={e['ofi_autocorr_5s']:.3f}, "
                f"n_pass={e['n_pass_windows']})"
                for e in sample_events[:n]
            ],
            vertical_spacing=0.06,
        )

        for row, ev in enumerate(sample_events[:n], start=1):
            ticker = ev["ticker"]
            date = ev["date"]
            T_event_t_sec = ev["T_event_t_sec"]

            try:
                td = load_trades(ticker, date, 0.0)
                bt, bo, bh, bl, bc, bv = _build_ohlcv_bars(
                    td.t_sec, td.prices, td.sizes, T_event_t_sec,
                    bar_sec=30.0, window_sec=1800.0,
                )

                if bt:
                    fig.add_trace(go.Scatter(
                        x=bt, y=bc, mode="lines",
                        name=f"{ticker} {date}",
                        line=dict(color="royalblue", width=1),
                        showlegend=False,
                    ), row=row, col=1)

                # Gate state trace (secondary y via annotation workaround)
                t_out, states_out = _replay_epg_states(
                    td.t_sec, td.prices, td.sizes.astype(np.float64),
                    T_event_t_sec,
                )
                t_rel = t_out - T_event_t_sec

                state_vals = []
                for s in states_out:
                    if s == 0:
                        state_vals.append(0.5)
                    elif s == 1:
                        state_vals.append(1.0)
                    else:
                        state_vals.append(0.0)

                state_vals_arr = np.array(state_vals)
                # Normalize state to price range for overlay
                if bt:
                    p_min = min(bl)
                    p_max = max(bh)
                    p_range = p_max - p_min if p_max > p_min else 1.0
                    state_scaled = p_min + state_vals_arr * p_range * 0.3
                    fig.add_trace(go.Scatter(
                        x=t_rel.tolist(),
                        y=state_scaled.tolist(),
                        mode="lines",
                        name="Gate state",
                        line=dict(color="orange", width=1, dash="dot"),
                        showlegend=(row == 1),
                    ), row=row, col=1)

            except Exception as inner_e:
                logger.warning(f"Diagnostic chart failed for {ticker} {date}: {inner_e}")

        fig.update_layout(
            title="Phase L v2 -- EPG Gate State Diagnostic (6 sample events)",
            height=300 * n,
            width=1100,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(output_path))
        logger.info(f"Diagnostic chart written: {output_path}")
    except Exception as e:
        logger.warning(f"Pass diagnostic chart failed: {e}")


def _make_candlestick_chart(
    df: pd.DataFrame,
    feature_col: str,
    feature_label: str,
    chart_idx: int,
    output_path: Path,
) -> None:
    """
    Candlestick chart with EPG PASS shading for top/median/bottom event PnL.
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        valid = df[[feature_col, "total_pnl_usd", "ticker", "date",
                    "T_event_t_sec", "n_pass_windows", "pass_windows_json"]].dropna(
            subset=[feature_col, "total_pnl_usd"])
        valid = valid.sort_values("total_pnl_usd")

        n = len(valid)
        if n < 3:
            return

        # Pick top, median, bottom by PnL
        idx_bottom = 0
        idx_median = n // 2
        idx_top = n - 1
        picks = [
            ("Bottom PnL", valid.iloc[idx_bottom]),
            ("Median PnL", valid.iloc[idx_median]),
            ("Top PnL", valid.iloc[idx_top]),
        ]

        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=[
                f"{label}: {row['ticker']} {row['date']} | "
                f"PnL=${row['total_pnl_usd']:.0f} | {feature_label}={row[feature_col]:.3f}"
                for label, row in picks
            ],
            vertical_spacing=0.08,
        )

        for panel, (label, row) in enumerate(picks, start=1):
            ticker = row["ticker"]
            date = row["date"]
            T_event_t_sec = float(row["T_event_t_sec"])

            try:
                td = load_trades(ticker, date, 0.0)
                bt, bo, bh, bl, bc, bv = _build_ohlcv_bars(
                    td.t_sec, td.prices, td.sizes, T_event_t_sec,
                    bar_sec=BAR_SEC, window_sec=1200.0,
                )

                if not bt:
                    continue

                fig.add_trace(go.Candlestick(
                    x=bt, open=bo, high=bh, low=bl, close=bc,
                    name=f"{ticker} {date}",
                    increasing_line_color="green",
                    decreasing_line_color="red",
                    showlegend=False,
                ), row=panel, col=1)

                # Add EPG PASS window shading
                try:
                    pass_windows_raw = row["pass_windows_json"]
                    if pass_windows_raw and isinstance(pass_windows_raw, str):
                        pass_windows = json.loads(pass_windows_raw)
                    elif pass_windows_raw and isinstance(pass_windows_raw, list):
                        pass_windows = pass_windows_raw
                    else:
                        pass_windows = []

                    y_min = min(bl) * 0.999
                    y_max = max(bh) * 1.001

                    for w_start, w_end in pass_windows:
                        t_rel_start = w_start - T_event_t_sec
                        t_rel_end = w_end - T_event_t_sec
                        if t_rel_end < 0 or t_rel_start > 1200:
                            continue
                        fig.add_shape(
                            type="rect",
                            x0=t_rel_start, x1=t_rel_end,
                            y0=y_min, y1=y_max,
                            fillcolor="rgba(0,200,0,0.12)",
                            line=dict(width=0),
                            row=panel, col=1,
                        )
                except Exception:
                    pass

            except Exception as inner_e:
                logger.warning(f"Candlestick panel failed for {ticker} {date}: {inner_e}")

        fig.update_layout(
            title=f"Phase L v2 -- {feature_label} -- Candlestick (Top/Median/Bottom PnL)",
            height=900, width=1100,
            xaxis_rangeslider_visible=False,
            xaxis2_rangeslider_visible=False,
            xaxis3_rangeslider_visible=False,
        )
        fig.update_xaxes(title_text="Seconds from T_event")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(output_path))
    except Exception as e:
        logger.warning(f"Candlestick chart {chart_idx} failed: {e}")


# ---------------------------------------------------------------------------
# Correlation analysis
# ---------------------------------------------------------------------------

def bootstrap_spearman_ci(
    x: np.ndarray, y: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    rhos = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r = scipy.stats.spearmanr(x[idx], y[idx])
        rhos.append(float(np.asarray(r[0]).flat[0]))
    rhos.sort()
    lo = float(np.percentile(rhos, 2.5))
    hi = float(np.percentile(rhos, 97.5))
    return lo, hi


def compute_correlations(df: pd.DataFrame, feature_cols: list[str]) -> list[dict]:
    results = []
    pnl = df["total_pnl_usd"].values
    for col in feature_cols:
        valid = df[[col, "total_pnl_usd"]].dropna()
        if len(valid) < 30:
            results.append({
                "feature": col, "rho": float("nan"), "p_value": float("nan"),
                "ci_lo": float("nan"), "ci_hi": float("nan"), "n": len(valid),
                "sig": "",
            })
            continue
        x = valid[col].values
        y = valid["total_pnl_usd"].values
        r = scipy.stats.spearmanr(x, y)
        rho = float(np.asarray(r[0]).flat[0])
        pval = float(np.asarray(r[1]).flat[0])
        ci_lo, ci_hi = bootstrap_spearman_ci(x, y)
        sig = ""
        if pval < 0.001:
            sig = "***"
        elif pval < 0.01:
            sig = "**"
        elif pval < 0.05:
            sig = "*"
        results.append({
            "feature": col, "rho": rho, "p_value": pval,
            "ci_lo": ci_lo, "ci_hi": ci_hi, "n": len(valid), "sig": sig,
        })
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Phase L v2 OFI autocorrelation calibration")
    p.add_argument("--max-events", type=int, default=None,
                   help="Limit to N events (smoke test)")
    p.add_argument("--resume", action="store_true",
                   help="Resume from latest checkpoint")
    p.add_argument("--workers", type=int, default=6,
                   help="Parallel workers (default: 6)")
    return p.parse_args()


def main():
    args = parse_args()
    setup_logging(PHASE_NAME)

    # ── Load EPG config ──
    if EPG_PARAMS_PATH.exists():
        with open(EPG_PARAMS_PATH) as f:
            epg_cfg = json.load(f)
        global EPG_HALF_LIFE_SEC, EPG_PEAK_P, EPG_WARMUP_SEC
        EPG_HALF_LIFE_SEC = float(epg_cfg.get("half_life_seconds", 300.0))
        EPG_PEAK_P = float(epg_cfg.get("peak_threshold_p", 0.65))
        EPG_WARMUP_SEC = float(epg_cfg.get("warmup_seconds", 300.0))
        logger.info(f"EPG config: half_life={EPG_HALF_LIFE_SEC}s, p={EPG_PEAK_P}, warmup={EPG_WARMUP_SEC}s")
    else:
        logger.warning(f"EPG config not found at {EPG_PARAMS_PATH}, using defaults")

    # ── Load event PnL ──
    with open(EVENT_PNL_PATH) as f:
        event_pnl_list = json.load(f)
    # Map (ticker, date) -> total_pnl_usd
    event_pnl = {(e["ticker"], e["date"]): e["total_pnl_usd"] for e in event_pnl_list}
    logger.info(f"Loaded {len(event_pnl_list)} events from event_level_summary.json")

    # ── Load trade records ──
    logger.info(f"Loading trade records from {TRADES_PATH}")
    with open(TRADES_PATH) as f:
        all_trades = json.load(f)
    logger.info(f"Loaded {len(all_trades)} trade records")

    # ── Extract per-event T_event_t_sec ──
    # Group by (ticker, date) and take first trade's T_event_t_sec
    event_meta: dict[tuple, dict] = {}
    for t in all_trades:
        key = (t["ticker"], t["date"])
        if key not in event_meta:
            tev = t.get("T_event_t_sec")
            event_meta[key] = {
                "ticker": t["ticker"],
                "date": t["date"],
                "T_event_t_sec": tev,
            }

    # ── Align with event_pnl ──
    event_keys = list(event_pnl.keys())
    if args.max_events:
        event_keys = event_keys[:args.max_events]

    n_total = len(event_keys)
    logger.info(f"Processing {n_total} events")

    # ── LV2-0 Hard stops ──
    dates = [k[1] for k in event_keys]
    assert_test_split(dates)

    n_tevent_null = sum(
        1 for k in event_keys
        if event_meta.get(k, {}).get("T_event_t_sec") is None
    )
    tevent_null_rate = n_tevent_null / n_total if n_total > 0 else 0.0
    logger.info(f"T_event null rate: {n_tevent_null}/{n_total} = {tevent_null_rate:.1%}")
    if tevent_null_rate > 0.05:
        raise RuntimeError(
            f"HARD STOP LV2-0: T_event null rate {tevent_null_rate:.1%} > 5% threshold. "
            "Check trade record completeness."
        )

    # ── Build worker args ──
    worker_args = []
    for key in event_keys:
        meta = event_meta.get(key)
        if meta is None or meta["T_event_t_sec"] is None:
            continue
        worker_args.append((meta["ticker"], meta["date"], float(meta["T_event_t_sec"])))

    # ── Load checkpoint if resuming ──
    start_idx = 0
    results: dict[tuple, dict] = {}
    if args.resume:
        ckpt = load_checkpoint(PHASE_NAME)
        if ckpt:
            start_idx, state = ckpt
            results = state["results"]
            logger.info(f"Resumed: {len(results)} events already done")

    # ── Parallel processing ──
    t0 = time.time()
    completed = len(results)

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(process_event, wa): wa
            for i, wa in enumerate(worker_args)
            if i >= start_idx and (wa[0], wa[1]) not in results
        }

        for future in as_completed(futures):
            wa = futures[future]
            key = (wa[0], wa[1])
            try:
                res = future.result()
            except Exception as e:
                logger.error(f"Worker exception for {key}: {e}", exc_info=True)
                res = {
                    "ticker": wa[0], "date": wa[1],
                    "T_event_t_sec": wa[2],
                    "ofi_autocorr_5s": float("nan"),
                    "ofi_autocorr_10s": float("nan"),
                    "pass_window_ac_std": float("nan"),
                    "n_pass_windows": 0,
                    "total_pass_seconds": 0.0,
                    "status": "error",
                    "error": str(e),
                }

            results[key] = res
            completed += 1

            if res.get("status") == "error":
                logger.error(
                    f"Event {key} failed: {res.get('error')}\n{res.get('traceback', '')}"
                )
            else:
                logger.info(
                    f"[{completed}/{n_total}] {key[0]} {key[1]} | "
                    f"ac_5s={res.get('ofi_autocorr_5s', float('nan')):.4f} | "
                    f"n_pass={res.get('n_pass_windows', 0)} | "
                    f"pass_sec={res.get('total_pass_seconds', 0):.0f}s"
                )

            if completed % CHECKPOINT_INTERVAL == 0:
                save_checkpoint(PHASE_NAME, completed, {"results": dict(results)})

    elapsed = time.time() - t0
    logger.info(f"Parallel processing done: {completed} events in {elapsed:.1f}s "
                f"({completed / elapsed:.1f} events/sec)")

    # ── LV2-1 Hard stops on pass windows ──
    pass_seconds = [
        r.get("total_pass_seconds", 0.0)
        for r in results.values()
        if r.get("status") not in ("error", "skip_no_trades")
    ]
    zero_pass = sum(1 for r in results.values() if r.get("n_pass_windows", 0) == 0)
    pct_zero = zero_pass / len(results) if results else 0.0
    median_pass_sec = float(np.median(pass_seconds)) if pass_seconds else 0.0

    logger.info(f"Median total PASS seconds per event: {median_pass_sec:.1f}s")
    logger.info(f"Events with zero PASS windows: {zero_pass} ({pct_zero:.1%})")

    if median_pass_sec < 60:
        raise RuntimeError(
            f"HARD STOP LV2-1: Median PASS seconds {median_pass_sec:.1f}s < 60s. "
            "EPG reconstruction may be incorrect."
        )
    if pct_zero > 0.10:
        raise RuntimeError(
            f"HARD STOP LV2-1: {pct_zero:.1%} events have zero PASS windows (threshold 10%). "
            "Check EPG params."
        )

    # ── LV2-3 Hard stop on null rate ──
    n_null_ac = sum(
        1 for r in results.values()
        if math.isnan(float(r.get("ofi_autocorr_5s", float("nan")) or float("nan")))
    )
    null_rate_ac = n_null_ac / len(results) if results else 0.0
    logger.info(f"ofi_autocorr_5s null rate: {n_null_ac}/{len(results)} = {null_rate_ac:.1%}")
    if null_rate_ac > 0.20:
        raise RuntimeError(
            f"HARD STOP LV2-3: ofi_autocorr_5s null rate {null_rate_ac:.1%} > 20%. "
            "Check bin/window computation."
        )

    # ── Build result DataFrame ──
    rows = []
    for key, r in results.items():
        pnl = event_pnl.get(key, float("nan"))
        rows.append({
            "ticker": r["ticker"],
            "date": r["date"],
            "total_pnl_usd": pnl,
            "ofi_autocorr_5s": r.get("ofi_autocorr_5s", float("nan")),
            "ofi_autocorr_10s": r.get("ofi_autocorr_10s", float("nan")),
            "pass_window_ac_std": r.get("pass_window_ac_std", float("nan")),
            "n_pass_windows": r.get("n_pass_windows", 0),
            "total_pass_seconds": r.get("total_pass_seconds", 0.0),
            "n_pass_trades": r.get("n_pass_trades", 0),
            "T_event_t_sec": r.get("T_event_t_sec", float("nan")),
            "pass_windows_json": json.dumps(r.get("pass_windows", [])),
        })

    df_v2 = pd.DataFrame(rows)
    logger.info(f"Result DataFrame: {len(df_v2)} rows")

    # ── Write EPG pass windows parquet ──
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pw_path = RESULTS_DIR / "epg_pass_windows.parquet"
    pw_rows = []
    for key, r in results.items():
        for w_start, w_end in r.get("pass_windows", []):
            pw_rows.append({
                "ticker": r["ticker"],
                "date": r["date"],
                "window_start_t_sec": w_start,
                "window_end_t_sec": w_end,
                "duration_sec": w_end - w_start,
            })
    if pw_rows:
        pd.DataFrame(pw_rows).to_parquet(str(pw_path), index=False)
        logger.info(f"EPG pass windows written: {pw_path} ({len(pw_rows)} windows)")

    # ── Merge with Phase L features ──
    feature_cols_v2 = ["ofi_autocorr_5s", "ofi_autocorr_10s", "pass_window_ac_std"]

    if PHASE_L_PARQUET.exists():
        df_l = pd.read_parquet(str(PHASE_L_PARQUET))
        # Keep Phase L features except ofi_autocorr (replaced by v2)
        # Metadata columns that exist in both DataFrames -- exclude to avoid suffix conflicts
        _meta_cols = {"ofi_autocorr", "ticker", "date", "total_pnl_usd",
                      "T_event_t_sec", "n_trades_backtest"}
        keep_cols = [c for c in df_l.columns if c not in _meta_cols]
        df_merged = df_v2.merge(
            df_l[["ticker", "date"] + keep_cols],
            on=["ticker", "date"],
            how="left",
        )
        # Combined feature list for correlation analysis
        all_feature_cols = feature_cols_v2 + [c for c in keep_cols if c not in feature_cols_v2 + ["total_pnl_usd"]]
    else:
        df_merged = df_v2.copy()
        all_feature_cols = feature_cols_v2
        logger.warning("Phase L parquet not found; using v2 features only")

    # ── LV2-4: Correlation analysis ──
    logger.info("Computing correlations...")
    corr_results = compute_correlations(df_merged, all_feature_cols)

    # Pairwise among v2 features
    pairwise = []
    for i, c1 in enumerate(feature_cols_v2):
        for c2 in feature_cols_v2[i + 1:]:
            valid = df_merged[[c1, c2]].dropna()
            if len(valid) < 10:
                continue
            r = scipy.stats.spearmanr(valid[c1].values, valid[c2].values)
            pairwise.append({
                "feature_a": c1, "feature_b": c2,
                "rho": float(np.asarray(r[0]).flat[0]),
                "n": len(valid),
            })

    corr_summary = {
        "n_events": len(df_merged),
        "features": corr_results,
        "pairwise": pairwise,
    }
    write_json_atomic(corr_summary, RESULTS_DIR / "correlation_summary.json")
    logger.info("Correlation summary written")

    # Print summary to log
    for cr in corr_results:
        logger.info(
            f"  {cr['feature']:30s} rho={cr['rho']:+.4f}  p={cr['p_value']:.3e}  "
            f"CI=[{cr['ci_lo']:+.3f},{cr['ci_hi']:+.3f}]  n={cr['n']}  {cr['sig']}"
        )

    # ── LV2-5: Diagnostic chart ──
    logger.info("Generating diagnostic chart (LV2-5)...")
    valid_for_diag = df_merged.dropna(subset=["ofi_autocorr_5s", "total_pnl_usd"])
    valid_for_diag = valid_for_diag.sort_values("ofi_autocorr_5s")
    n_d = len(valid_for_diag)
    diag_indices = [0, n_d // 5, 2 * n_d // 5, 3 * n_d // 5, 4 * n_d // 5, n_d - 1]
    sample_evs = []
    for idx in diag_indices:
        row = valid_for_diag.iloc[idx]
        key = (row["ticker"], row["date"])
        r = results.get(key, {})
        sample_evs.append({
            "ticker": row["ticker"],
            "date": row["date"],
            "T_event_t_sec": float(row["T_event_t_sec"]),
            "ofi_autocorr_5s": float(row["ofi_autocorr_5s"]),
            "n_pass_windows": int(row["n_pass_windows"]),
        })

    # LV2-5 hard stop check
    if valid_for_diag["total_pass_seconds"].max() / (valid_for_diag["total_pass_seconds"].sum() / len(valid_for_diag)) > 100:
        logger.warning("Some events dominate total PASS seconds — check EPG reconstruction")

    pass_fracs = (
        df_merged["total_pass_seconds"] /
        (df_merged["total_pass_seconds"] + 1800.0)
    ).dropna()
    if (pass_fracs > 0.95).any():
        logger.warning("LV2-5: Some events have PASS fraction > 95% -- check EPG params")
    if (df_merged["n_pass_windows"] == 0).sum() / len(df_merged) > 0.10:
        logger.warning("LV2-5: >10% events have zero PASS windows")

    _make_pass_diagnostic(sample_evs, CHARTS_DIR / "00_pass_window_diagnostic.html")

    # ── LV2-6: Scatter + correlation bar charts ──
    logger.info("Generating scatter charts (LV2-6)...")

    feature_labels = {
        "ofi_autocorr_5s": "OFI Autocorr 5s (EPG PASS windows)",
        "ofi_autocorr_10s": "OFI Autocorr 10s (EPG PASS windows)",
        "pass_window_ac_std": "Pass Window AC Std Dev",
        "cvd_slope": "CVD Slope (shares/s)",
        "cvd_div": "CVD-Price Divergence",
        "burstiness_cv": "Inter-Arrival CV",
        "sell_ratio_cv": "Sell Ratio CV",
        "spread_slope": "Spread Slope (%/s)",
        "burstiness_fano": "Burstiness Fano Factor",
    }

    for i, col in enumerate(all_feature_cols, start=1):
        if col not in df_merged.columns:
            continue
        fname = f"0{i:02d}_{col}_scatter.html" if i < 10 else f"{i:02d}_{col}_scatter.html"
        _make_scatter(
            df_merged, col,
            title=feature_labels.get(col, col),
            xlabel=feature_labels.get(col, col),
            output_path=CHARTS_DIR / fname,
        )

    _make_corr_bar(corr_results, CHARTS_DIR / "05_feature_correlations_bar.html")
    logger.info("Scatter + correlation bar charts written")

    # ── LV2-7: Candlestick charts with EPG shading ──
    logger.info("Generating candlestick charts (LV2-7)...")
    csk_features = [
        (10, "ofi_autocorr_5s", "OFI Autocorr 5s"),
        (11, "ofi_autocorr_10s", "OFI Autocorr 10s"),
        (12, "pass_window_ac_std", "Pass Window AC Std Dev"),
        (13, "cvd_slope", "CVD Slope"),
        (14, "sell_ratio_cv", "Sell Ratio CV"),
        (15, "burstiness_cv", "Burstiness CV"),
    ]
    for idx, col, label in csk_features:
        if col not in df_merged.columns:
            continue
        _make_candlestick_chart(
            df_merged, col, label, idx,
            CHARTS_DIR / f"{idx:02d}_{col}_candlestick.html",
        )
    logger.info("Candlestick charts written")

    # ── LV2-8: Write event_features_l_v2.parquet ──
    out_parquet = RESULTS_DIR / "event_features_l_v2.parquet"
    df_merged.to_parquet(str(out_parquet), index=False)
    logger.info(f"Feature parquet written: {out_parquet} ({len(df_merged)} rows)")

    # ── Summary statistics ──
    ac_5s_valid = df_merged["ofi_autocorr_5s"].dropna()
    logger.info(f"\n=== Phase L v2 Summary ===")
    logger.info(f"Events processed: {len(df_merged)}")
    logger.info(f"ofi_autocorr_5s: n={len(ac_5s_valid)}, "
                f"mean={ac_5s_valid.mean():.4f}, "
                f"std={ac_5s_valid.std():.4f}, "
                f"median={ac_5s_valid.median():.4f}")
    logger.info(f"Median PASS windows per event: {df_merged['n_pass_windows'].median():.1f}")
    logger.info(f"Median total PASS seconds: {df_merged['total_pass_seconds'].median():.0f}s")

    # Print correlation table
    logger.info("\nCorrelation results:")
    for cr in corr_results:
        sig_marker = f" [{cr['sig']}]" if cr["sig"] else ""
        logger.info(
            f"  {cr['feature']:30s} rho={cr['rho']:+.4f}  p={cr['p_value']:.3e}"
            f"  CI=[{cr['ci_lo']:+.3f},{cr['ci_hi']:+.3f}]"
            f"  n={cr['n']}{sig_marker}"
        )

    cleanup_checkpoints(PHASE_NAME)
    logger.info("Phase L v2 complete.")


if __name__ == "__main__":
    main()
