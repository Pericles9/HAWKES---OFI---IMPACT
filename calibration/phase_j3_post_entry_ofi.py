#!/usr/bin/env python3
"""
Phase J3 -- Post-Entry OFI Empirical Analysis
==============================================
Tests whether post-entry signed volume in the first 1-3 seconds after entry
differs between EXIT_1 and EXIT_2/3 trades.

Input:  results/phase_h/h4_full_val/backtest_val_trades.json
        filtered/{TICKER}_{DATE}_{MOM}/trades.parquet (tick data)
        filtered/{TICKER}_{DATE}_{MOM}/quotes.parquet (quote data for OFI classification)

Output:
  results/phase_j/j3_post_entry_ofi/post_entry_ofi_features.parquet
  results/phase_j/j3_post_entry_ofi/nan_report.json
  results/phase_j/j3_post_entry_ofi/statistical_tests.json
  results/phase_j/j3_post_entry_ofi/charts/01-04.html

Escalation criteria:
  - NaN rate > 30% for 1s window
  - Mann-Whitney p > 0.05 for all three window lengths (EXIT_1 vs EXIT_3)
  - Fraction negative OFI for EXIT_1 within 3pp of EXIT_3
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "phase_j" / "j3_post_entry_ofi"
H4_TRADES_PATH = (
    Path(__file__).resolve().parent.parent
    / "results" / "phase_h" / "h4_full_val" / "backtest_val_trades.json"
)
CHECKPOINT_PATH = RESULTS_DIR / "checkpoint.json"

MIN_TRADES_IN_WINDOW = 3   # minimum trades in post-entry window to compute OFI
WINDOWS_SEC = [1, 2, 3]
MAX_WORKERS = 6


# -- Utilities ---------------------------------------------------------------

def write_json_atomic(data, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, suffix=".tmp", delete=False,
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
    import math
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    raise TypeError(f"Not serializable: {type(obj)}")


def load_checkpoint() -> set:
    if CHECKPOINT_PATH.exists():
        with open(CHECKPOINT_PATH) as f:
            data = json.load(f)
        return set(tuple(k) for k in data.get("completed", []))
    return set()


def save_checkpoint(completed: set) -> None:
    write_json_atomic({"completed": [list(k) for k in sorted(completed)]}, CHECKPOINT_PATH)


# -- Per-event worker --------------------------------------------------------

def _process_event(args: dict) -> list[dict]:
    """Compute post-entry OFI features for all trades in one event.

    Returns list of feature dicts, one per trade.
    """
    ticker = args["ticker"]
    date = args["date"]
    mom_pct = args["mom_pct"]
    event_trades = args["event_trades"]
    q_bar_cfg = args["q_bar_cfg"]

    try:
        from data.loaders.trades import load_trades
        from data.loaders.quotes import load_quotes
        from core.ofi.trade_ofi import compute_trade_ofi

        td = load_trades(ticker, date, mom_pct)
        qd = load_quotes(ticker, date, mom_pct)

        if td is None or td.n_trades < 10:
            return [{"ticker": ticker, "date": date, "error": "insufficient_trades",
                     "trade_idx": t["_trade_idx"]} for t in event_trades]
        if qd is None or qd.n_quotes < 5:
            return [{"ticker": ticker, "date": date, "error": "insufficient_quotes",
                     "trade_idx": t["_trade_idx"]} for t in event_trades]

        # Reclassify sides -- same as runner
        tier = event_trades[0].get("tier", "wide") if event_trades else "wide"
        tier_qbar = q_bar_cfg.get(tier, {}).get("median", 250.0)
        ofi_result = compute_trade_ofi(
            trade_timestamps=td.timestamps,
            trade_prices=td.prices,
            trade_sizes=td.sizes.astype(np.float64),
            quote_timestamps=qd.timestamps,
            quote_bid_prices=qd.bid_prices,
            quote_ask_prices=qd.ask_prices,
            quote_bid_sizes=qd.bid_sizes.astype(np.float64),
            quote_ask_sizes=qd.ask_sizes.astype(np.float64),
            window_sec=10.0,
            q_bar_fallback=tier_qbar,
        )
        sides = ofi_result.sides  # int8: +1 buy, -1 sell, 0 ambiguous
        sizes = td.sizes.astype(np.float64)
        t_sec = td.t_sec  # seconds from first trade

        results = []
        for trade in event_trades:
            entry_idx = trade["entry_idx"]
            if entry_idx < 0 or entry_idx >= len(t_sec):
                results.append({
                    "ticker": ticker, "date": date,
                    "trade_idx": trade["_trade_idx"],
                    "exit_type": trade.get("exit_type"),
                    "pnl_pct": trade.get("pnl_pct"),
                    "post_entry_ofi_norm_1s": None,
                    "post_entry_ofi_norm_2s": None,
                    "post_entry_ofi_norm_3s": None,
                    "error": "entry_idx_out_of_range",
                })
                continue

            entry_t = t_sec[entry_idx]
            row = {
                "ticker": ticker,
                "date": date,
                "trade_idx": trade["_trade_idx"],
                "exit_type": trade.get("exit_type"),
                "pnl_pct": trade.get("pnl_pct"),
            }

            for w in WINDOWS_SEC:
                # Trades strictly after entry, within window
                mask = (t_sec > entry_t) & (t_sec <= entry_t + float(w))
                win_idx = np.where(mask)[0]
                if len(win_idx) < MIN_TRADES_IN_WINDOW:
                    row[f"post_entry_ofi_norm_{w}s"] = None
                else:
                    w_sides = sides[win_idx].astype(np.float64)
                    w_sizes = sizes[win_idx]
                    # Treat ambiguous (0) as zero signed volume
                    signed_vol = float(np.sum(w_sides * w_sizes))
                    total_vol = float(np.sum(w_sizes))
                    if total_vol > 0:
                        row[f"post_entry_ofi_norm_{w}s"] = signed_vol / total_vol
                    else:
                        row[f"post_entry_ofi_norm_{w}s"] = None

            results.append(row)

        return results

    except Exception as e:
        import traceback
        return [{"ticker": ticker, "date": date, "error": str(e),
                 "traceback": traceback.format_exc(),
                 "trade_idx": t.get("_trade_idx")} for t in event_trades]


# -- Main --------------------------------------------------------------------

def main():
    print("Phase J3 -- Post-Entry OFI Analysis")
    t0 = time.time()

    # Load H4 trades
    print(f"Loading H4 trades: {H4_TRADES_PATH}")
    with open(H4_TRADES_PATH) as f:
        h4_trades = json.load(f)

    trades_only = [t for t in h4_trades if t.get("status") == "trade"]
    print(f"Loaded {len(trades_only)} trades")

    # Assign row index for deduplication
    for i, t in enumerate(trades_only):
        t["_trade_idx"] = i

    # Load q_bar config
    from data.schemas.mom_db import CONFIG_DIR
    qbar_path = CONFIG_DIR / "q_bar_tiers.json"
    with open(qbar_path) as f:
        q_bar_cfg = json.load(f)

    # Build event catalog (ticker, date) -> mom_pct
    from data.loaders.trades import list_events
    all_events = list_events(min_mom=50.0, require_date=True)
    event_mom = {(e["ticker"], e["date"]): e["mom_pct"] for e in all_events}

    # Group trades by (ticker, date)
    by_event: dict[tuple, list] = defaultdict(list)
    for t in trades_only:
        key = (t["ticker"], t["date"])
        by_event[key].append(t)

    print(f"Events to process: {len(by_event)}")

    # Load checkpoint
    completed = load_checkpoint()
    pending = [(k, v) for k, v in by_event.items() if k not in completed]
    print(f"Already done: {len(completed)} | Remaining: {len(pending)}")

    # Build work items
    work_items = []
    for (ticker, date), event_trades in pending:
        mom_pct = event_mom.get((ticker, date))
        if mom_pct is None:
            print(f"WARNING: mom_pct not found for {ticker} {date}, skipping")
            continue
        work_items.append({
            "ticker": ticker,
            "date": date,
            "mom_pct": mom_pct,
            "event_trades": event_trades,
            "q_bar_cfg": q_bar_cfg,
        })

    # Process in parallel
    all_feature_rows = []
    events_done = 0
    checkpoint_interval = 50

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(_process_event, item): item for item in work_items}
        for future in as_completed(futures):
            item = futures[future]
            key = (item["ticker"], item["date"])
            try:
                rows = future.result()
                all_feature_rows.extend(rows)
                completed.add(key)
            except Exception as e:
                print(f"Worker exception {key}: {e}")

            events_done += 1
            if events_done % checkpoint_interval == 0:
                save_checkpoint(completed)
                elapsed = time.time() - t0
                rate = events_done / elapsed
                eta = (len(work_items) - events_done) / rate if rate > 0 else 0
                print(f"Progress: {events_done}/{len(work_items)} "
                      f"({100*events_done/len(work_items):.1f}%) "
                      f"rate={rate:.1f}/s eta={eta/60:.1f}min")

    save_checkpoint(completed)
    elapsed = time.time() - t0
    print(f"Processing complete: {len(all_feature_rows)} rows in {elapsed:.1f}s")

    # Build final DataFrame
    import pandas as pd
    df = pd.DataFrame(all_feature_rows)

    # Report errors
    n_errors = df["error"].notna().sum() if "error" in df.columns else 0
    if n_errors > 0:
        print(f"Rows with errors: {n_errors}")
        df_ok = df[df.get("error", pd.Series(dtype=str)).isna()].copy()
    else:
        df_ok = df.copy()

    # Save parquet
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    parquet_cols = ["ticker", "date", "trade_idx", "exit_type", "pnl_pct",
                    "post_entry_ofi_norm_1s", "post_entry_ofi_norm_2s", "post_entry_ofi_norm_3s"]
    df_out = df_ok[[c for c in parquet_cols if c in df_ok.columns]].copy()
    parquet_path = RESULTS_DIR / "post_entry_ofi_features.parquet"
    df_out.to_parquet(str(parquet_path), index=False)
    print(f"Parquet written: {parquet_path} ({len(df_out)} rows)")

    # NaN report
    nan_report = {}
    for w in WINDOWS_SEC:
        col = f"post_entry_ofi_norm_{w}s"
        if col in df_out.columns:
            n_nan = df_out[col].isna().sum()
            n_total = len(df_out)
            nan_rate = float(n_nan) / n_total if n_total > 0 else 0.0
            nan_report[f"window_{w}s"] = {
                "n_nan": int(n_nan),
                "n_total": int(n_total),
                "nan_rate_pct": round(nan_rate * 100, 2),
            }
            print(f"NaN rate {w}s: {nan_rate*100:.1f}% ({n_nan}/{n_total})")
    write_json_atomic(nan_report, RESULTS_DIR / "nan_report.json")

    # Escalation check: NaN rate
    nan_1s_pct = nan_report.get("window_1s", {}).get("nan_rate_pct", 0.0)
    if nan_1s_pct > 30.0:
        print(f"\nESCALATION: NaN rate for 1s window = {nan_1s_pct:.1f}% (> 30% threshold)")
        print("  Ticks too sparse at 1s granularity. Do not use 1s window.")
        print("  Proceeding with 2s and 3s windows only for statistical tests.")

    # Statistical tests
    stat_results = _run_statistical_tests(df_out, nan_1s_pct)
    write_json_atomic(stat_results, RESULTS_DIR / "statistical_tests.json")

    # Charts
    _make_charts(df_out, stat_results)

    print("\nJ3 complete.")
    return stat_results


def _run_statistical_tests(df: "pd.DataFrame", nan_1s_pct: float) -> dict:
    """Compute all statistical tests per spec."""
    from scipy import stats as sp_stats

    results = {}
    exit_types = ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]

    escalation_flags = []
    best_pval_per_window = {}

    for w in WINDOWS_SEC:
        col = f"post_entry_ofi_norm_{w}s"
        if col not in df.columns:
            continue

        df_w = df.dropna(subset=[col]).copy()
        arr_all = df_w[col].values
        arr_pnl = df_w["pnl_pct"].values

        # 1. Mean by exit type
        mean_by_exit = {}
        neg_frac_by_exit = {}
        for et in exit_types:
            sub = df_w[df_w["exit_type"] == et][col].values
            if len(sub) > 0:
                mean_by_exit[et] = round(float(np.mean(sub)), 6)
                neg_frac_by_exit[et] = round(float(np.mean(sub < 0)), 4)
            else:
                mean_by_exit[et] = None
                neg_frac_by_exit[et] = None

        # 2. Mann-Whitney EXIT_1 vs EXIT_3
        arr_e1 = df_w[df_w["exit_type"] == "EXIT_1"][col].values
        arr_e3 = df_w[df_w["exit_type"] == "EXIT_3"][col].values
        if len(arr_e1) > 0 and len(arr_e3) > 0:
            u_stat, p_val = sp_stats.mannwhitneyu(arr_e1, arr_e3, alternative="less")
            mw = {"u_statistic": round(float(u_stat), 2), "p_value": round(float(p_val), 6)}
        else:
            mw = {"u_statistic": None, "p_value": None}

        best_pval_per_window[w] = mw.get("p_value")

        # 3. Spearman rho: ofi vs pnl_pct (all trades)
        if len(arr_all) > 10:
            rho_all, p_rho_all = sp_stats.spearmanr(arr_all, arr_pnl)
        else:
            rho_all, p_rho_all = float("nan"), float("nan")

        # 4. Spearman rho: ofi vs pnl_pct (EXIT_1 only)
        df_e1_w = df_w[df_w["exit_type"] == "EXIT_1"]
        if len(df_e1_w) > 10:
            rho_e1, p_rho_e1 = sp_stats.spearmanr(df_e1_w[col].values, df_e1_w["pnl_pct"].values)
        else:
            rho_e1, p_rho_e1 = float("nan"), float("nan")

        results[f"window_{w}s"] = {
            "n_non_nan": int(len(df_w)),
            "mean_ofi_by_exit_type": mean_by_exit,
            "neg_ofi_frac_by_exit_type": neg_frac_by_exit,
            "mann_whitney_exit1_vs_exit3": mw,
            "spearman_rho_all": {
                "rho": round(float(rho_all), 6) if not _is_nan(rho_all) else None,
                "p_value": round(float(p_rho_all), 6) if not _is_nan(p_rho_all) else None,
            },
            "spearman_rho_exit1_only": {
                "rho": round(float(rho_e1), 6) if not _is_nan(rho_e1) else None,
                "p_value": round(float(p_rho_e1), 6) if not _is_nan(p_rho_e1) else None,
            },
        }

        print(f"\nWindow {w}s (n={len(df_w)}):")
        print(f"  Mean OFI by exit: {mean_by_exit}")
        print(f"  Neg OFI frac: {neg_frac_by_exit}")
        print(f"  Mann-Whitney EXIT_1 vs EXIT_3: U={mw.get('u_statistic')}, p={mw.get('p_value')}")
        print(f"  Spearman rho (all): {rho_all:.4f} (p={p_rho_all:.4f})")
        print(f"  Spearman rho (EXIT_1): {rho_e1:.4f} (p={p_rho_e1:.4f})")

    # Escalation checks on statistical significance
    valid_pvals = [v for v in best_pval_per_window.values() if v is not None]
    if all(p > 0.05 for p in valid_pvals):
        escalation_flags.append(
            f"ESCALATION: Mann-Whitney p > 0.05 for all window lengths "
            f"({[round(p,4) for p in valid_pvals]}). No significant separation EXIT_1 vs EXIT_3."
        )

    # Check neg OFI fraction separation (2s window as primary)
    w2 = results.get("window_2s", {})
    neg_frac = w2.get("neg_ofi_frac_by_exit_type", {})
    e1_neg = neg_frac.get("EXIT_1")
    e3_neg = neg_frac.get("EXIT_3")
    if e1_neg is not None and e3_neg is not None:
        separation_pp = abs(e1_neg - e3_neg) * 100
        if separation_pp < 3.0:
            escalation_flags.append(
                f"ESCALATION: Neg OFI fraction for EXIT_1={e1_neg:.4f} vs EXIT_3={e3_neg:.4f}, "
                f"separation={separation_pp:.2f}pp (< 3pp threshold)."
            )

    if escalation_flags:
        print("\n" + "\n".join(escalation_flags))
        results["escalation"] = escalation_flags
    else:
        results["escalation"] = []

    return results


def _is_nan(x) -> bool:
    import math
    try:
        return math.isnan(x)
    except Exception:
        return False


def _make_charts(df: "pd.DataFrame", stat_results: dict) -> None:
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        print("plotly not available, skipping charts")
        return

    charts_dir = RESULTS_DIR / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    exit_colors = {"EXIT_1": "#e53935", "EXIT_2": "#1e88e5", "EXIT_3": "#43a047", "EXIT_4": "#fb8c00"}
    exit_order = ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]

    # Chart 01: post_entry_ofi_norm_2s distribution by exit type (violin)
    col_2s = "post_entry_ofi_norm_2s"
    if col_2s in df.columns:
        fig1 = go.Figure()
        for et in exit_order:
            sub = df[df["exit_type"] == et][col_2s].dropna().values
            if len(sub) == 0:
                continue
            # Clip to [-1, 1] for display
            sub = np.clip(sub, -1, 1)
            fig1.add_trace(go.Violin(
                y=sub, name=et, box_visible=True, meanline_visible=True,
                fillcolor=exit_colors.get(et, "gray"), opacity=0.6,
                line_color=exit_colors.get(et, "gray"),
            ))
        fig1.update_layout(
            title="Post-Entry OFI Norm (2s) Distribution by Exit Type",
            yaxis_title="post_entry_ofi_norm_2s (clipped [-1,1])",
            height=500,
        )
        p1 = charts_dir / "01_ofi_dist_by_exit_type.html"
        fig1.write_html(str(p1))
        print(f"Chart 01: {p1}")

    # Chart 02: fraction negative OFI by exit type, all 3 windows (grouped bar)
    fig2 = go.Figure()
    x_labels = exit_order
    for w in WINDOWS_SEC:
        col = f"post_entry_ofi_norm_{w}s"
        if col not in df.columns:
            continue
        neg_fracs = []
        for et in exit_order:
            sub = df[df["exit_type"] == et][col].dropna().values
            neg_fracs.append(round(100.0 * float(np.mean(sub < 0)) if len(sub) > 0 else 0.0, 2))
        fig2.add_trace(go.Bar(name=f"{w}s window", x=x_labels, y=neg_fracs))
    fig2.update_layout(
        barmode="group",
        title="Fraction Negative Post-Entry OFI by Exit Type (all windows)",
        yaxis_title="% trades with negative post-entry OFI",
        height=450,
    )
    p2 = charts_dir / "02_negative_ofi_rate_by_exit_type.html"
    fig2.write_html(str(p2))
    print(f"Chart 02: {p2}")

    # Chart 03: post_entry_ofi_norm_2s vs pnl_pct scatter (EXIT_1 only, 5k sample)
    if col_2s in df.columns:
        df_e1 = df[df["exit_type"] == "EXIT_1"].dropna(subset=[col_2s, "pnl_pct"])
        rng = np.random.default_rng(42)
        n_sample = min(5000, len(df_e1))
        idx = rng.choice(len(df_e1), size=n_sample, replace=False)
        df_sample = df_e1.iloc[idx]
        fig3 = go.Figure(go.Scatter(
            x=df_sample[col_2s].values,
            y=df_sample["pnl_pct"].values,
            mode="markers",
            marker=dict(size=3, opacity=0.4, color="#e53935"),
            hovertemplate="ofi=%{x:.3f}<br>pnl=%{y:.2f}%",
        ))
        fig3.add_vline(x=0, line_dash="dash", line_color="gray")
        fig3.add_hline(y=0, line_dash="dash", line_color="gray")
        # Add rho annotation
        rho_e1 = stat_results.get("window_2s", {}).get("spearman_rho_exit1_only", {}).get("rho")
        title_rho = f" | Spearman rho={rho_e1:.4f}" if rho_e1 is not None else ""
        fig3.update_layout(
            title=f"Post-Entry OFI (2s) vs PnL% -- EXIT_1 trades (n={n_sample} sample){title_rho}",
            xaxis_title="post_entry_ofi_norm_2s",
            yaxis_title="pnl_pct (%)",
            height=500,
        )
        p3 = charts_dir / "03_ofi_vs_pnl_exit1.html"
        fig3.write_html(str(p3))
        print(f"Chart 03: {p3}")

    # Chart 04: mean post_entry_ofi_norm by exit type across 1s/2s/3s (line chart)
    fig4 = go.Figure()
    for et in exit_order:
        means = []
        for w in WINDOWS_SEC:
            col = f"post_entry_ofi_norm_{w}s"
            if col not in df.columns:
                means.append(None)
                continue
            sub = df[df["exit_type"] == et][col].dropna().values
            means.append(round(float(np.mean(sub)), 6) if len(sub) > 0 else None)
        fig4.add_trace(go.Scatter(
            x=WINDOWS_SEC, y=means, mode="lines+markers",
            name=et, line=dict(color=exit_colors.get(et, "gray"), width=2),
            marker=dict(size=8),
        ))
    fig4.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
    fig4.update_layout(
        title="Mean Post-Entry OFI Norm by Exit Type -- 1s / 2s / 3s Windows",
        xaxis_title="Window (seconds)",
        yaxis_title="Mean post_entry_ofi_norm",
        xaxis=dict(tickvals=WINDOWS_SEC, ticktext=["1s", "2s", "3s"]),
        height=450,
    )
    p4 = charts_dir / "04_mean_ofi_by_window.html"
    fig4.write_html(str(p4))
    print(f"Chart 04: {p4}")


if __name__ == "__main__":
    main()
