#!/usr/bin/env python3
"""
Phase J2 -- Sell Ratio Entry Gate Calibration
=============================================
Sweeps sell_ratio threshold from 0.40 to 0.65 to find the highest
threshold where:
  - EXIT_1% drops by at least 3pp vs no gate
  - Trade count retained >= 70% of baseline
  - PF on calibration subset does not decrease

Input:  results/phase_g/features/phase_g_trades.parquet
Output: config/sell_ratio_gate_params.json
        results/phase_j/j2_sell_ratio/threshold_sweep.json
        results/phase_j/j2_sell_ratio/charts/01_threshold_sweep.html
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "phase_j" / "j2_sell_ratio"
CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
PHASE_G_TRADES = (
    Path(__file__).resolve().parent.parent
    / "results" / "phase_g" / "features" / "phase_g_trades.parquet"
)

SWEEP_MIN = 0.40
SWEEP_MAX = 0.65
SWEEP_STEP = 0.025

# Escalation thresholds
EXIT1_DROP_MIN_PP = 3.0
RETENTION_MIN_FRAC = 0.70


def write_json_atomic(data, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, suffix=".tmp", delete=False,
    ) as f:
        json.dump(data, f, indent=2)
        tmp = Path(f.name)
    os.replace(str(tmp), str(path))
    print(f"Written: {path}")


def pf(pnl_arr: np.ndarray) -> float:
    wins = pnl_arr[pnl_arr > 0]
    losses = pnl_arr[pnl_arr < 0]
    if len(losses) == 0:
        return float("inf")
    return float(np.sum(wins)) / float(np.abs(np.sum(losses)))


def exit1_pct(df: pd.DataFrame) -> float:
    return 100.0 * (df["exit_type"] == "EXIT_1").mean()


def main():
    print("Phase J2 -- Sell Ratio Gate Calibration")
    print(f"Loading: {PHASE_G_TRADES}")

    if not PHASE_G_TRADES.exists():
        print("ERROR: phase_g_trades.parquet not found")
        sys.exit(1)

    df = pd.read_parquet(PHASE_G_TRADES)
    print(f"Loaded {len(df)} trades, date range {df['date'].min()} to {df['date'].max()}")

    if "sell_ratio" not in df.columns:
        print("ERROR: sell_ratio column missing from phase_g_trades.parquet")
        sys.exit(1)

    # Drop rows with null sell_ratio
    df = df.dropna(subset=["sell_ratio", "pnl_pct", "exit_type"])
    n_total = len(df)
    print(f"After null-drop: {n_total} trades")

    # Baseline (no gate)
    baseline_pf = pf(df["pnl_pct"].values)
    baseline_exit1_pct = exit1_pct(df)
    baseline_win_rate = 100.0 * (df["pnl_pct"] > 0).mean()
    print(f"\nBaseline: n={n_total}, PF={baseline_pf:.4f}, EXIT_1%={baseline_exit1_pct:.1f}%, Win%={baseline_win_rate:.1f}%")
    print(f"sell_ratio stats: min={df['sell_ratio'].min():.3f}, p25={df['sell_ratio'].quantile(0.25):.3f}, "
          f"median={df['sell_ratio'].median():.3f}, p75={df['sell_ratio'].quantile(0.75):.3f}, max={df['sell_ratio'].max():.3f}")

    # Sweep
    thresholds = np.arange(SWEEP_MIN, SWEEP_MAX + SWEEP_STEP * 0.5, SWEEP_STEP)
    sweep_results = []

    print(f"\nSweep: {len(thresholds)} thresholds [{SWEEP_MIN:.3f} .. {SWEEP_MAX:.3f}]")
    print(f"{'Threshold':>10} {'n_retained':>12} {'Retention%':>12} {'PF':>8} {'EXIT_1%':>10} {'Win%':>8} {'PF_delta':>10} {'E1_drop':>10}")

    for thresh in thresholds:
        sub = df[df["sell_ratio"] < thresh]
        n_ret = len(sub)
        ret_frac = n_ret / n_total if n_total > 0 else 0.0
        sub_pf = pf(sub["pnl_pct"].values) if n_ret > 0 else 0.0
        sub_e1 = exit1_pct(sub) if n_ret > 0 else 0.0
        sub_win = 100.0 * (sub["pnl_pct"] > 0).mean() if n_ret > 0 else 0.0
        pf_delta = sub_pf - baseline_pf
        e1_drop = baseline_exit1_pct - sub_e1

        print(f"{thresh:>10.3f} {n_ret:>12d} {100*ret_frac:>11.1f}% {sub_pf:>8.4f} "
              f"{sub_e1:>9.1f}% {sub_win:>7.1f}% {pf_delta:>+10.4f} {e1_drop:>+10.2f}pp")

        sweep_results.append({
            "threshold": round(float(thresh), 4),
            "n_retained": n_ret,
            "retention_pct": round(100.0 * ret_frac, 2),
            "pf": round(sub_pf, 4),
            "exit1_pct": round(sub_e1, 2),
            "win_rate": round(sub_win, 2),
            "pf_delta": round(pf_delta, 4),
            "exit1_drop_pp": round(e1_drop, 3),
        })

    # Select threshold
    # Highest threshold meeting all criteria:
    #   1. EXIT_1 drops >= 3pp
    #   2. Retention >= 70%
    #   3. PF >= baseline (delta >= 0)
    candidates = [
        r for r in sweep_results
        if r["exit1_drop_pp"] >= EXIT1_DROP_MIN_PP
        and r["retention_pct"] >= RETENTION_MIN_FRAC * 100
        and r["pf_delta"] >= 0.0
    ]

    if not candidates:
        print("\nESCALATION: No threshold in [0.40, 0.65] satisfies all selection criteria.")
        print("  Criteria: EXIT_1 drop >= 3pp AND retention >= 70% AND PF >= baseline")
        print("  Inspect sweep results above. Do not select a threshold.")
        write_json_atomic({"status": "ESCALATION", "sweep": sweep_results, "baseline": {
            "n_trades": n_total,
            "pf": round(baseline_pf, 4),
            "exit1_pct": round(baseline_exit1_pct, 2),
            "win_rate": round(baseline_win_rate, 2),
        }}, RESULTS_DIR / "threshold_sweep.json")
        sys.exit(1)

    selected = max(candidates, key=lambda r: r["threshold"])
    print(f"\nSelected threshold: {selected['threshold']:.3f}")
    print(f"  n_retained={selected['n_retained']} ({selected['retention_pct']:.1f}%), "
          f"PF={selected['pf']:.4f} (delta={selected['pf_delta']:+.4f}), "
          f"EXIT_1%={selected['exit1_pct']:.1f}% (drop={selected['exit1_drop_pp']:.2f}pp)")

    # Write config
    cfg = {
        "sell_ratio_threshold": selected["threshold"],
        "calibrated_on": "phase_g_trades_val_split",
        "n_calibration_trades": n_total,
        "baseline_pf": round(baseline_pf, 4),
        "baseline_exit1_pct": round(baseline_exit1_pct, 2),
        "selected_pf": selected["pf"],
        "selected_exit1_pct": selected["exit1_pct"],
        "exit1_drop_pp": selected["exit1_drop_pp"],
        "retention_pct": selected["retention_pct"],
    }
    write_json_atomic(cfg, CONFIG_DIR / "sell_ratio_gate_params.json")

    # Write sweep results
    write_json_atomic({
        "status": "ok",
        "selected_threshold": selected["threshold"],
        "baseline": {
            "n_trades": n_total,
            "pf": round(baseline_pf, 4),
            "exit1_pct": round(baseline_exit1_pct, 2),
            "win_rate": round(baseline_win_rate, 2),
        },
        "sweep": sweep_results,
    }, RESULTS_DIR / "threshold_sweep.json")

    # Chart
    _make_chart(sweep_results, baseline_pf, baseline_exit1_pct,
                selected["threshold"], RESULTS_DIR / "charts" / "01_threshold_sweep.html")

    print("\nJ2 calibration complete.")
    return selected["threshold"]


def _make_chart(sweep_results, baseline_pf, baseline_exit1_pct, selected_threshold, out_path):
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        print("plotly not available, skipping chart")
        return

    thresholds = [r["threshold"] for r in sweep_results]
    pf_vals = [r["pf"] for r in sweep_results]
    e1_vals = [r["exit1_pct"] for r in sweep_results]
    ret_vals = [r["retention_pct"] for r in sweep_results]
    e1_drop = [r["exit1_drop_pp"] for r in sweep_results]

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=["Profit Factor vs Threshold", "EXIT_1% vs Threshold",
                        "Retention% vs Threshold", "EXIT_1 Drop (pp) vs Threshold"],
    )

    fig.add_trace(go.Scatter(x=thresholds, y=pf_vals, mode="lines+markers",
                             name="PF", line=dict(color="steelblue")), row=1, col=1)
    fig.add_hline(y=baseline_pf, line_dash="dash", line_color="gray",
                  annotation_text=f"Baseline PF={baseline_pf:.4f}", row=1, col=1)

    fig.add_trace(go.Scatter(x=thresholds, y=e1_vals, mode="lines+markers",
                             name="EXIT_1%", line=dict(color="crimson")), row=1, col=2)
    fig.add_hline(y=baseline_exit1_pct, line_dash="dash", line_color="gray",
                  annotation_text=f"Baseline={baseline_exit1_pct:.1f}%", row=1, col=2)

    fig.add_trace(go.Scatter(x=thresholds, y=ret_vals, mode="lines+markers",
                             name="Retention%", line=dict(color="green")), row=2, col=1)
    fig.add_hline(y=70.0, line_dash="dash", line_color="orange",
                  annotation_text="70% min", row=2, col=1)

    fig.add_trace(go.Scatter(x=thresholds, y=e1_drop, mode="lines+markers",
                             name="EXIT_1 drop (pp)", line=dict(color="purple")), row=2, col=2)
    fig.add_hline(y=3.0, line_dash="dash", line_color="orange",
                  annotation_text="3pp min", row=2, col=2)

    # Mark selected threshold on all panels
    for row, col in [(1, 1), (1, 2), (2, 1), (2, 2)]:
        fig.add_vline(x=selected_threshold, line_dash="dot", line_color="gold",
                      row=row, col=col)

    fig.update_layout(
        title=f"J2 Sell Ratio Gate -- Selected threshold={selected_threshold:.3f}",
        height=700, showlegend=False,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_path))
    print(f"Chart: {out_path}")


if __name__ == "__main__":
    main()
