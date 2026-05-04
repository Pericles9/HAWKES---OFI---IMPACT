"""
Phase G1 — RTH Filter Comparison Charts

Generates:
  01_pnl_distribution_comparison.html
  02_exit_breakdown_comparison.html

Usage:
    python calibration/phase_g1_charts.py
"""
import json
import pathlib
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASELINE_DIR = ROOT / "results" / "phase_f_v2_2"
FILTERED_DIR = ROOT / "results" / "phase_g" / "rth_filter"
CHARTS_DIR = FILTERED_DIR / "charts"

TEMPLATE = "plotly_white"
COLOR_BASE = "#2980b9"
COLOR_FILT = "#e67e22"


def load_trades(results_dir: pathlib.Path) -> list[dict]:
    with open(results_dir / "backtest_val_trades.json") as f:
        raw = json.load(f)
    return [r for r in raw if r.get("status") == "trade"]


def save(fig: go.Figure, name: str) -> None:
    path = CHARTS_DIR / name
    fig.write_html(str(path), include_plotlyjs=True, full_html=True)
    print(f"  {path.name}  ({path.stat().st_size // 1024} KB)")


def chart_01_pnl_distribution(base_trades, filt_trades):
    base_pnl = [t["pnl_pct"] for t in base_trades]
    filt_pnl = [t["pnl_pct"] for t in filt_trades]

    all_vals = base_pnl + filt_pnl
    lo = float(np.percentile(all_vals, 1))
    hi = float(np.percentile(all_vals, 99))
    bins = np.linspace(lo, hi, 80)

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=base_pnl, xbins=dict(start=lo, end=hi, size=(hi - lo) / 80),
        name=f"Baseline (n={len(base_pnl):,})",
        marker_color=COLOR_BASE, opacity=0.6,
        histnorm="probability density",
    ))
    fig.add_trace(go.Histogram(
        x=filt_pnl, xbins=dict(start=lo, end=hi, size=(hi - lo) / 80),
        name=f"Extended-only (n={len(filt_pnl):,})",
        marker_color=COLOR_FILT, opacity=0.6,
        histnorm="probability density",
    ))

    base_pf = _pf(base_pnl)
    filt_pf = _pf(filt_pnl)

    fig.update_layout(
        title=f"PnL Distribution — Baseline (PF={base_pf:.3f}) vs Extended-Only (PF={filt_pf:.3f})",
        xaxis_title="PnL %",
        yaxis_title="Density",
        barmode="overlay",
        template=TEMPLATE,
        legend=dict(x=0.01, y=0.99),
    )
    save(fig, "01_pnl_distribution_comparison.html")


def chart_02_exit_breakdown(base_trades, filt_trades):
    exit_types = ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]
    colors = {"EXIT_1": "#e74c3c", "EXIT_2": "#2ecc71", "EXIT_3": "#3498db", "EXIT_4": "#9b59b6"}

    def fracs(trades):
        n = len(trades)
        counts = {et: sum(1 for t in trades if t["exit_type"] == et) for et in exit_types}
        return {et: counts[et] / n * 100 if n > 0 else 0 for et in exit_types}

    base_f = fracs(base_trades)
    filt_f = fracs(filt_trades)

    fig = go.Figure()
    for et in exit_types:
        fig.add_trace(go.Bar(
            name=et,
            x=["Baseline", "Extended-Only"],
            y=[base_f[et], filt_f[et]],
            marker_color=colors[et],
            text=[f"{base_f[et]:.1f}%", f"{filt_f[et]:.1f}%"],
            textposition="inside",
        ))

    fig.update_layout(
        title="Exit Type Fractions — Baseline vs Extended-Only",
        yaxis_title="% of Trades",
        barmode="stack",
        template=TEMPLATE,
    )
    save(fig, "02_exit_breakdown_comparison.html")


def _pf(pnl_list):
    arr = np.array(pnl_list)
    wins = arr[arr > 0].sum()
    losses = abs(arr[arr < 0].sum())
    return wins / max(losses, 1e-10)


def main():
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading baseline trades...")
    base_trades = load_trades(BASELINE_DIR)
    print(f"  {len(base_trades):,} trades, PF={_pf([t['pnl_pct'] for t in base_trades]):.4f}")

    print("Loading extended-only trades...")
    filt_trades = load_trades(FILTERED_DIR)
    print(f"  {len(filt_trades):,} trades, PF={_pf([t['pnl_pct'] for t in filt_trades]):.4f}")

    # Escalation checks
    if len(filt_trades) < 8000:
        raise RuntimeError(
            f"ESCALATE: Filtered trade count {len(filt_trades):,} < 8,000. "
            "RTH is a larger fraction of sample than expected — assumption violated."
        )
    filt_pf = _pf([t["pnl_pct"] for t in filt_trades])
    if filt_pf < 1.3:
        raise RuntimeError(
            f"ESCALATE: Extended-only PF={filt_pf:.4f} < 1.30. "
            "Session filter is hurting, not helping."
        )

    print("\nGenerating charts...")
    chart_01_pnl_distribution(base_trades, filt_trades)
    chart_02_exit_breakdown(base_trades, filt_trades)
    print(f"\nDone. Charts in {CHARTS_DIR}")

    # Save comparison JSON for summary
    base_pnl = [t["pnl_pct"] for t in base_trades]
    filt_pnl_vals = [t["pnl_pct"] for t in filt_trades]

    def exit_counts(trades):
        counts = {}
        for t in trades:
            counts[t["exit_type"]] = counts.get(t["exit_type"], 0) + 1
        return counts

    comparison = {
        "baseline": {
            "n_trades": len(base_trades),
            "profit_factor": round(_pf(base_pnl), 4),
            "win_rate": round(float(np.mean(np.array(base_pnl) > 0)) * 100, 1),
            "mean_pnl_pct": round(float(np.mean(base_pnl)), 3),
            "mean_hold_sec": round(float(np.mean([t["hold_time_sec"] for t in base_trades])), 1),
            "exit_breakdown": exit_counts(base_trades),
        },
        "extended_only": {
            "n_trades": len(filt_trades),
            "profit_factor": round(_pf(filt_pnl_vals), 4),
            "win_rate": round(float(np.mean(np.array(filt_pnl_vals) > 0)) * 100, 1),
            "mean_pnl_pct": round(float(np.mean(filt_pnl_vals)), 3),
            "mean_hold_sec": round(float(np.mean([t["hold_time_sec"] for t in filt_trades])), 1),
            "exit_breakdown": exit_counts(filt_trades),
        },
    }

    out = FILTERED_DIR / "rth_filter_summary.json"
    with open(out, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
