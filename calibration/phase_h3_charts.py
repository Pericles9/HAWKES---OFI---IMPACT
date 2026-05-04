"""
Phase H3 -- 100-Event Re-Baseline Charts

Generates 6 standalone Plotly HTML charts comparing Phase H vs Phase F v2.2:
  01_pnl_distribution_comparison.html  -- PnL % distribution overlaid
  02_exit_breakdown_comparison.html    -- Exit type breakdown
  03_equity_curve.html                 -- Equity curve + drawdown (Phase H, USD)
  04_stop_distance_distribution.html   -- stop_distance_pct distribution
  05_s_score_by_exit_type.html         -- s_score by exit type (Phase H)
  06_position_size_distribution.html   -- position_size_usd distribution (Phase H)

Usage:
    python calibration/phase_h3_charts.py
"""
import json
import pathlib
import sys

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Phase F v2.2 baseline (100-event val sample, seed=42)
FV22_TRADES_PATH = ROOT / "results" / "phase_g" / "features" / "backtest_val_trades.json"

# Phase H baseline (same 100-event val sample, seed=42, with H changes)
H3_DIR = ROOT / "results" / "phase_h" / "h3_baseline"
H3_TRADES_PATH = H3_DIR / "backtest_val_trades.json"
CHARTS_DIR = H3_DIR / "charts"

TEMPLATE = "plotly_white"
COLOR_FV22 = "#2980b9"   # blue -- Phase F v2.2
COLOR_H = "#e67e22"      # orange -- Phase H
EXIT_COLORS = {
    "EXIT_1": "#e74c3c",
    "EXIT_2": "#2ecc71",
    "EXIT_3": "#3498db",
    "EXIT_4": "#9b59b6",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_trades(path: pathlib.Path) -> list:
    if not path.exists():
        print(f"ERROR: trades file not found: {path}")
        print("Run the H3 backtest first:")
        print("  python backtest/runner.py --split val --random-sample 100 --seed 42 "
              "--results-dir results/phase_h/h3_baseline")
        sys.exit(1)
    with open(path) as f:
        raw = json.load(f)
    trades = [r for r in raw if r.get("status") == "trade"]
    print(f"  Loaded {len(trades):,} trades from {path.name}")
    return trades


def pf(pnl_list: list) -> float:
    gross_win = sum(p for p in pnl_list if p > 0)
    gross_loss = abs(sum(p for p in pnl_list if p < 0))
    return gross_win / gross_loss if gross_loss > 0 else float("inf")


def save(fig: go.Figure, name: str) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    path = CHARTS_DIR / name
    fig.write_html(str(path), include_plotlyjs=True, full_html=True)
    print(f"  Written: {path.name}  ({path.stat().st_size // 1024} KB)")


# ---------------------------------------------------------------------------
# Chart 01 -- PnL Distribution Comparison
# ---------------------------------------------------------------------------

def chart_01_pnl_distribution(fv22: list, h3: list) -> None:
    fv22_pnl = [t["pnl_pct"] for t in fv22]
    h3_pnl = [t["pnl_pct"] for t in h3]

    all_vals = fv22_pnl + h3_pnl
    lo = float(np.percentile(all_vals, 1))
    hi = float(np.percentile(all_vals, 99))
    bin_size = (hi - lo) / 80

    fv22_pf = pf(fv22_pnl)
    h3_pf = pf(h3_pnl)

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=fv22_pnl,
        xbins=dict(start=lo, end=hi, size=bin_size),
        name=f"F v2.2  n={len(fv22_pnl):,}  PF={fv22_pf:.3f}",
        marker_color=COLOR_FV22,
        opacity=0.6,
        histnorm="probability density",
    ))
    fig.add_trace(go.Histogram(
        x=h3_pnl,
        xbins=dict(start=lo, end=hi, size=bin_size),
        name=f"Phase H  n={len(h3_pnl):,}  PF={h3_pf:.3f}",
        marker_color=COLOR_H,
        opacity=0.6,
        histnorm="probability density",
    ))

    mean_fv22 = float(np.mean(fv22_pnl))
    mean_h3 = float(np.mean(h3_pnl))
    fig.add_vline(x=mean_fv22, line_dash="dash", line_color=COLOR_FV22,
                  annotation_text=f"F mean {mean_fv22:.3f}%",
                  annotation_position="top right")
    fig.add_vline(x=mean_h3, line_dash="dash", line_color=COLOR_H,
                  annotation_text=f"H mean {mean_h3:.3f}%",
                  annotation_position="top left")

    fig.update_layout(
        title=f"PnL Distribution -- Phase F v2.2 (PF={fv22_pf:.3f}) vs Phase H (PF={h3_pf:.3f})",
        xaxis_title="PnL %",
        yaxis_title="Density",
        barmode="overlay",
        template=TEMPLATE,
        legend=dict(x=0.01, y=0.99),
    )
    save(fig, "01_pnl_distribution_comparison.html")


# ---------------------------------------------------------------------------
# Chart 02 -- Exit Breakdown Comparison
# ---------------------------------------------------------------------------

def chart_02_exit_breakdown(fv22: list, h3: list) -> None:
    exit_types = ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]

    def fracs(trades):
        total = len(trades)
        counts = {e: sum(1 for t in trades if t.get("exit_type") == e) for e in exit_types}
        pcts = {e: counts[e] / total * 100 if total > 0 else 0 for e in exit_types}
        return counts, pcts

    fv22_counts, fv22_pcts = fracs(fv22)
    h3_counts, h3_pcts = fracs(h3)

    fig = go.Figure()
    for et in exit_types:
        fig.add_trace(go.Bar(
            x=["F v2.2", "Phase H"],
            y=[fv22_pcts[et], h3_pcts[et]],
            name=et,
            marker_color=EXIT_COLORS[et],
            text=[f"{fv22_counts[et]} ({fv22_pcts[et]:.1f}%)",
                  f"{h3_counts[et]} ({h3_pcts[et]:.1f}%)"],
            textposition="inside",
        ))

    fig.update_layout(
        title="Exit Type Breakdown -- Phase F v2.2 vs Phase H",
        xaxis_title="Phase",
        yaxis_title="% of Trades",
        barmode="stack",
        template=TEMPLATE,
        legend=dict(x=1.01, y=0.99),
        yaxis=dict(range=[0, 100]),
    )
    save(fig, "02_exit_breakdown_comparison.html")


# ---------------------------------------------------------------------------
# Chart 03 -- Equity Curve (Phase H, USD)
# ---------------------------------------------------------------------------

def chart_03_equity_curve(h3: list) -> None:
    # Sort trades by date then entry time
    sorted_trades = sorted(h3, key=lambda t: (t.get("date", ""), t.get("entry_t_sec", 0)))

    has_pnl_usd = "pnl_usd" in sorted_trades[0] if sorted_trades else False

    if not has_pnl_usd:
        print("  WARNING: pnl_usd field missing -- equity curve uses pnl_pct proxy")
        # Proxy: assume $100 per trade at 1x leverage
        pnl_arr = np.array([t["pnl_pct"] / 100.0 * 100.0 for t in sorted_trades])
    else:
        pnl_arr = np.array([t["pnl_usd"] for t in sorted_trades])

    cum_pnl = np.cumsum(pnl_arr)
    equity = 10000.0 + cum_pnl
    peak = np.maximum.accumulate(equity)
    drawdown = equity - peak

    trade_nums = np.arange(1, len(sorted_trades) + 1)

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.7, 0.3],
        subplot_titles=["Equity Curve (USD)", "Drawdown (USD)"],
        vertical_spacing=0.08,
    )

    fig.add_trace(go.Scatter(
        x=trade_nums, y=equity,
        mode="lines",
        name="Equity",
        line=dict(color=COLOR_H, width=1.5),
    ), row=1, col=1)

    # Shade above/below starting equity
    fig.add_hline(y=10000.0, line_dash="dash", line_color="gray",
                  line_width=1, row=1, col=1)

    fig.add_trace(go.Scatter(
        x=trade_nums, y=drawdown,
        mode="lines",
        name="Drawdown",
        fill="tozeroy",
        line=dict(color="#e74c3c", width=1),
        fillcolor="rgba(231,76,60,0.3)",
    ), row=2, col=1)

    total_pnl = float(cum_pnl[-1]) if len(cum_pnl) > 0 else 0.0
    max_dd = float(np.min(drawdown)) if len(drawdown) > 0 else 0.0
    final_equity = 10000.0 + total_pnl

    fig.update_layout(
        title=f"Phase H Equity Curve -- Total PnL ${total_pnl:+.2f}  "
              f"Final Equity ${final_equity:.2f}  Max DD ${max_dd:.2f}",
        template=TEMPLATE,
        showlegend=False,
        xaxis2_title="Trade #",
        yaxis_title="Equity (USD)",
        yaxis2_title="Drawdown (USD)",
    )
    save(fig, "03_equity_curve.html")


# ---------------------------------------------------------------------------
# Chart 04 -- Stop Distance Distribution
# ---------------------------------------------------------------------------

def chart_04_stop_distance(h3: list) -> None:
    stop_dists = [t.get("stop_distance_pct") for t in h3
                  if t.get("stop_distance_pct") is not None]

    if not stop_dists:
        print("  WARNING: stop_distance_pct missing from all trades -- chart skipped")
        return

    stop_bps = [s * 10000 for s in stop_dists]

    # Breakdown: how many hit EXIT_1 vs others
    exit1_stop = [t.get("stop_distance_pct", 0) * 10000
                  for t in h3
                  if t.get("exit_type") == "EXIT_1" and t.get("stop_distance_pct") is not None]
    other_stop = [t.get("stop_distance_pct", 0) * 10000
                  for t in h3
                  if t.get("exit_type") != "EXIT_1" and t.get("stop_distance_pct") is not None]

    p5 = float(np.percentile(stop_bps, 5))
    p50 = float(np.median(stop_bps))
    p95 = float(np.percentile(stop_bps, 95))
    lo = float(np.percentile(stop_bps, 0.5))
    hi = float(np.percentile(stop_bps, 99.5))
    bin_size = (hi - lo) / 60

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=other_stop,
        xbins=dict(start=lo, end=hi, size=bin_size),
        name=f"Other exits (n={len(other_stop):,})",
        marker_color=COLOR_H,
        opacity=0.7,
    ))
    fig.add_trace(go.Histogram(
        x=exit1_stop,
        xbins=dict(start=lo, end=hi, size=bin_size),
        name=f"EXIT_1 hit (n={len(exit1_stop):,})",
        marker_color="#e74c3c",
        opacity=0.7,
    ))

    fig.add_vline(x=p5, line_dash="dot", line_color="gray",
                  annotation_text=f"p5={p5:.1f}bps")
    fig.add_vline(x=p50, line_dash="dash", line_color="gray",
                  annotation_text=f"p50={p50:.1f}bps")
    fig.add_vline(x=p95, line_dash="dot", line_color="gray",
                  annotation_text=f"p95={p95:.1f}bps")

    fig.update_layout(
        title=f"Stop Distance Distribution (bps)  "
              f"p5={p5:.1f}  p50={p50:.1f}  p95={p95:.1f}",
        xaxis_title="Stop Distance (bps)",
        yaxis_title="Trade Count",
        barmode="stack",
        template=TEMPLATE,
        legend=dict(x=0.7, y=0.99),
    )
    save(fig, "04_stop_distance_distribution.html")


# ---------------------------------------------------------------------------
# Chart 05 -- S-Score by Exit Type
# ---------------------------------------------------------------------------

def chart_05_s_score_by_exit(h3: list) -> None:
    exit_types = ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]

    has_s = any(t.get("s_score") is not None for t in h3)
    if not has_s:
        print("  WARNING: s_score missing -- chart skipped")
        return

    fig = go.Figure()
    for et in exit_types:
        scores = [t["s_score"] for t in h3
                  if t.get("exit_type") == et and t.get("s_score") is not None]
        if not scores:
            continue
        fig.add_trace(go.Box(
            y=scores,
            name=f"{et} (n={len(scores):,})",
            marker_color=EXIT_COLORS[et],
            boxmean=True,
            line_width=1.5,
        ))

    # All trades reference line
    all_scores = [t["s_score"] for t in h3 if t.get("s_score") is not None]
    overall_mean = float(np.mean(all_scores)) if all_scores else 0.0

    fig.add_hline(y=overall_mean, line_dash="dash", line_color="gray",
                  annotation_text=f"Overall mean {overall_mean:.3f}")

    fig.update_layout(
        title="S-Score Distribution by Exit Type (Phase H)",
        xaxis_title="Exit Type",
        yaxis_title="S Score",
        template=TEMPLATE,
        yaxis=dict(range=[0, 1.05]),
    )
    save(fig, "05_s_score_by_exit_type.html")


# ---------------------------------------------------------------------------
# Chart 06 -- Position Size Distribution
# ---------------------------------------------------------------------------

def chart_06_position_size(h3: list) -> None:
    has_size = any(t.get("position_size_usd") is not None for t in h3)
    if not has_size:
        print("  WARNING: position_size_usd missing -- chart skipped")
        return

    wins = [t["position_size_usd"] for t in h3
            if t.get("position_size_usd") is not None and t.get("pnl_pct", 0) > 0]
    losses = [t["position_size_usd"] for t in h3
              if t.get("position_size_usd") is not None and t.get("pnl_pct", 0) <= 0]

    all_sizes = wins + losses
    lo = float(np.percentile(all_sizes, 0.5))
    hi = float(np.percentile(all_sizes, 99.5))
    bin_size = (hi - lo) / 60 if hi > lo else 1.0

    median_size = float(np.median(all_sizes))
    mean_size = float(np.mean(all_sizes))

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=wins,
        xbins=dict(start=lo, end=hi, size=bin_size),
        name=f"Wins (n={len(wins):,})",
        marker_color="#2ecc71",
        opacity=0.7,
    ))
    fig.add_trace(go.Histogram(
        x=losses,
        xbins=dict(start=lo, end=hi, size=bin_size),
        name=f"Losses (n={len(losses):,})",
        marker_color="#e74c3c",
        opacity=0.7,
    ))

    fig.add_vline(x=median_size, line_dash="dash", line_color="gray",
                  annotation_text=f"median ${median_size:.0f}")
    fig.add_vline(x=mean_size, line_dash="dot", line_color="gray",
                  annotation_text=f"mean ${mean_size:.0f}")

    fig.update_layout(
        title=f"Position Size Distribution -- median ${median_size:.0f}  mean ${mean_size:.0f}",
        xaxis_title="Position Size (USD)",
        yaxis_title="Trade Count",
        barmode="stack",
        template=TEMPLATE,
        legend=dict(x=0.7, y=0.99),
    )
    save(fig, "06_position_size_distribution.html")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Phase H3 Charts")
    print("=" * 60)

    print("\nLoading trades...")
    fv22_trades = load_trades(FV22_TRADES_PATH)
    h3_trades = load_trades(H3_TRADES_PATH)

    # Quick sanity
    fv22_pnl = [t["pnl_pct"] for t in fv22_trades]
    h3_pnl = [t["pnl_pct"] for t in h3_trades]
    print(f"\n  F v2.2: n={len(fv22_pnl):,}  PF={pf(fv22_pnl):.4f}")
    print(f"  Phase H: n={len(h3_pnl):,}  PF={pf(h3_pnl):.4f}")

    # Escalation check
    h3_pf_val = pf(h3_pnl)
    if h3_pf_val < 1.5313:
        print(f"\n  ESCALATION: Phase H PF={h3_pf_val:.4f} < F v2.2 PF=1.5313")
        print("  Investigate before proceeding to H4.")

    h3_exit1_pct = sum(1 for t in h3_trades if t.get("exit_type") == "EXIT_1") / len(h3_trades)
    fv22_exit1_pct = sum(1 for t in fv22_trades if t.get("exit_type") == "EXIT_1") / len(fv22_trades)
    if h3_exit1_pct > fv22_exit1_pct:
        print(f"\n  ESCALATION: EXIT_1% increased: F v2.2={fv22_exit1_pct:.1%}  "
              f"Phase H={h3_exit1_pct:.1%}")

    # Check required H2 fields
    required_h2 = ["s_score", "position_size_usd", "stop_distance_pct", "pnl_usd"]
    missing_fields = [f for f in required_h2
                      if not any(t.get(f) is not None for t in h3_trades)]
    if missing_fields:
        print(f"\n  ESCALATION: Missing H2 fields in trade records: {missing_fields}")

    if h3_trades:
        max_loss_usd = min(
            (t.get("pnl_usd", 0) for t in h3_trades),
            default=0
        )
        if max_loss_usd < -450:
            print(f"\n  ESCALATION: Max single-trade loss ${max_loss_usd:.2f} exceeds $450 limit")

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\nWriting charts to {CHARTS_DIR}")

    chart_01_pnl_distribution(fv22_trades, h3_trades)
    chart_02_exit_breakdown(fv22_trades, h3_trades)
    chart_03_equity_curve(h3_trades)
    chart_04_stop_distance(h3_trades)
    chart_05_s_score_by_exit(h3_trades)
    chart_06_position_size(h3_trades)

    print("\nDone.")


if __name__ == "__main__":
    main()
