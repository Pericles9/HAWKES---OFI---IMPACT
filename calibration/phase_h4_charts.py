"""
Phase H4 -- Full Val Run Charts

Generates 7 standalone Plotly HTML charts and event_level_summary.json:
  01_pnl_distribution.html         -- PnL % distribution
  02_equity_curve.html             -- Equity curve + drawdown (USD)
  03_exit_breakdown.html           -- Exit type breakdown
  04_pnl_by_time_of_day.html       -- PnL by 30-min bucket (RTH + extended)
  05_pnl_by_session.html           -- PnL by session (pre/RTH/post)
  06_walk_forward_pf.html          -- Walk-forward PF distribution (3 windows)
  07_event_pnl_ranked.html         -- Event-level PnL ranked bar (top/bottom 20)

  event_level_summary.json         -- Per-event metrics

Usage:
    python calibration/phase_h4_charts.py
"""
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = pathlib.Path(__file__).resolve().parent.parent

H4_DIR = ROOT / "results" / "phase_h" / "h4_full_val"
H4_TRADES_PATH = H4_DIR / "backtest_val_trades.json"
CHARTS_DIR = H4_DIR / "charts"
EVENT_SUMMARY_PATH = H4_DIR / "event_level_summary.json"

TEMPLATE = "plotly_white"
COLOR_H = "#e67e22"
EXIT_COLORS = {
    "EXIT_1": "#e74c3c",
    "EXIT_2": "#2ecc71",
    "EXIT_3": "#3498db",
    "EXIT_4": "#9b59b6",
}

# Walk-forward windows (date boundaries) matching Phase G3 / H spec
WF_WINDOWS = [
    ("2023-11-21", "2024-02-20"),
    ("2024-02-20", "2024-05-21"),
    ("2024-05-21", "2024-08-20"),
]

# Session boundaries (seconds from midnight ET)
# Pre-market: 04:00 - 09:30 (14400 - 34200)
# RTH:        09:30 - 16:00 (34200 - 57600)
# After-hours: 16:00 - 20:00 (57600 - 72000)
SESSION_BOUNDS = [
    ("pre-market", 4 * 3600, 9 * 3600 + 30 * 60),
    ("RTH", 9 * 3600 + 30 * 60, 16 * 3600),
    ("after-hours", 16 * 3600, 20 * 3600),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_trades(path: pathlib.Path) -> list:
    if not path.exists():
        print(f"ERROR: trades file not found: {path}")
        print("Run the H4 backtest first:")
        print("  python backtest/runner.py --split val "
              "--results-dir results/phase_h/h4_full_val")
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


def win_rate(pnl_list: list) -> float:
    return sum(1 for p in pnl_list if p > 0) / len(pnl_list) if pnl_list else 0.0


def save(fig: go.Figure, name: str) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    path = CHARTS_DIR / name
    fig.write_html(str(path), include_plotlyjs=True, full_html=True)
    print(f"  Written: {path.name}  ({path.stat().st_size // 1024} KB)")


def session_label(entry_t_sec: float) -> str:
    for label, lo, hi in SESSION_BOUNDS:
        if lo <= entry_t_sec < hi:
            return label
    return "other"


def time_bucket_label(entry_t_sec: float) -> str:
    """Return 30-min bucket label as 'HH:MM'."""
    bucket_sec = int(entry_t_sec // 1800) * 1800
    h = bucket_sec // 3600
    m = (bucket_sec % 3600) // 60
    return f"{h:02d}:{m:02d}"


# ---------------------------------------------------------------------------
# Chart 01 -- PnL Distribution
# ---------------------------------------------------------------------------

def chart_01_pnl_distribution(trades: list) -> None:
    pnl_list = [t["pnl_pct"] for t in trades]
    lo = float(np.percentile(pnl_list, 1))
    hi = float(np.percentile(pnl_list, 99))
    bin_size = (hi - lo) / 80

    pf_val = pf(pnl_list)
    wr = win_rate(pnl_list)
    mean_pnl = float(np.mean(pnl_list))

    wins = [p for p in pnl_list if p > 0]
    losses = [p for p in pnl_list if p < 0]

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

    fig.add_vline(x=0, line_dash="solid", line_color="black", line_width=1)
    fig.add_vline(x=mean_pnl, line_dash="dash", line_color=COLOR_H,
                  annotation_text=f"mean {mean_pnl:.3f}%")

    fig.update_layout(
        title=f"PnL Distribution -- n={len(pnl_list):,}  PF={pf_val:.4f}  "
              f"Win%={wr:.1%}  Mean={mean_pnl:.3f}%",
        xaxis_title="PnL %",
        yaxis_title="Trade Count",
        barmode="overlay",
        template=TEMPLATE,
        legend=dict(x=0.01, y=0.99),
    )
    save(fig, "01_pnl_distribution.html")


# ---------------------------------------------------------------------------
# Chart 02 -- Equity Curve + Drawdown
# ---------------------------------------------------------------------------

def chart_02_equity_curve(trades: list) -> None:
    sorted_trades = sorted(trades, key=lambda t: (t.get("date", ""), t.get("entry_t_sec", 0)))

    has_pnl_usd = sorted_trades and "pnl_usd" in sorted_trades[0]
    if has_pnl_usd:
        pnl_arr = np.array([t["pnl_usd"] for t in sorted_trades])
    else:
        print("  WARNING: pnl_usd missing -- proxy using pnl_pct * $100")
        pnl_arr = np.array([t["pnl_pct"] / 100.0 * 100.0 for t in sorted_trades])

    cum_pnl = np.cumsum(pnl_arr)
    equity = 10000.0 + cum_pnl
    peak = np.maximum.accumulate(equity)
    drawdown = equity - peak

    trade_nums = np.arange(1, len(sorted_trades) + 1)
    total_pnl = float(cum_pnl[-1]) if len(cum_pnl) > 0 else 0.0
    max_dd = float(np.min(drawdown)) if len(drawdown) > 0 else 0.0
    final_equity = 10000.0 + total_pnl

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

    fig.update_layout(
        title=f"Phase H4 Equity Curve -- Total PnL ${total_pnl:+.2f}  "
              f"Final ${final_equity:.2f}  Max DD ${max_dd:.2f}",
        template=TEMPLATE,
        showlegend=False,
        xaxis2_title="Trade #",
        yaxis_title="Equity (USD)",
        yaxis2_title="Drawdown (USD)",
    )
    save(fig, "02_equity_curve.html")


# ---------------------------------------------------------------------------
# Chart 03 -- Exit Breakdown
# ---------------------------------------------------------------------------

def chart_03_exit_breakdown(trades: list) -> None:
    exit_types = ["EXIT_1", "EXIT_2", "EXIT_3", "EXIT_4"]
    total = len(trades)
    counts = {e: sum(1 for t in trades if t.get("exit_type") == e) for e in exit_types}

    pnl_by_exit = {e: [t["pnl_pct"] for t in trades if t.get("exit_type") == e]
                   for e in exit_types}

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Exit Type Share (% of trades)", "Median PnL % by Exit Type"],
        horizontal_spacing=0.12,
    )

    # Share bar (col 1)
    pcts = [counts[e] / total * 100 if total > 0 else 0 for e in exit_types]
    fig.add_trace(go.Bar(
        x=exit_types,
        y=pcts,
        marker_color=[EXIT_COLORS[e] for e in exit_types],
        text=[f"{counts[e]:,} ({p:.1f}%)" for e, p in zip(exit_types, pcts)],
        textposition="outside",
        name="Exit share",
        showlegend=False,
    ), row=1, col=1)

    # Median PnL bar (col 2)
    medians = [float(np.median(pnl_by_exit[e])) if pnl_by_exit[e] else 0.0
               for e in exit_types]
    fig.add_trace(go.Bar(
        x=exit_types,
        y=medians,
        marker_color=[EXIT_COLORS[e] for e in exit_types],
        text=[f"{m:.3f}%" for m in medians],
        textposition="outside",
        name="Median PnL %",
        showlegend=False,
    ), row=1, col=2)

    fig.update_layout(
        title=f"Exit Breakdown -- n={total:,}  PF={pf([t['pnl_pct'] for t in trades]):.4f}",
        template=TEMPLATE,
        yaxis_title="% of Trades",
        yaxis2_title="Median PnL %",
    )
    save(fig, "03_exit_breakdown.html")


# ---------------------------------------------------------------------------
# Chart 04 -- PnL by Time of Day (30-min buckets)
# ---------------------------------------------------------------------------

def chart_04_pnl_by_time_of_day(trades: list) -> None:
    bucket_data: dict = defaultdict(list)
    for t in trades:
        tod = t.get("entry_t_sec") or t.get("time_of_day_sec")
        if tod is None:
            continue
        label = time_bucket_label(float(tod))
        bucket_data[label].append(t["pnl_pct"])

    if not bucket_data:
        print("  WARNING: entry_t_sec missing -- time-of-day chart skipped")
        return

    sorted_buckets = sorted(bucket_data.keys())
    n_trades = [len(bucket_data[b]) for b in sorted_buckets]
    median_pnl = [float(np.median(bucket_data[b])) for b in sorted_buckets]
    pf_vals = [pf(bucket_data[b]) for b in sorted_buckets]

    # Color by RTH vs extended
    def bucket_color(label: str) -> str:
        h, m = map(int, label.split(":"))
        secs = h * 3600 + m * 60
        if 9 * 3600 + 30 * 60 <= secs < 16 * 3600:
            return "#2980b9"   # RTH blue
        return COLOR_H         # extended orange

    colors = [bucket_color(b) for b in sorted_buckets]

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.6, 0.4],
        subplot_titles=["Median PnL % by 30-Min Bucket", "Trade Count"],
        vertical_spacing=0.1,
    )

    fig.add_trace(go.Bar(
        x=sorted_buckets, y=median_pnl,
        marker_color=colors,
        name="Median PnL %",
        text=[f"{v:.3f}%" for v in median_pnl],
        textposition="outside",
    ), row=1, col=1)

    fig.add_hline(y=0, line_dash="solid", line_color="black", line_width=1, row=1, col=1)

    fig.add_trace(go.Bar(
        x=sorted_buckets, y=n_trades,
        marker_color=colors,
        name="N Trades",
        showlegend=False,
    ), row=2, col=1)

    # Legend annotation
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="markers",
        marker=dict(color="#2980b9", size=10, symbol="square"),
        name="RTH (09:30-16:00)",
        showlegend=True,
    ))
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="markers",
        marker=dict(color=COLOR_H, size=10, symbol="square"),
        name="Extended",
        showlegend=True,
    ))

    fig.update_layout(
        title="PnL by Time of Day (30-Min Buckets)",
        template=TEMPLATE,
        xaxis2_title="Time (ET)",
        yaxis_title="Median PnL %",
        yaxis2_title="Trade Count",
        legend=dict(x=0.01, y=0.99),
    )
    save(fig, "04_pnl_by_time_of_day.html")


# ---------------------------------------------------------------------------
# Chart 05 -- PnL by Session
# ---------------------------------------------------------------------------

def chart_05_pnl_by_session(trades: list) -> None:
    session_data: dict = defaultdict(list)
    for t in trades:
        tod = t.get("entry_t_sec") or t.get("time_of_day_sec")
        if tod is None:
            sess = "unknown"
        else:
            sess = session_label(float(tod))
        session_data[sess].append(t["pnl_pct"])

    sessions = ["pre-market", "RTH", "after-hours", "other", "unknown"]
    sessions = [s for s in sessions if session_data.get(s)]

    n_trades = [len(session_data[s]) for s in sessions]
    pf_vals = [pf(session_data[s]) for s in sessions]
    wr_vals = [win_rate(session_data[s]) * 100 for s in sessions]
    mean_pnl = [float(np.mean(session_data[s])) for s in sessions]

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=["Trade Count", "Profit Factor", "Win Rate (%)", "Mean PnL %"],
        vertical_spacing=0.15,
        horizontal_spacing=0.1,
    )
    ses_colors = ["#e67e22", "#2980b9", "#9b59b6", "#95a5a6", "#7f8c8d"]

    def bar(values, row, col, ylabel=None, fmt=None):
        texts = [f"{v:.2f}" if fmt == "f" else f"{v:,.0f}" if fmt == "i" else f"{v:.3f}%"
                 for v in values]
        fig.add_trace(go.Bar(
            x=sessions, y=values,
            marker_color=ses_colors[:len(sessions)],
            text=texts,
            textposition="outside",
            showlegend=False,
        ), row=row, col=col)

    bar(n_trades, 1, 1, fmt="i")
    bar(pf_vals, 1, 2, fmt="f")
    bar(wr_vals, 2, 1)
    bar(mean_pnl, 2, 2)

    fig.update_layout(
        title="PnL by Session",
        template=TEMPLATE,
    )
    save(fig, "05_pnl_by_session.html")


# ---------------------------------------------------------------------------
# Chart 06 -- Walk-Forward PF Distribution
# ---------------------------------------------------------------------------

def chart_06_walk_forward_pf(trades: list) -> None:
    """Bootstrap PF distribution within each walk-forward window."""
    N_BOOTSTRAP = 500
    rng = np.random.default_rng(42)

    fig = go.Figure()
    colors = ["#2980b9", "#e67e22", "#2ecc71"]

    for idx, (start_date, end_date) in enumerate(WF_WINDOWS):
        window_trades = [t for t in trades
                         if start_date <= t.get("date", "") < end_date]
        if len(window_trades) < 30:
            print(f"  WARNING: WF window {start_date}-{end_date}: only {len(window_trades)} trades")
            continue

        pnl_arr = np.array([t["pnl_pct"] for t in window_trades])
        n = len(pnl_arr)

        # Bootstrap PF
        boot_pfs = []
        for _ in range(N_BOOTSTRAP):
            sample = rng.choice(pnl_arr, size=n, replace=True)
            gw = float(np.sum(sample[sample > 0]))
            gl = float(abs(np.sum(sample[sample < 0])))
            boot_pfs.append(gw / gl if gl > 0 else float("inf"))

        boot_pfs_arr = np.array([v for v in boot_pfs if np.isfinite(v)])
        p5 = float(np.percentile(boot_pfs_arr, 5))
        p50 = float(np.percentile(boot_pfs_arr, 50))
        p95 = float(np.percentile(boot_pfs_arr, 95))

        fig.add_trace(go.Box(
            y=boot_pfs_arr,
            name=f"{start_date[:7]} to {end_date[:7]}<br>n={n}  p5={p5:.3f}  p50={p50:.3f}",
            marker_color=colors[idx % len(colors)],
            boxmean=True,
            line_width=1.5,
        ))

    fig.add_hline(y=1.0, line_dash="dash", line_color="#e74c3c",
                  annotation_text="PF=1.0", line_width=1.5)
    fig.add_hline(y=1.3, line_dash="dot", line_color="gray",
                  annotation_text="PF=1.3 threshold")

    fig.update_layout(
        title="Walk-Forward PF Distribution (Bootstrap, n=500)",
        yaxis_title="Profit Factor",
        template=TEMPLATE,
        yaxis=dict(range=[0, max(3.0, 1.0)]),
    )
    save(fig, "06_walk_forward_pf.html")


# ---------------------------------------------------------------------------
# Chart 07 -- Event-Level PnL Ranked (Top/Bottom 20)
# ---------------------------------------------------------------------------

def chart_07_event_pnl_ranked(trades: list) -> dict:
    """Build event-level summary and plot top/bottom 20 events by total PnL."""
    event_data: dict = defaultdict(lambda: {
        "trades": [],
        "pnl_pct_list": [],
        "pnl_usd_list": [],
    })

    for t in trades:
        eid = t.get("event_id") or t.get("ticker", "unknown") + "_" + t.get("date", "")
        event_data[eid]["trades"].append(t)
        event_data[eid]["pnl_pct_list"].append(t["pnl_pct"])
        if t.get("pnl_usd") is not None:
            event_data[eid]["pnl_usd_list"].append(t["pnl_usd"])

    event_summary = {}
    for eid, d in event_data.items():
        pnl_list = d["pnl_pct_list"]
        usd_list = d["pnl_usd_list"]
        t_sample = d["trades"][0]
        event_summary[eid] = {
            "event_id": eid,
            "ticker": t_sample.get("ticker", ""),
            "date": t_sample.get("date", ""),
            "n_trades": len(pnl_list),
            "profit_factor": round(pf(pnl_list), 4),
            "win_rate": round(win_rate(pnl_list), 4),
            "mean_pnl_pct": round(float(np.mean(pnl_list)), 4),
            "total_pnl_pct": round(float(np.sum(pnl_list)), 4),
            "total_pnl_usd": round(float(np.sum(usd_list)), 4) if usd_list else None,
        }

    # Sort by total_pnl_usd or total_pnl_pct
    use_usd = any(v["total_pnl_usd"] is not None for v in event_summary.values())
    sort_key = "total_pnl_usd" if use_usd else "total_pnl_pct"
    label = "Total PnL (USD)" if use_usd else "Total PnL %"

    sorted_events = sorted(event_summary.values(), key=lambda x: x[sort_key] or 0, reverse=True)
    top20 = sorted_events[:20]
    bot20 = sorted_events[-20:]

    all_display = top20 + list(reversed(bot20))
    eids = [f"{e['ticker']} {e['date']}" for e in all_display]
    vals = [e[sort_key] or 0 for e in all_display]
    colors = ["#2ecc71" if v >= 0 else "#e74c3c" for v in vals]

    n_total = len(sorted_events)
    n_pos = sum(1 for e in sorted_events if (e[sort_key] or 0) > 0)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=eids,
        y=vals,
        marker_color=colors,
        text=[f"{v:.2f}" for v in vals],
        textposition="outside",
        name=label,
    ))

    fig.add_hline(y=0, line_dash="solid", line_color="black", line_width=1)

    fig.update_layout(
        title=f"Event PnL Ranked (Top/Bottom 20 of {n_total} events)  "
              f"{n_pos}/{n_total} events profitable",
        xaxis_title="Event",
        yaxis_title=label,
        template=TEMPLATE,
        xaxis_tickangle=-45,
        showlegend=False,
        margin=dict(b=120),
    )
    save(fig, "07_event_pnl_ranked.html")

    # Write event_level_summary.json
    EVENT_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EVENT_SUMMARY_PATH, "w") as f:
        json.dump(list(event_summary.values()), f, indent=2)
    print(f"  Written: event_level_summary.json  ({len(event_summary)} events)")

    return event_summary


# ---------------------------------------------------------------------------
# Escalation Checks
# ---------------------------------------------------------------------------

def run_escalation_checks(trades: list, event_summary: dict) -> None:
    print("\nEscalation checks:")

    # PF < 1.30
    pnl_list = [t["pnl_pct"] for t in trades]
    overall_pf = pf(pnl_list)
    if overall_pf < 1.30:
        print(f"  ESCALATION: Overall PF={overall_pf:.4f} < 1.30 threshold")
    else:
        print(f"  OK: Overall PF={overall_pf:.4f}")

    # Walk-forward: any window 5th pct < 1.0
    N_BOOTSTRAP = 500
    rng = np.random.default_rng(42)
    for start_date, end_date in WF_WINDOWS:
        wt = [t for t in trades if start_date <= t.get("date", "") < end_date]
        if len(wt) < 30:
            continue
        pa = np.array([t["pnl_pct"] for t in wt])
        boot_pfs = []
        for _ in range(N_BOOTSTRAP):
            s = rng.choice(pa, size=len(pa), replace=True)
            gw = float(np.sum(s[s > 0]))
            gl = float(abs(np.sum(s[s < 0])))
            boot_pfs.append(gw / gl if gl > 0 else float("inf"))
        p5 = float(np.percentile([v for v in boot_pfs if np.isfinite(v)], 5))
        if p5 < 1.0:
            print(f"  ESCALATION: WF {start_date}-{end_date} 5th pct PF={p5:.4f} < 1.0")
        else:
            print(f"  OK: WF {start_date}-{end_date} 5th pct PF={p5:.4f}")

    print("  Escalation checks complete.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Phase H4 Charts")
    print("=" * 60)

    print("\nLoading trades...")
    trades = load_trades(H4_TRADES_PATH)

    pnl_list = [t["pnl_pct"] for t in trades]
    overall_pf = pf(pnl_list)
    wr = win_rate(pnl_list)
    print(f"\n  Phase H4: n={len(trades):,}  PF={overall_pf:.4f}  Win%={wr:.1%}")

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\nWriting charts to {CHARTS_DIR}")

    chart_01_pnl_distribution(trades)
    chart_02_equity_curve(trades)
    chart_03_exit_breakdown(trades)
    chart_04_pnl_by_time_of_day(trades)
    chart_05_pnl_by_session(trades)
    chart_06_walk_forward_pf(trades)
    event_summary = chart_07_event_pnl_ranked(trades)

    run_escalation_checks(trades, event_summary)

    print("\nDone.")


if __name__ == "__main__":
    main()
