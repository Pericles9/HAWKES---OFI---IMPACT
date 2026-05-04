#!/usr/bin/env python3
"""Phase T — EXIT_D parameter sweep CLI.

Replays one event, iterates a (theta, tau_min) grid, writes one Plotly
chart per combo plus a sortable index.html. Caches the replay parquet so
re-runs with the same event reuse the heavy Hawkes pass.

Usage:

  python -m tools.exit_d_tuning.tune_exit_d \\
      --event ANGH_2023-11-21 \\
      --theta 0.65,0.70,0.75,0.80,0.85 \\
      --tau-min 2,4,6,8 \\
      --output results/phase_t/tuning/angh_2023-11-21/ \\
      --cache-dir results/phase_t/replay_cache/
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List

import pandas as pd

# Allow running as `python -m tools.exit_d_tuning.tune_exit_d`
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.schemas.mom_db import FILTERED_DIR
from tools.exit_d_tuning.chart import ChartSummary, make_exit_d_chart
from tools.exit_d_tuning.index import write_index
from tools.exit_d_tuning.replay import replay_event_with_intensity
from tools.exit_d_tuning.simulate import simulate_exit_d


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PER_TRADE = (
    REPO_ROOT / "results" / "phase_s" / "100_val_seed42" / "per_trade.parquet"
)


def _parse_floats(s: str, name: str, *, lo: float = -1e18,
                  hi: float = 1e18, exclusive: bool = False) -> List[float]:
    out: List[float] = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        v = float(tok)
        if exclusive:
            if not (lo < v < hi):
                raise SystemExit(
                    f"{name}={v} out of range ({lo} < value < {hi})"
                )
        else:
            if not (lo <= v <= hi):
                raise SystemExit(
                    f"{name}={v} out of range [{lo}, {hi}]"
                )
        out.append(v)
    if not out:
        raise SystemExit(f"{name} must contain at least one value")
    return out


def _resolve_event(event_str: str) -> tuple[str, str, float, Path]:
    """Parse {TICKER}_{YYYY-MM-DD} and locate the filtered/ event folder."""
    if "_" not in event_str:
        raise SystemExit(
            f"--event must be {{TICKER}}_{{YYYY-MM-DD}}, got: {event_str}"
        )
    parts = event_str.split("_")
    if len(parts) < 2:
        raise SystemExit(
            f"--event must be {{TICKER}}_{{YYYY-MM-DD}}, got: {event_str}"
        )
    ticker = "_".join(parts[:-1])
    date = parts[-1]

    pattern = f"{ticker}_{date}_*"
    matches = sorted(FILTERED_DIR.glob(pattern))
    if len(matches) == 0:
        raise SystemExit(
            f"No filtered/ folder matches {pattern}. Check ticker/date spelling."
        )
    if len(matches) > 1:
        names = "\n  ".join(m.name for m in matches)
        raise SystemExit(
            f"Multiple filtered/ folders match {pattern}:\n  {names}\n"
            f"Disambiguate by tightening the ticker."
        )
    mom_folder = matches[0]
    # mom_pct embedded in folder name; replay handles its own resolution
    mom_str = mom_folder.name.split("_")[-1]
    try:
        mom_pct = float(mom_str)
    except ValueError:
        mom_pct = 0.0
    return ticker, date, mom_pct, mom_folder


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EXIT_D parameter sweep")
    p.add_argument("--event", required=True,
                   help="{TICKER}_{YYYY-MM-DD}, e.g. ANGH_2023-11-21")
    p.add_argument("--theta", required=True,
                   help="Comma-separated thetas (each in (0, 1))")
    p.add_argument("--tau-min", required=True,
                   help="Comma-separated tau_min seconds (each > 0)")
    p.add_argument("--output", required=True,
                   help="Directory for charts + index.html")
    p.add_argument("--cache-dir", default=None,
                   help="Optional replay cache directory")
    p.add_argument("--force-recompute", action="store_true",
                   help="Bypass replay cache")
    p.add_argument("--per-trade", default=str(DEFAULT_PER_TRADE),
                   help=f"Path to per_trade.parquet (default: {DEFAULT_PER_TRADE})")
    return p.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)

    thetas = _parse_floats(args.theta, "theta", lo=0.0, hi=1.0, exclusive=True)
    tau_mins = _parse_floats(args.tau_min, "tau-min", lo=1e-9, hi=1e9, exclusive=False)

    ticker, date, mom_pct, mom_folder = _resolve_event(args.event)
    print(f"event: {ticker} {date}  (folder: {mom_folder.name})")
    print(f"theta values: {thetas}")
    print(f"tau_min values: {tau_mins}")
    print(f"grid size: {len(thetas) * len(tau_mins)} combinations")

    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else None

    # ── Load Phase S trades for this event ──
    per_trade_path = Path(args.per_trade)
    if not per_trade_path.exists():
        raise SystemExit(f"per_trade.parquet not found at {per_trade_path}")
    all_trades = pd.read_parquet(per_trade_path)
    trades = all_trades[
        (all_trades["ticker"] == ticker) & (all_trades["date"] == date)
    ].copy().reset_index(drop=True)
    if len(trades) == 0:
        raise SystemExit(
            f"No Phase S trades for {ticker} {date} in {per_trade_path}"
        )
    print(f"phase_s trades for event: {len(trades)}")

    # ── Stage timings ──
    t_replay0 = time.time()
    replay = replay_event_with_intensity(
        ticker, date, mom_folder=mom_folder,
        cache_dir=cache_dir, force_recompute=args.force_recompute,
    )
    t_replay = time.time() - t_replay0
    print(f"replay: {t_replay:.2f}s  (ticks={len(replay.timestamps_ns)})")

    summaries: List[ChartSummary] = []
    t_sim_total = 0.0
    t_chart_total = 0.0
    n_total = len(thetas) * len(tau_mins)
    n_done = 0

    for theta in thetas:
        for tau_min in tau_mins:
            n_done += 1
            t0 = time.time()
            sim = simulate_exit_d(replay, trades, theta=theta,
                                   tau_min_sec=tau_min)
            t_sim = time.time() - t0
            t_sim_total += t_sim

            chart_name = f"chart_theta{theta:.2f}_taumin{tau_min:.1f}.html"
            chart_path = output_dir / chart_name

            t1 = time.time()
            summary = make_exit_d_chart(
                replay=replay, phase_s_trades=trades,
                sim=sim, theta=theta, tau_min_sec=tau_min,
                output_path=chart_path,
            )
            t_chart = time.time() - t1
            t_chart_total += t_chart

            summaries.append(summary)
            print(
                f"[{n_done}/{n_total}] {chart_name} written  "
                f"(delta={summary.sum_delta_pnl_pct:+.2f}%, "
                f"fired {summary.n_exit_d_fired}/{summary.n_trades})"
            )

    t_idx0 = time.time()
    index_path = output_dir / "index.html"
    write_index(summaries, ticker, date, index_path)
    t_idx = time.time() - t_idx0

    print()
    print(f"index: {index_path}")
    print(f"timings:")
    print(f"  replay:       {t_replay:.2f}s")
    print(f"  simulations:  {t_sim_total:.2f}s "
          f"({1000*t_sim_total/n_total:.1f}ms / combo)")
    print(f"  charts:       {t_chart_total:.2f}s "
          f"({1000*t_chart_total/n_total:.1f}ms / combo)")
    print(f"  index:        {t_idx:.2f}s")
    print(f"  total:        "
          f"{t_replay + t_sim_total + t_chart_total + t_idx:.2f}s")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
