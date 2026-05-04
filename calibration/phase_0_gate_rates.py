"""
Phase 0 — Gate Pass Rate Analysis (BLOCKING)

Runs the complete Phase 0 analysis per spec:
  1. Apply setup filter (Gate 1) to the full historical event catalog
  2. Proxy Gate 2: intensity threshold (peak 1-min count >= 5x median)
  3. Proxy Gate 3: basic OFI + spread on filtered universe
  4. Compute marginal pass rates: Gate 1 -> +Gate 2 -> +Gate 3
  5. Make gate architecture decision (AND >=150, scoring 75-149, stop <75)
  6. Generate visual deliverables

HPC: multiprocessing.Pool(10 workers), vectorized gates (numpy bincount),
     checkpoint/resume via incremental CSV.

Usage:
    cd d:\\Mom_db\\hawkes-ofi-impact
    python -m calibration.phase_0_gate_rates [--resume]
"""
from __future__ import annotations

import csv
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from numba import njit

# ── Project imports ─────────────────────────────────────────────────────

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.schemas.mom_db import FILTERED_DIR, CONFIG_DIR, NS_PER_SECOND
from data.loaders.trades import (
    list_events,
    load_trades,
    _session_ns_bounds,
)
from data.loaders.quotes import load_quotes
from core.filters.setup_filter import (
    run_setup_filter,
    compute_lookback_low,
)


# ── Logging ─────────────────────────────────────────────────────────────

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "phase_0.log", mode="a"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ── Gate parameters ─────────────────────────────────────────────────────

GATE2_INTENSITY_MULTIPLE = 5.0
GATE3_OFI_THRESHOLD = 0.30


# ── JIT-compiled Lee-Ready (vectorized, stateful tick test) ─────────────

@njit(cache=True)
def _lee_ready_signs(trade_px, trade_ts, quote_mid, quote_ts):
    """Lee-Ready classification: trade price vs. prevailing mid.

    Uses searchsorted-style advancement of quote pointer.
    Returns int8 array of signs (+1 buy, -1 sell).
    """
    n = len(trade_ts)
    signs = np.empty(n, dtype=np.int8)
    q_idx = 0
    last_sign = np.int8(1)
    nq = len(quote_ts)

    for i in range(n):
        # Advance quote pointer to most recent quote <= trade time
        while q_idx < nq - 1 and quote_ts[q_idx + 1] <= trade_ts[i]:
            q_idx += 1

        if q_idx < nq:
            mid = quote_mid[q_idx]
            if mid > 0.0:
                if trade_px[i] > mid:
                    last_sign = np.int8(1)
                elif trade_px[i] < mid:
                    last_sign = np.int8(-1)
                # else: keep last_sign (tick test)
        signs[i] = last_sign

    return signs


@njit(cache=True)
def _tick_test_signs(prices):
    """Tick test fallback when no quotes available."""
    n = len(prices)
    signs = np.empty(n, dtype=np.int8)
    signs[0] = np.int8(1)
    for i in range(1, n):
        if prices[i] > prices[i - 1]:
            signs[i] = np.int8(1)
        elif prices[i] < prices[i - 1]:
            signs[i] = np.int8(-1)
        else:
            signs[i] = signs[i - 1]
    return signs


# ── Vectorized Gate 2 ──────────────────────────────────────────────────

def proxy_gate2(
    timestamps: np.ndarray,
    session_start_ns: int,
    session_end_ns: int,
) -> tuple[bool, float]:
    """Proxy Gate 2: peak 1-min trade count >= 5x median.

    Fully vectorized via numpy integer division + bincount.
    """
    mask = (timestamps >= session_start_ns) & (timestamps <= session_end_ns)
    ts = timestamps[mask]
    if len(ts) < 30:
        return False, 0.0

    bar_ns = 60 * NS_PER_SECOND
    n_bars = int((session_end_ns - session_start_ns) / bar_ns) + 1

    # Vectorized binning — no Python loop
    bar_indices = ((ts - session_start_ns) // bar_ns).astype(np.intp)
    np.clip(bar_indices, 0, n_bars - 1, out=bar_indices)
    counts = np.bincount(bar_indices, minlength=n_bars)

    active = counts[counts > 0]
    if len(active) < 5:
        return False, 0.0

    median_rate = float(np.median(active))
    if median_rate <= 0:
        return False, 0.0

    ratio = float(np.max(active)) / median_rate
    return ratio >= GATE2_INTENSITY_MULTIPLE, ratio


# ── Vectorized Gate 3 ──────────────────────────────────────────────────

def proxy_gate3(
    trade_ts: np.ndarray,
    trade_px: np.ndarray,
    trade_sz: np.ndarray,
    quote_ts: np.ndarray | None,
    bid_px: np.ndarray | None,
    ask_px: np.ndarray | None,
    session_start_ns: int,
    session_end_ns: int,
) -> tuple[bool, float]:
    """Proxy Gate 3: peak 10-sec OFI normalized by spread.

    Vectorized via cumulative signed volume + index lookup.
    """
    tmask = (trade_ts >= session_start_ns) & (trade_ts <= session_end_ns)
    ts = trade_ts[tmask]
    px = trade_px[tmask]
    sz = trade_sz[tmask]
    if len(ts) < 30:
        return False, 0.0

    # Sign trades
    median_spread = 0.01
    if quote_ts is not None and len(quote_ts) > 0:
        qmask = (quote_ts >= session_start_ns) & (quote_ts <= session_end_ns)
        qts = quote_ts[qmask]
        bp = bid_px[qmask]
        ap = ask_px[qmask]
        if len(qts) > 0:
            mid = (bp + ap) / 2.0
            spread = ap - bp
            pos_spread = spread[spread > 0]
            median_spread = float(np.median(pos_spread)) if len(pos_spread) > 0 else 0.01
            signs = _lee_ready_signs(px, ts, mid, qts)
        else:
            signs = _tick_test_signs(px)
    else:
        signs = _tick_test_signs(px)

    signed_vol = signs.astype(np.float64) * sz.astype(np.float64)

    # Vectorized 10-second sliding window via cumsum + searchsorted
    cumvol = np.cumsum(signed_vol)
    window_ns = 10 * NS_PER_SECOND

    # For each trade i, find the first trade j where ts[j] >= ts[i] - window_ns
    window_starts = np.searchsorted(ts, ts - window_ns, side="left")

    # OFI in window [window_starts[i], i] = cumvol[i] - cumvol[window_starts[i]-1]
    ofi_windows = cumvol - np.where(window_starts > 0, cumvol[window_starts - 1], 0.0)

    best_ofi = float(np.max(np.abs(ofi_windows)))

    # Normalize by median spread and mean trade size
    mean_size = float(np.mean(sz.astype(np.float64)))
    if mean_size > 0 and median_spread > 0:
        normalized = best_ofi / (mean_size * median_spread * 10_000)
    else:
        normalized = 0.0

    return normalized >= GATE3_OFI_THRESHOLD, normalized


# ── Per-event processing ────────────────────────────────────────────────

CSV_HEADER = [
    "ticker", "date", "mom_pct", "n_trades", "n_bars",
    "gate1", "psi", "mean_q_tilde", "weakest_signal",
    "gate2", "gate2_ratio", "gate3", "gate3_ofi",
    "triple_and", "error",
]


def _process_one(event: dict) -> dict:
    """Process a single event through all three gates.

    Returns a flat dict suitable for CSV output. Designed to run in
    a worker process — all imports happen at module level.
    """
    ticker = event["ticker"]
    date = event["date"]
    mom = event["mom_pct"]

    row = {
        "ticker": ticker, "date": date, "mom_pct": mom,
        "n_trades": 0, "n_bars": 0,
        "gate1": False, "psi": False, "mean_q_tilde": 0.0,
        "weakest_signal": "", "gate2": False, "gate2_ratio": 0.0,
        "gate3": False, "gate3_ofi": 0.0, "triple_and": False, "error": "",
    }

    try:
        td = load_trades(ticker, date, mom, session_filter=False)
        row["n_trades"] = td.n_trades

        if td.n_trades < 30:
            row["weakest_signal"] = "insufficient_trades"
            return row

        start_ns, end_ns = _session_ns_bounds(date)

        # ψ lookback
        event_midnight_ns = start_ns - 4 * 3600 * NS_PER_SECOND
        lookback_low = compute_lookback_low(
            td.timestamps, td.prices, event_midnight_ns
        )
        sess_mask = (td.timestamps >= start_ns) & (td.timestamps <= end_ns)
        sess_prices = td.prices[sess_mask]
        event_close = float(sess_prices[-1]) if len(sess_prices) > 0 else 0.0

        # Gate 1: Setup filter
        sfr = run_setup_filter(
            td.timestamps, td.prices, td.sizes,
            start_ns, end_ns,
            lookback_low=lookback_low if lookback_low > 0 else None,
            event_close=event_close if event_close > 0 else None,
        )
        row["n_bars"] = sfr.n_bars
        row["gate1"] = sfr.passes
        row["psi"] = sfr.psi_passes
        row["mean_q_tilde"] = round(sfr.mean_q_tilde, 4)
        row["weakest_signal"] = sfr.weakest_signal

        # Gate 2: Intensity proxy (vectorized)
        g2_pass, g2_ratio = proxy_gate2(td.timestamps, start_ns, end_ns)
        row["gate2"] = g2_pass
        row["gate2_ratio"] = round(g2_ratio, 2)

        # Gate 3: OFI proxy (vectorized)
        g3_pass, g3_ofi = False, 0.0
        quote_ts, bp, ap = None, None, None
        if event.get("has_quotes", False):
            try:
                qd = load_quotes(ticker, date, mom, session_filter=False)
                quote_ts = qd.timestamps
                bp = qd.bid_prices
                ap = qd.ask_prices
            except Exception:
                pass

        g3_pass, g3_ofi = proxy_gate3(
            td.timestamps, td.prices, td.sizes,
            quote_ts, bp, ap,
            start_ns, end_ns,
        )
        row["gate3"] = g3_pass
        row["gate3_ofi"] = round(g3_ofi, 4)
        row["triple_and"] = sfr.passes and g2_pass and g3_pass

    except Exception as e:
        row["error"] = str(e)[:200]
        row["weakest_signal"] = "error"

    return row


# ── Visualization ───────────────────────────────────────────────────────

def _plot_marginal_pass_rates(rows: list[dict], output_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    total = len(rows)
    g1 = sum(1 for r in rows if r["gate1"])
    g1_g2 = sum(1 for r in rows if r["gate1"] and r["gate2"])
    triple = sum(1 for r in rows if r["triple_and"])

    labels = [
        f"Total catalog\n(n={total})",
        f"Gate 1: Setup Filter\n(n={g1})",
        f"Gates 1+2: +Intensity\n(n={g1_g2})",
        f"Gates 1+2+3: Triple-AND\n(n={triple})",
    ]
    counts = [total, g1, g1_g2, triple]
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#F44336"]

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(range(len(labels)), counts, color=colors, edgecolor="black", linewidth=0.5)

    for bar, count in zip(bars, counts):
        pct = count / total * 100 if total > 0 else 0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.02,
            f"{count}\n({pct:.1f}%)",
            ha="center", va="bottom", fontsize=11, fontweight="bold",
        )

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Event Count", fontsize=12)
    ax.set_title("Phase 0 — Marginal Gate Pass Rates", fontsize=14, fontweight="bold")
    ax.set_ylim(0, max(counts) * 1.25)
    ax.grid(axis="y", alpha=0.3)

    if triple >= 150:
        decision = "AND gate (>=150 events)"
        dec_color = "#4CAF50"
    elif triple >= 75:
        decision = "Scoring gate (75-149 events)"
        dec_color = "#FF9800"
    else:
        decision = "STOP — insufficient events (<75)"
        dec_color = "#F44336"

    ax.text(
        0.98, 0.95, f"Gate decision: {decision}",
        transform=ax.transAxes, ha="right", va="top",
        fontsize=12, fontweight="bold", color=dec_color,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=dec_color),
    )

    fig.tight_layout()
    fig.savefig(output_dir / "phase0_marginal_pass_rates.png", dpi=150)
    plt.close(fig)
    log.info(f"Saved marginal pass rates chart")


def _plot_timeline_scatter(rows: list[dict], output_dir: Path, max_events: int = 30):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g1_events = [r for r in rows if r["gate1"]]
    if not g1_events:
        log.warning("No Gate 1 passing events — skipping timeline scatter.")
        return

    rng = np.random.default_rng(42)
    if len(g1_events) > max_events:
        indices = rng.choice(len(g1_events), max_events, replace=False)
        indices.sort()
        g1_events = [g1_events[i] for i in indices]

    fig, ax = plt.subplots(figsize=(14, 8))

    for i, ev in enumerate(g1_events):
        label = f"{ev['ticker']} {ev['date']}"
        is_triple = ev["triple_and"]
        color = "#F44336" if is_triple else "#90CAF9"
        marker = "D" if is_triple else "o"
        size = 80 if is_triple else 40

        ax.scatter(
            ev["mean_q_tilde"], i,
            c=color, marker=marker, s=size, edgecolors="black", linewidth=0.5,
            zorder=3,
        )
        ax.text(ev["mean_q_tilde"] + 0.02, i, label, fontsize=7, va="center")

    ax.axvline(x=0.65, color="red", linestyle="--", linewidth=1, alpha=0.7, label="Q threshold = 0.65")
    ax.set_xlabel("Mean Q-tilde", fontsize=12)
    ax.set_ylabel("Event", fontsize=12)
    ax.set_title(
        f"Phase 0 — Setup-Filtered Events (n={len(g1_events)})\n"
        "D = Triple-AND pass, o = Setup-only",
        fontsize=13, fontweight="bold",
    )
    ax.legend(fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "phase0_timeline_scatter.png", dpi=150)
    plt.close(fig)
    log.info("Saved timeline scatter")


def _plot_weakest_signals(rows: list[dict], output_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from collections import Counter

    skip = {"error", "insufficient_trades", "insufficient_bars", ""}
    fails = [r for r in rows if not r["gate1"] and r["weakest_signal"] not in skip]
    if not fails:
        return

    counts = Counter(r["weakest_signal"] for r in fails)
    labels = list(counts.keys())
    values = list(counts.values())
    colors_map = {"range": "#E91E63", "volume": "#2196F3", "thinness": "#FF9800", "body": "#4CAF50"}
    colors = [colors_map.get(l, "#9E9E9E") for l in labels]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.pie(values, labels=labels, colors=colors, autopct="%1.1f%%", startangle=90)
    ax.set_title("Weakest Filter Signal Among Failing Events", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "phase0_weakest_signals.png", dpi=150)
    plt.close(fig)
    log.info("Saved weakest signals chart")


# ── Checkpoint helpers ──────────────────────────────────────────────────

def _load_checkpoint(csv_path: Path) -> set[str]:
    """Return set of 'ticker_date_mom' keys already processed."""
    done = set()
    if csv_path.exists():
        with open(csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = f"{row['ticker']}_{row['date']}_{row['mom_pct']}"
                done.add(key)
    return done


def _append_rows(csv_path: Path, rows: list[dict]):
    """Append rows to checkpoint CSV. Creates file with header if needed."""
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def _load_all_rows(csv_path: Path) -> list[dict]:
    """Load all results from checkpoint CSV."""
    rows = []
    if csv_path.exists():
        with open(csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Convert types
                row["n_trades"] = int(row["n_trades"])
                row["n_bars"] = int(row["n_bars"])
                row["gate1"] = row["gate1"] == "True"
                row["psi"] = row["psi"] == "True"
                row["mean_q_tilde"] = float(row["mean_q_tilde"])
                row["gate2"] = row["gate2"] == "True"
                row["gate2_ratio"] = float(row["gate2_ratio"])
                row["gate3"] = row["gate3"] == "True"
                row["gate3_ofi"] = float(row["gate3_ofi"])
                row["triple_and"] = row["triple_and"] == "True"
                rows.append(row)
    return rows


# ── Main ────────────────────────────────────────────────────────────────

# Pool workers need Numba warmed up; forked processes inherit compiled caches
# so warmup is done once in main before forking.

def _warmup_numba():
    """Trigger Numba JIT compilation with dummy data before forking workers."""
    from core.filters.setup_filter import _build_1min_bars, _compute_setup_signals, _check_sustained
    dummy_ts = np.array([0, 60_000_000_000, 120_000_000_000], dtype=np.int64)
    dummy_px = np.array([1.0, 1.1, 1.0])
    dummy_sz = np.array([100, 200, 100], dtype=np.int64)
    _build_1min_bars(dummy_ts, dummy_px, dummy_sz, 0, 180_000_000_000)
    o = np.array([1.0, 1.0])
    h = np.array([1.1, 1.1])
    l = np.array([0.9, 0.9])
    c = np.array([1.05, 1.05])
    v = np.array([100, 200], dtype=np.int64)
    dv = np.array([100.0, 200.0])
    _compute_setup_signals(o, h, l, c, v, dv)
    qt = np.array([0.7, 0.8])
    _check_sustained(qt, 0.65, 2, 65, 0.75)

    dummy_px2 = np.array([1.0, 1.1, 0.9, 1.0], dtype=np.float64)
    dummy_ts2 = np.array([0, 1, 2, 3], dtype=np.int64)
    dummy_mid = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    dummy_qts = np.array([0, 1, 2], dtype=np.int64)
    _lee_ready_signs(dummy_px2, dummy_ts2, dummy_mid, dummy_qts)
    _tick_test_signs(dummy_px2)


def main():
    resume = "--resume" in sys.argv

    log.info("=" * 70)
    log.info("Phase 0 — Gate Pass Rate Analysis (HPC: 10 workers)")
    log.info("=" * 70)

    output_dir = Path(__file__).resolve().parent.parent / "results" / "phase_0"
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "phase_0_events.csv"

    # Warm up Numba before forking workers
    log.info("Warming up Numba JIT...")
    _warmup_numba()
    log.info("Numba warm-up complete")

    # List all valid events
    log.info("Scanning event catalog...")
    events = list_events(min_mom=50.0, require_date=True)
    log.info(f"Found {len(events)} dated events with trades (mom >= 50%%)")

    if not events:
        log.error("No events found. Check FILTERED_DIR path.")
        sys.exit(1)

    # Resume: skip already-processed events
    if resume:
        done_keys = _load_checkpoint(csv_path)
        remaining = [
            e for e in events
            if f"{e['ticker']}_{e['date']}_{e['mom_pct']}" not in done_keys
        ]
        log.info(f"Resume mode: {len(done_keys)} already done, {len(remaining)} remaining")
    else:
        remaining = events
        if csv_path.exists():
            csv_path.unlink()

    # Process with multiprocessing pool — 10 workers per HPC spec
    N_WORKERS = 10
    CHECKPOINT_INTERVAL = 100  # flush to disk every N events

    t_start = time.time()
    processed = 0
    total_remaining = len(remaining)

    if total_remaining > 0:
        log.info(f"Processing {total_remaining} events with {N_WORKERS} workers...")

        # Single Pool for the entire run — each worker warms up Numba once
        # via the initializer. maxtasksperchild prevents memory leaks.
        with Pool(
            processes=N_WORKERS,
            initializer=_warmup_numba,
            maxtasksperchild=200,
        ) as pool:
            batch_buffer = []
            for result in pool.imap_unordered(_process_one, remaining, chunksize=4):
                batch_buffer.append(result)
                processed += 1

                if len(batch_buffer) >= CHECKPOINT_INTERVAL:
                    _append_rows(csv_path, batch_buffer)
                    errors_batch = sum(1 for r in batch_buffer if r["error"])
                    elapsed = time.time() - t_start
                    rate = processed / elapsed if elapsed > 0 else 0
                    log.info(
                        f"  Checkpoint: {processed}/{total_remaining} "
                        f"({rate:.1f} events/sec) "
                        f"[{errors_batch} errors in batch]"
                    )
                    batch_buffer = []

            # Flush remaining
            if batch_buffer:
                _append_rows(csv_path, batch_buffer)
                elapsed = time.time() - t_start
                rate = processed / elapsed if elapsed > 0 else 0
                log.info(
                    f"  Final checkpoint: {processed}/{total_remaining} "
                    f"({rate:.1f} events/sec)"
                )

    elapsed = time.time() - t_start
    log.info(f"Processing complete: {processed} events in {elapsed:.1f}s "
             f"({processed / elapsed:.1f} events/sec)" if elapsed > 0 else "")

    # Load all results (including resumed ones)
    rows = _load_all_rows(csv_path)

    # ── Summary statistics ──────────────────────────────────────────────
    total = len(rows)
    n_errors = sum(1 for r in rows if r["error"])
    n_psi_fail = sum(1 for r in rows if not r["psi"])
    n_gate1 = sum(1 for r in rows if r["gate1"])
    n_gate2 = sum(1 for r in rows if r["gate2"])
    n_gate3 = sum(1 for r in rows if r["gate3"])
    n_g1_g2 = sum(1 for r in rows if r["gate1"] and r["gate2"])
    n_triple = sum(1 for r in rows if r["triple_and"])

    log.info("")
    log.info("=" * 70)
    log.info("PHASE 0 RESULTS")
    log.info("=" * 70)
    log.info(f"Total events processed:       {total}")
    log.info(f"  Errors:                      {n_errors}")
    log.info(f"  psi failures (data integrity): {n_psi_fail}")
    log.info(f"")
    log.info(f"Gate 1 — Setup Filter pass:    {n_gate1} ({n_gate1/total*100:.1f}%)")
    log.info(f"Gate 2 — Intensity proxy pass: {n_gate2} ({n_gate2/total*100:.1f}%)")
    log.info(f"Gate 3 — OFI proxy pass:       {n_gate3} ({n_gate3/total*100:.1f}%)")
    log.info(f"")
    log.info(f"Gates 1+2 (marginal):          {n_g1_g2} ({n_g1_g2/total*100:.1f}%)")
    log.info(f"Triple-AND (Gates 1+2+3):      {n_triple} ({n_triple/total*100:.1f}%)")
    log.info("")

    # Gate architecture decision
    if n_triple >= 150:
        decision = "AND_GATE"
        decision_text = f"AND gate — {n_triple} triple-AND events (>=150 threshold met)"
    elif n_triple >= 75:
        decision = "SCORING_GATE"
        decision_text = f"Scoring gate — {n_triple} triple-AND events (75-149 range)"
    else:
        decision = "STOP"
        decision_text = f"STOP — only {n_triple} triple-AND events (<75 threshold)"

    log.info(f"GATE ARCHITECTURE DECISION: {decision_text}")
    log.info("=" * 70)

    # ── Save JSON summary ───────────────────────────────────────────────
    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_events": total,
        "errors": n_errors,
        "psi_failures": n_psi_fail,
        "gate1_passes": n_gate1,
        "gate1_rate": round(n_gate1 / total * 100, 1) if total else 0,
        "gate2_passes": n_gate2,
        "gate2_rate": round(n_gate2 / total * 100, 1) if total else 0,
        "gate3_passes": n_gate3,
        "gate3_rate": round(n_gate3 / total * 100, 1) if total else 0,
        "gates_1_2": n_g1_g2,
        "triple_and": n_triple,
        "triple_and_rate": round(n_triple / total * 100, 1) if total else 0,
        "gate_architecture_decision": decision,
        "decision_text": decision_text,
        "parameters": {
            "gate2_intensity_multiple": GATE2_INTENSITY_MULTIPLE,
            "gate3_ofi_threshold": GATE3_OFI_THRESHOLD,
        },
        "hpc": {
            "workers": N_WORKERS,
            "elapsed_sec": round(elapsed, 1),
            "events_per_sec": round(processed / elapsed, 1) if elapsed > 0 else 0,
        },
    }

    with open(output_dir / "phase_0_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log.info(f"Saved summary JSON")

    # ── Visuals ─────────────────────────────────────────────────────────
    _plot_marginal_pass_rates(rows, output_dir)
    _plot_timeline_scatter(rows, output_dir)
    _plot_weakest_signals(rows, output_dir)

    # ── Config output ───────────────────────────────────────────────────
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_DIR / "phase_0_decision.json", "w") as f:
        json.dump(summary, f, indent=2)
    log.info(f"Saved gate decision config")

    log.info("")
    log.info("Phase 0 complete.")

    return rows, summary


if __name__ == "__main__":
    main()
