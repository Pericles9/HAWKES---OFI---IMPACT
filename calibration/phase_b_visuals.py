"""
Phase B -- Visual Deliverables

Generates the 6 required charts for Phase B completion.
Charts are saved to results/phase_b/.

Usage:
    cd d:\\Trading Research\\hawkes-ofi-impact
    python -m calibration.phase_b_visuals
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.schemas.mom_db import FILTERED_DIR, CONFIG_DIR, NS_PER_SECOND
from data.loaders.trades import load_trades
from data.loaders.quotes import load_quotes
from core.ofi.trade_ofi import compute_trade_ofi
from core.ofi.quote_ofi import (
    compute_microprice_array,
    compute_quote_imbalance_array,
    apply_persistence_filter,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "phase_b"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _load_event(ticker, date, mom_pct):
    """Load trades and quotes for a single event."""
    td = load_trades(ticker, date, mom_pct)
    qd = load_quotes(ticker, date, mom_pct)
    return td, qd


def _pick_burst_events(full_results, n=5):
    """Pick diverse burst events for visualization: high-trade, varied tiers."""
    success = [r for r in full_results if r["status"] == "success"]
    # Sort by trade count descending, pick from different tiers
    by_tier = {}
    for r in success:
        tier = r["spread_tier"]
        by_tier.setdefault(tier, []).append(r)

    picks = []
    for tier in ["tight", "medium", "wide"]:
        events = by_tier.get(tier, [])
        events.sort(key=lambda x: x["n_trades"], reverse=True)
        # Pick top 2 from each tier
        picks.extend(events[:2])

    # Deduplicate and limit
    seen = set()
    unique = []
    for p in picks:
        key = (p["ticker"], p["date"])
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique[:n]


# ══════════════════════════════════════════════════════════════════════
# Chart 1: OFI vs Price Trace
# ══════════════════════════════════════════════════════════════════════

def chart_ofi_vs_price(full_results):
    """Cumulative OFI and mid-price on shared time axis for burst events."""
    events = _pick_burst_events(full_results, n=4)
    fig, axes = plt.subplots(len(events), 1, figsize=(14, 4 * len(events)))
    if len(events) == 1:
        axes = [axes]

    for ax, ev in zip(axes, events):
        td, qd = _load_event(ev["ticker"], ev["date"], ev["median_spread_frac"])
        # Recompute to get per-trade arrays
        # Use glob to find actual mom_pct
        candidates = list(FILTERED_DIR.glob(f"{ev['ticker']}_{ev['date']}_*"))
        if candidates:
            mom_pct = float(candidates[0].name.split("_")[2])
            td, qd = _load_event(ev["ticker"], ev["date"], mom_pct)

        result = compute_trade_ofi(
            trade_timestamps=td.timestamps,
            trade_prices=td.prices,
            trade_sizes=td.sizes.astype(np.float64),
            quote_timestamps=qd.timestamps,
            quote_bid_prices=qd.bid_prices,
            quote_ask_prices=qd.ask_prices,
            quote_bid_sizes=qd.bid_sizes.astype(np.float64),
            quote_ask_sizes=qd.ask_sizes.astype(np.float64),
            window_sec=10.0,
        )

        # Time in minutes from first trade
        t_min = td.t_sec / 60.0

        # Limit to first 30 minutes for readability
        mask = t_min <= 30.0
        t_plot = t_min[mask]

        ax2 = ax.twinx()
        ax.plot(t_plot, td.prices[mask], color="C0", alpha=0.7, linewidth=0.8, label="Price")
        ax2.plot(t_plot, result.ofi_gate[mask], color="C1", alpha=0.7, linewidth=0.8, label="OFI_gate")
        ax2.axhline(0, color="gray", linewidth=0.5, linestyle="--")

        ax.set_ylabel("Price ($)", color="C0")
        ax2.set_ylabel("OFI_gate", color="C1")
        ax.set_title(
            f"{ev['ticker']} {ev['date']} | tier={ev['spread_tier']} | "
            f"trades={ev['n_trades']} | amb={ev['ambiguity_rate']:.3f}"
        )
        ax.set_xlabel("Time (min from first trade)")

    plt.tight_layout()
    path = RESULTS_DIR / "ofi_vs_price_trace.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


# ══════════════════════════════════════════════════════════════════════
# Chart 2: OFI_norm Distribution by Spread Tier
# ══════════════════════════════════════════════════════════════════════

def chart_ofi_norm_distribution(full_results):
    """Histogram of OFI_norm std-dev by spread tier (proxy for gate-fire distribution)."""
    success = [r for r in full_results if r["status"] == "success"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    tier_names = ["tight", "medium", "wide"]
    colors = ["C0", "C1", "C2"]

    for ax, tier, color in zip(axes, tier_names, colors):
        stds = [r["ofi_norm_std"] for r in success if r["spread_tier"] == tier and r["ofi_norm_std"] > 0]
        if stds:
            # Clip for visualization
            stds_clipped = np.clip(stds, 0, np.percentile(stds, 99))
            ax.hist(stds_clipped, bins=50, color=color, alpha=0.7, edgecolor="white")
            ax.axvline(np.median(stds), color="black", linestyle="--", linewidth=1.5,
                       label=f"median={np.median(stds):.0f}")
        ax.set_title(f"Tier: {tier} (n={len(stds)})")
        ax.set_xlabel("OFI_norm std-dev")
        ax.legend()

    axes[0].set_ylabel("Count")
    fig.suptitle("OFI_norm Variability by Spread Tier (Training Set)", fontsize=13)
    plt.tight_layout()
    path = RESULTS_DIR / "ofi_norm_distribution.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


# ══════════════════════════════════════════════════════════════════════
# Chart 3: Microprice vs Mid Divergence
# ══════════════════════════════════════════════════════════════════════

def chart_microprice_divergence(full_results):
    """60s window around a burst: microprice should visibly lead mid."""
    events = _pick_burst_events(full_results, n=3)
    fig, axes = plt.subplots(len(events), 1, figsize=(14, 4 * len(events)))
    if len(events) == 1:
        axes = [axes]

    for ax, ev in zip(axes, events):
        candidates = list(FILTERED_DIR.glob(f"{ev['ticker']}_{ev['date']}_*"))
        if not candidates:
            continue
        mom_pct = float(candidates[0].name.split("_")[2])
        _, qd = _load_event(ev["ticker"], ev["date"], mom_pct)

        mp = compute_microprice_array(qd.bid_prices, qd.ask_prices, qd.bid_sizes, qd.ask_sizes)
        mid = (qd.bid_prices + qd.ask_prices) / 2.0

        # Find a 60s window with visible divergence
        # Use the first 60 seconds of trading
        t_sec = qd.t_sec
        mask = t_sec <= 60.0
        t_plot = t_sec[mask]

        if len(t_plot) < 5:
            continue

        ax.plot(t_plot, mid[mask], color="C0", label="Mid", linewidth=1.2)
        ax.plot(t_plot, mp[mask], color="C3", label="Microprice", linewidth=1.2, linestyle="--")
        ax.fill_between(t_plot, mid[mask], mp[mask], alpha=0.15, color="C3")
        ax.set_xlabel("Seconds from first quote")
        ax.set_ylabel("Price ($)")
        ax.set_title(f"{ev['ticker']} {ev['date']} | tier={ev['spread_tier']}")
        ax.legend(loc="upper left")

    fig.suptitle("Microprice vs Mid (First 60s)", fontsize=13)
    plt.tight_layout()
    path = RESULTS_DIR / "microprice_divergence.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


# ══════════════════════════════════════════════════════════════════════
# Chart 4: QI Persistence Filter
# ══════════════════════════════════════════════════════════════════════

def chart_qi_persistence(full_results):
    """Raw vs. filtered QI on a noisy quote sequence."""
    events = _pick_burst_events(full_results, n=2)
    fig, axes = plt.subplots(len(events), 1, figsize=(14, 5 * len(events)))
    if len(events) == 1:
        axes = [axes]

    for ax, ev in zip(axes, events):
        candidates = list(FILTERED_DIR.glob(f"{ev['ticker']}_{ev['date']}_*"))
        if not candidates:
            continue
        mom_pct = float(candidates[0].name.split("_")[2])
        _, qd = _load_event(ev["ticker"], ev["date"], mom_pct)

        qi = compute_quote_imbalance_array(qd.bid_sizes, qd.ask_sizes)
        qi_filt = apply_persistence_filter(qi, min_consecutive=3, threshold=0.0)

        # Show first 120 seconds
        t_sec = qd.t_sec
        mask = t_sec <= 120.0
        t_plot = t_sec[mask]

        if len(t_plot) < 5:
            continue

        ax.plot(t_plot, qi[mask], color="C0", alpha=0.4, linewidth=0.8, label="Raw QI")
        ax.plot(t_plot, qi_filt[mask], color="C3", linewidth=1.2, label="Filtered QI (min_consecutive=3)")
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
        ax.set_xlabel("Seconds from first quote")
        ax.set_ylabel("Quote Imbalance")
        ax.set_title(f"{ev['ticker']} {ev['date']} | quotes in window={int(np.sum(mask))}")
        ax.set_ylim(-1.1, 1.1)
        ax.legend(loc="upper right")

    fig.suptitle("QI Persistence Filter: Raw vs Filtered", fontsize=13)
    plt.tight_layout()
    path = RESULTS_DIR / "qi_persistence_filter.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


# ══════════════════════════════════════════════════════════════════════
# Chart 5: Two-Step Classifier Comparison
# ══════════════════════════════════════════════════════════════════════

def chart_classifier_comparison(full_results):
    """Final ambiguity rate distribution, split by session hour."""
    success = [r for r in full_results if r["status"] == "success"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel 1: Ambiguity rate distribution by session
    sessions = ["pre_market", "regular_hours"]
    colors = {"pre_market": "C0", "regular_hours": "C1", "post_market": "C2"}

    for session in sessions:
        rates = [r["ambiguity_rate"] for r in success if r["session"] == session]
        if rates:
            axes[0].hist(rates, bins=40, alpha=0.6, color=colors[session],
                         label=f"{session} (n={len(rates)}, median={np.median(rates):.3f})",
                         edgecolor="white")

    axes[0].set_xlabel("Final Ambiguity Rate (after both steps)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Ambiguity Rate Distribution by Session")
    axes[0].legend()

    # Panel 2: Step 2 activation rate by session
    for session in sessions:
        rates = [r["step2_activation"] for r in success if r["session"] == session]
        if rates:
            axes[1].hist(rates, bins=40, alpha=0.6, color=colors[session],
                         label=f"{session} (n={len(rates)}, median={np.median(rates):.3f})",
                         edgecolor="white")

    axes[1].set_xlabel("Step 2 Activation Rate")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Step 2 Classifier Activation by Session")
    axes[1].axvline(0.30, color="red", linestyle="--", linewidth=1.5, label="30% warning threshold")
    axes[1].legend()

    fig.suptitle("Two-Step Microprice Classifier Diagnostics", fontsize=13)
    plt.tight_layout()
    path = RESULTS_DIR / "classifier_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


# ══════════════════════════════════════════════════════════════════════
# Chart 6: Q_bar Distribution by Tier
# ══════════════════════════════════════════════════════════════════════

def chart_q_bar_distribution(full_results):
    """Q_bar distribution by spread tier with median and p95 lines."""
    success = [r for r in full_results if r["status"] == "success"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    tier_names = ["tight", "medium", "wide"]
    colors = ["C0", "C1", "C2"]

    for ax, tier, color in zip(axes, tier_names, colors):
        q_bars = [r["q_bar"] for r in success if r["spread_tier"] == tier]
        if q_bars:
            arr = np.array(q_bars)
            # Clip for visualization
            clip_max = np.percentile(arr, 99)
            ax.hist(np.clip(arr, 0, clip_max), bins=50, color=color, alpha=0.7, edgecolor="white")
            med = np.median(arr)
            p95 = np.percentile(arr, 95)
            ax.axvline(med, color="black", linestyle="--", linewidth=1.5,
                       label=f"median={med:.0f}")
            ax.axvline(p95, color="red", linestyle="--", linewidth=1.5,
                       label=f"p95={p95:.0f}")
        ax.set_title(f"Tier: {tier} (n={len(q_bars)})")
        ax.set_xlabel("Q_bar (mean trade size)")
        ax.legend()

    axes[0].set_ylabel("Count")
    fig.suptitle("Q_bar Distribution by Spread Tier (Training Set)", fontsize=13)
    plt.tight_layout()
    path = RESULTS_DIR / "q_bar_distribution.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


# ══════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════

def main():
    # Load full results
    results_path = RESULTS_DIR / "phase_b_full_results.json"
    if not results_path.exists():
        print(f"ERROR: {results_path} not found. Run phase_b_ofi.py first.")
        sys.exit(1)

    with open(results_path) as f:
        full_results = json.load(f)

    print(f"Loaded {len(full_results)} results")
    print()

    print("Generating visual deliverables...")
    chart_ofi_vs_price(full_results)
    chart_ofi_norm_distribution(full_results)
    chart_microprice_divergence(full_results)
    chart_qi_persistence(full_results)
    chart_classifier_comparison(full_results)
    chart_q_bar_distribution(full_results)

    print()
    print("All Phase B visual deliverables generated.")
    print(f"Note: Chart 6 from spec (pre-market vs regular hours OFI_norm R^2)")
    print(f"  is deferred to Phase C (requires price impact regression on validation split).")


if __name__ == "__main__":
    main()
