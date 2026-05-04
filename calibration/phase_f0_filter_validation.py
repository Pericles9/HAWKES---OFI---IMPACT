#!/usr/bin/env python3
"""
Phase F0 -- Setup Filter Validation
Reads from: training split only
Writes to: results/phase_f0/
"""

import argparse
import json
import logging
import os
import pickle
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PHASE_NAME = "phase_f0_filter"
RESULTS_DIR = Path("results/phase_f0")
PLOTS_DIR = RESULTS_DIR / "plots"
CHECKPOINT_DIR = Path("checkpoints")
LOG_DIR = Path("logs")
CHECKPOINT_INTERVAL = 200

# Auto-labeling thresholds (structural, not outcome-based)
PASS_VOL_MIN = 0.40
PASS_RANGE_MIN = 0.40
FAIL_VOL_MAX = 0.25
FAIL_RANGE_MAX = 0.20

# Threshold sweep values
THRESHOLDS = [0.55, 0.60, 0.65, 0.70, 0.75]


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def setup_logging(phase_name: str) -> logging.Logger:
    LOG_DIR.mkdir(exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"{phase_name}_{timestamp}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | pid=%(process)d | %(message)s",
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(),
        ],
    )
    logger = logging.getLogger(phase_name)
    logger.info(f"Logging to {log_path}")
    return logger


# ---------------------------------------------------------------------------
# Test split assertion
# ---------------------------------------------------------------------------
def assert_test_split_not_touched(event_dates: list[str]) -> None:
    holdout_path = Path("config/holdout_boundary.json")
    if not holdout_path.exists():
        raise FileNotFoundError(
            "config/holdout_boundary.json not found. "
            "Run Phase 0.5 before any calibration phase."
        )
    with open(holdout_path) as f:
        boundary = json.load(f)

    boundary_date = boundary["test_split_start_date"]
    violations = [d for d in event_dates if d >= boundary_date]
    if violations:
        raise ValueError(
            f"TEST SPLIT VIOLATION: {len(violations)} events at or after "
            f"holdout boundary {boundary_date}. "
            f"First violation: {violations[0]}."
        )


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------
def save_checkpoint(phase_name: str, state: dict) -> None:
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    path = CHECKPOINT_DIR / f"{phase_name}_checkpoint.pkl"
    with open(path, "wb") as f:
        pickle.dump(state, f)


def load_latest_checkpoint(phase_name: str):
    path = CHECKPOINT_DIR / f"{phase_name}_checkpoint.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def cleanup_checkpoints(phase_name: str) -> None:
    path = CHECKPOINT_DIR / f"{phase_name}_checkpoint.pkl"
    if path.exists():
        path.unlink()


# ---------------------------------------------------------------------------
# Atomic JSON write
# ---------------------------------------------------------------------------
def write_json_atomic(data, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    import tempfile
    with tempfile.NamedTemporaryFile(
        mode="w", dir=output_path.parent, suffix=".tmp", delete=False
    ) as f:
        json.dump(data, f, indent=2)
        tmp_path = Path(f.name)
    os.replace(str(tmp_path), str(output_path))


# ---------------------------------------------------------------------------
# Worker: process a single event through the setup filter
# ---------------------------------------------------------------------------
def _process_event(args: dict) -> dict:
    """Run setup filter on one event. Returns result dict."""
    ticker = args["ticker"]
    date = args["date"]
    mom_pct = args["mom_pct"]
    event_idx = args["event_idx"]

    try:
        from data.loaders.trades import load_trades, _session_ns_bounds
        from data.schemas.mom_db import NS_PER_SECOND
        from core.filters.setup_filter import (
            run_setup_filter,
            compute_lookback_low,
        )

        # Load ALL trades (unfiltered) for psi lookback
        td_all = load_trades(ticker, date, mom_pct, session_filter=False)
        if td_all.n_trades < 30:
            return {
                "event_idx": event_idx,
                "ticker": ticker,
                "date": date,
                "status": "skipped",
                "reason": f"too few trades: {td_all.n_trades}",
            }

        # Session bounds
        start_ns, end_ns = _session_ns_bounds(date)

        # Compute lookback low for psi check
        # event_date_ns = midnight UTC of event date
        year, month, day = (int(x) for x in date.split("-"))
        from datetime import datetime, timezone
        event_date_ns = int(
            datetime(year, month, day, tzinfo=timezone.utc).timestamp()
        ) * NS_PER_SECOND

        lookback_low = compute_lookback_low(
            td_all.timestamps, td_all.prices, event_date_ns
        )

        # Event close = last trade price in session
        session_mask = (td_all.timestamps >= start_ns) & (td_all.timestamps <= end_ns)
        session_prices = td_all.prices[session_mask]
        if len(session_prices) == 0:
            return {
                "event_idx": event_idx,
                "ticker": ticker,
                "date": date,
                "status": "skipped",
                "reason": "no trades in session",
            }
        event_close = float(session_prices[-1])

        # Run setup filter
        result = run_setup_filter(
            timestamps=td_all.timestamps,
            prices=td_all.prices,
            sizes=td_all.sizes,
            session_start_ns=start_ns,
            session_end_ns=end_ns,
            lookback_low=lookback_low if lookback_low > 0 else None,
            event_close=event_close if lookback_low > 0 else None,
        )

        # Compute summary stats
        n_bars = result.n_bars

        # Compute min_sustained_q properly: minimum Q_tilde value
        # within any 15-bar window where ALL values are above threshold
        min_sus_q = 0.0
        if n_bars >= 15:
            qt = result.q_tilde
            best_window_min = 1e30
            for wi in range(n_bars - 14):
                window = qt[wi:wi + 15]
                wmin = float(np.min(window))
                # Check if entire window qualifies
                thr = 0.75 if wi < 65 else 0.65
                if wmin >= thr and wmin < best_window_min:
                    best_window_min = wmin
            if best_window_min < 1e30:
                min_sus_q = best_window_min

        # Q_tilde-only pass: first_qualify_bar != -1 means Q_tilde sustained
        q_tilde_passes = result.first_qualify_bar >= 0

        out = {
            "event_idx": event_idx,
            "ticker": ticker,
            "date": date,
            "mom_pct": mom_pct,
            "status": "success",
            "n_bars": n_bars,
            "passes": bool(result.passes),          # Q_tilde AND psi
            "q_tilde_passes": q_tilde_passes,        # Q_tilde only
            "psi_passes": bool(result.psi_passes),
            "first_qualify_bar": int(result.first_qualify_bar),
            "last_fail_bar": int(result.last_fail_bar),
            "min_sustained_q": min_sus_q,
            "mean_q_tilde": float(result.mean_q_tilde),
            "weakest_signal": result.weakest_signal,
        }

        # Store signal trajectories for labeled set analysis
        if n_bars > 0:
            out["range_scores"] = result.range_scores.tolist()
            out["vol_scores"] = result.vol_scores.tolist()
            out["thin_scores"] = result.thin_scores.tolist()
            out["body_scores"] = result.body_scores.tolist()
            out["q_raw"] = result.q_raw.tolist()
            out["q_tilde"] = result.q_tilde.tolist()

            # Auto-label
            if n_bars > 30:
                med_vol = float(np.median(result.vol_scores[30:]))
                med_range = float(np.median(result.range_scores[30:]))
                out["med_vol_post30"] = med_vol
                out["med_range_post30"] = med_range

                if med_vol > PASS_VOL_MIN and med_range > PASS_RANGE_MIN:
                    out["label"] = "PASS"
                elif med_vol < FAIL_VOL_MAX or med_range < FAIL_RANGE_MAX:
                    out["label"] = "FAIL"
                else:
                    out["label"] = "SKIP"

                # Dominant symptom
                signal_means = {
                    "range_score": float(np.mean(result.range_scores[30:])),
                    "vol_score": float(np.mean(result.vol_scores[30:])),
                    "thin_score": float(np.mean(result.thin_scores[30:])),
                    "body_score": float(np.mean(result.body_scores[30:])),
                }
                out["dominant_symptom"] = min(signal_means, key=signal_means.get)
                out["signal_means_post30"] = signal_means
            else:
                out["label"] = "SKIP"
                out["dominant_symptom"] = "insufficient_bars"

        return out

    except Exception as e:
        return {
            "event_idx": event_idx,
            "ticker": ticker,
            "date": date,
            "status": "error",
            "error": str(e),
            "traceback": traceback.format_exc(),
        }


# ---------------------------------------------------------------------------
# F0.3 — Separation analysis plots
# ---------------------------------------------------------------------------
def plot_histogram_separation(results: list[dict], output_dir: Path) -> None:
    """Plot overlapping histograms of mean_Q for PASS vs FAIL events."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pass_q = [r["mean_q_tilde"] for r in results if r.get("label") == "PASS"]
    fail_q = [r["mean_q_tilde"] for r in results if r.get("label") == "FAIL"]

    fig, ax = plt.subplots(figsize=(10, 6))
    bins = np.linspace(0, 1, 40)
    ax.hist(pass_q, bins=bins, alpha=0.6, label=f"PASS (n={len(pass_q)})", color="green")
    ax.hist(fail_q, bins=bins, alpha=0.6, label=f"FAIL (n={len(fail_q)})", color="red")
    ax.axvline(0.65, color="black", linestyle="--", linewidth=2, label="threshold=0.65")
    ax.set_xlabel("Session mean Q_tilde")
    ax.set_ylabel("Count")
    ax.set_title("Phase F0: mean Q_tilde separation (PASS vs FAIL)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "f0_histogram_separation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_trajectory_samples(results: list[dict], output_dir: Path) -> None:
    """Plot Q_tilde(t) trajectories for 5 PASS and 5 FAIL events."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pass_events = [r for r in results if r.get("label") == "PASS" and "q_tilde" in r]
    fail_events = [r for r in results if r.get("label") == "FAIL" and "q_tilde" in r]

    # Select 5 representative from each (spaced across mean_q_tilde range)
    def pick_n(events, n=5):
        if len(events) <= n:
            return events
        events_sorted = sorted(events, key=lambda r: r["mean_q_tilde"])
        indices = np.linspace(0, len(events_sorted) - 1, n, dtype=int)
        return [events_sorted[i] for i in indices]

    pass_sample = pick_n(pass_events, 5)
    fail_sample = pick_n(fail_events, 5)

    fig, ax = plt.subplots(figsize=(12, 6))
    for r in pass_sample:
        qt = r["q_tilde"]
        ax.plot(range(len(qt)), qt, color="green", alpha=0.6,
                label=f"PASS: {r['ticker']} {r['date']}")
    for r in fail_sample:
        qt = r["q_tilde"]
        ax.plot(range(len(qt)), qt, color="red", alpha=0.6,
                label=f"FAIL: {r['ticker']} {r['date']}")

    ax.axhline(0.65, color="black", linestyle="--", linewidth=2, label="threshold=0.65")
    ax.set_xlabel("Bar index (1-minute bars)")
    ax.set_ylabel("Q_tilde")
    ax.set_title("Phase F0: Q_tilde trajectories (5 PASS, 5 FAIL)")
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "f0_trajectory_samples.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# F0.4 — Threshold sweep
# ---------------------------------------------------------------------------
def threshold_sweep(results: list[dict]) -> list[dict]:
    """Test thresholds and compute precision/recall against auto-labels."""
    labeled = [r for r in results if r.get("label") in ("PASS", "FAIL")]
    if not labeled:
        return []

    sweep_results = []
    for thr in THRESHOLDS:
        tp = fp = fn = tn = 0
        for r in labeled:
            ground_truth = r["label"]  # PASS or FAIL
            # Filter prediction: passes if min_sustained_q >= threshold
            filter_pass = r["min_sustained_q"] >= thr if r["passes"] else False
            # Also check: does Q_tilde ever sustain 15 bars above threshold?
            # We re-check using the Q_tilde trajectory
            if "q_tilde" in r:
                qt = np.array(r["q_tilde"])
                consecutive = 0
                filter_pass = False
                for i in range(len(qt)):
                    if qt[i] >= thr:
                        consecutive += 1
                        if consecutive >= 15:
                            filter_pass = True
                            break
                    else:
                        consecutive = 0

            if ground_truth == "PASS" and filter_pass:
                tp += 1
            elif ground_truth == "FAIL" and filter_pass:
                fp += 1
            elif ground_truth == "PASS" and not filter_pass:
                fn += 1
            else:  # FAIL and not filter_pass
                tn += 1

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        sweep_results.append({
            "threshold": thr,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        })

    return sweep_results


# ---------------------------------------------------------------------------
# F0.6 — Qualitative spot check
# ---------------------------------------------------------------------------
def spot_check(results: list[dict], n_each: int = 10) -> list[dict]:
    """Randomly select n_each PASS and FAIL events and summarize."""
    rng = np.random.RandomState(42)

    pass_events = [r for r in results if r.get("label") == "PASS" and r["status"] == "success"]
    fail_events = [r for r in results if r.get("label") == "FAIL" and r["status"] == "success"]

    picks = []
    for label, pool in [("PASS", pass_events), ("FAIL", fail_events)]:
        n = min(n_each, len(pool))
        chosen = rng.choice(len(pool), size=n, replace=False) if n > 0 else []
        for idx in chosen:
            r = pool[idx]
            picks.append({
                "ticker": r["ticker"],
                "date": r["date"],
                "label": r["label"],
                "mean_q_tilde": round(r["mean_q_tilde"], 4),
                "min_sustained_q": round(r["min_sustained_q"], 4),
                "weakest_signal": r["weakest_signal"],
                "n_bars": r["n_bars"],
                "passes_filter": r["passes"],
                "dominant_symptom": r.get("dominant_symptom", "unknown"),
            })

    return picks


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Phase F0: Setup Filter Validation")
    parser.add_argument("--max-events", type=int, default=None,
                        help="Limit to N events for smoke testing")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from latest checkpoint")
    parser.add_argument("--workers", type=int, default=8,
                        help="Number of parallel workers (default: 8)")
    args = parser.parse_args()

    logger = setup_logging(PHASE_NAME)
    logger.info("=" * 60)
    logger.info("Phase F0 -- Setup Filter Validation")
    logger.info("=" * 60)

    # Load holdout boundary
    with open("config/holdout_boundary.json") as f:
        boundary = json.load(f)
    train_end = boundary["train_end_date"]
    test_start = boundary["test_split_start_date"]

    # Load event catalog — training split only
    from data.loaders.trades import list_events
    all_events = list_events(min_mom=50.0, require_date=True)

    # Training split: date < val_split_start_date
    # Actually, Phase F0 uses training split only per spec
    train_events = [e for e in all_events if e["date"] < train_end]
    logger.info(f"Total events: {len(all_events)}, training split: {len(train_events)}")

    # Assert no test split contamination
    assert_test_split_not_touched([e["date"] for e in train_events])

    if args.max_events:
        train_events = train_events[:args.max_events]
        logger.info(f"Limited to {len(train_events)} events (--max-events)")

    # Check for checkpoint
    completed_results = {}
    if args.resume:
        ckpt = load_latest_checkpoint(PHASE_NAME)
        if ckpt:
            completed_results = ckpt.get("results", {})
            logger.info(f"Resumed from checkpoint: {len(completed_results)} events already done")

    # Build work items
    work_items = []
    for i, ev in enumerate(train_events):
        key = f"{ev['ticker']}_{ev['date']}"
        if key in completed_results:
            continue
        work_items.append({
            "ticker": ev["ticker"],
            "date": ev["date"],
            "mom_pct": ev["mom_pct"],
            "event_idx": i,
        })

    logger.info(f"Processing {len(work_items)} events with {args.workers} workers")
    start_time = time.time()

    # Process events in parallel
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(_process_event, item): item
            for item in work_items
        }

        n_done = len(completed_results)
        n_total = len(train_events)

        for future in as_completed(futures):
            item = futures[future]
            try:
                result = future.result()
            except Exception as e:
                logger.error(f"Worker exception for {item['ticker']} {item['date']}: {e}",
                             exc_info=True)
                result = {
                    "event_idx": item["event_idx"],
                    "ticker": item["ticker"],
                    "date": item["date"],
                    "status": "error",
                    "error": str(e),
                }

            key = f"{result['ticker']}_{result['date']}"
            completed_results[key] = result
            n_done += 1

            if result["status"] == "error":
                logger.error(f"Event {result['ticker']} {result['date']} failed: {result.get('error')}")
            elif result["status"] == "skipped":
                logger.warning(f"Event {result['ticker']} {result['date']} skipped: {result.get('reason')}")
            else:
                logger.info(
                    f"[{n_done}/{n_total}] {result['ticker']} {result['date']} | "
                    f"n_bars={result['n_bars']} passes={result['passes']} "
                    f"mean_Q={result['mean_q_tilde']:.3f} label={result.get('label', 'N/A')}"
                )

            if n_done % CHECKPOINT_INTERVAL == 0:
                save_checkpoint(PHASE_NAME, {"results": completed_results})
                elapsed = time.time() - start_time
                rate = n_done / elapsed if elapsed > 0 else 0
                eta = (n_total - n_done) / rate if rate > 0 else 0
                logger.info(
                    f"Checkpoint at {n_done}/{n_total} | "
                    f"rate={rate:.1f} ev/s | ETA={eta:.0f}s"
                )

    elapsed = time.time() - start_time
    logger.info(f"Processing complete: {n_done} events in {elapsed:.1f}s")

    # Collect results
    all_results = list(completed_results.values())
    success_results = [r for r in all_results if r["status"] == "success"]
    error_results = [r for r in all_results if r["status"] == "error"]
    skipped_results = [r for r in all_results if r["status"] == "skipped"]

    logger.info(f"Success: {len(success_results)}, Errors: {len(error_results)}, Skipped: {len(skipped_results)}")

    # -----------------------------------------------------------------------
    # F0.1 — Labeled set summary
    # -----------------------------------------------------------------------
    logger.info("=" * 40)
    logger.info("F0.1 -- Labeled set")

    pass_labeled = [r for r in success_results if r.get("label") == "PASS"]
    fail_labeled = [r for r in success_results if r.get("label") == "FAIL"]
    skip_labeled = [r for r in success_results if r.get("label") == "SKIP"]

    logger.info(f"  PASS: {len(pass_labeled)}")
    logger.info(f"  FAIL: {len(fail_labeled)}")
    logger.info(f"  SKIP: {len(skip_labeled)}")

    labeled_set = {
        "total": len(pass_labeled) + len(fail_labeled) + len(skip_labeled),
        "pass_count": len(pass_labeled),
        "fail_count": len(fail_labeled),
        "skip_count": len(skip_labeled),
    }

    escalation_flags = []
    if len(pass_labeled) < 100:
        escalation_flags.append(
            f"Auto-labeling produced only {len(pass_labeled)} PASS events (target >= 100)"
        )
    if len(fail_labeled) < 50:
        escalation_flags.append(
            f"Auto-labeling produced only {len(fail_labeled)} FAIL events (target >= 50)"
        )

    # -----------------------------------------------------------------------
    # F0.2 — Q_tilde trajectory stats (already computed in worker)
    # -----------------------------------------------------------------------
    logger.info("=" * 40)
    logger.info("F0.2 -- Q_tilde trajectory stats")

    for label in ["PASS", "FAIL"]:
        subset = [r for r in success_results if r.get("label") == label]
        if not subset:
            continue
        mean_qs = [r["mean_q_tilde"] for r in subset]
        min_sus = [r["min_sustained_q"] for r in subset]
        logger.info(
            f"  {label}: mean_Q median={np.median(mean_qs):.3f} "
            f"min_sustained median={np.median(min_sus):.3f} "
            f"n={len(subset)}"
        )

    # Weakest signal distribution
    weakest_dist = {}
    for r in success_results:
        ws = r.get("dominant_symptom", r.get("weakest_signal", "unknown"))
        weakest_dist[ws] = weakest_dist.get(ws, 0) + 1
    logger.info(f"  Weakest signal distribution: {weakest_dist}")

    # -----------------------------------------------------------------------
    # F0.3 — Separation analysis plots
    # -----------------------------------------------------------------------
    logger.info("=" * 40)
    logger.info("F0.3 -- Separation analysis plots")

    plot_histogram_separation(success_results, PLOTS_DIR)
    logger.info(f"  Histogram saved to {PLOTS_DIR / 'f0_histogram_separation.png'}")

    plot_trajectory_samples(success_results, PLOTS_DIR)
    logger.info(f"  Trajectories saved to {PLOTS_DIR / 'f0_trajectory_samples.png'}")

    # -----------------------------------------------------------------------
    # F0.4 — Threshold sweep
    # -----------------------------------------------------------------------
    logger.info("=" * 40)
    logger.info("F0.4 -- Threshold sweep")

    sweep = threshold_sweep(success_results)
    for s in sweep:
        logger.info(
            f"  thr={s['threshold']:.2f} | precision={s['precision']:.3f} "
            f"recall={s['recall']:.3f} F1={s['f1']:.3f} | "
            f"TP={s['tp']} FP={s['fp']} FN={s['fn']} TN={s['tn']}"
        )

    # Select threshold: maximize precision subject to recall >= 0.60
    candidates = [s for s in sweep if s["recall"] >= 0.60]
    if candidates:
        best = max(candidates, key=lambda s: s["precision"])
        selected_threshold = best["threshold"]
        selected_precision = best["precision"]
        selected_recall = best["recall"]
        logger.info(
            f"  Selected threshold: {selected_threshold} "
            f"(precision={selected_precision}, recall={selected_recall})"
        )
    else:
        selected_threshold = 0.65
        selected_precision = 0.0
        selected_recall = 0.0
        escalation_flags.append(
            "No threshold achieves recall >= 0.60. "
            "Sweep results: " + str(sweep)
        )
        logger.warning("ESCALATION: No threshold achieves recall >= 0.60")

    # -----------------------------------------------------------------------
    # F0.5 — Full catalog pass rate
    # -----------------------------------------------------------------------
    logger.info("=" * 40)
    logger.info("F0.5 -- Full catalog pass rate")

    total_events = len(success_results)
    psi_fail = sum(1 for r in success_results if not r.get("psi_passes", True))
    q_tilde_pass = sum(1 for r in success_results if r.get("q_tilde_passes", False))
    never_qualified = total_events - q_tilde_pass
    pass_count = sum(1 for r in success_results if r.get("passes", False))  # Q_tilde AND psi

    logger.info(f"  Total events processed: {total_events}")
    logger.info(f"  Psi fail (data integrity): {psi_fail}")
    logger.info(f"  Q_tilde qualified (sustained 0.65 for 15 bars): {q_tilde_pass}")
    logger.info(f"  Never qualified: {never_qualified}")
    logger.info(f"  PASS count (Q_tilde AND psi): {pass_count}")

    full_catalog = {
        "total_events": total_events,
        "psi_fail_count": psi_fail,
        "q_tilde_pass_count": q_tilde_pass,
        "never_qualified_count": never_qualified,
        "pass_count": pass_count,
    }

    if pass_count < 300:
        escalation_flags.append(
            f"BLOCKING: pass_count={pass_count} < 300. "
            f"Total={total_events}, never_qualified={never_qualified}, psi_fail={psi_fail}"
        )
        logger.warning(f"BLOCKING: pass_count={pass_count} < 300")

    # -----------------------------------------------------------------------
    # F0.6 — Qualitative spot check
    # -----------------------------------------------------------------------
    logger.info("=" * 40)
    logger.info("F0.6 -- Qualitative spot check")

    spot = spot_check(success_results, n_each=10)
    for s in spot:
        logger.info(
            f"  {s['label']}: {s['ticker']} {s['date']} | "
            f"mean_Q={s['mean_q_tilde']:.3f} min_sus_Q={s['min_sustained_q']:.3f} "
            f"weakest={s['weakest_signal']} filter_pass={s['passes_filter']}"
        )

    # -----------------------------------------------------------------------
    # Write results
    # -----------------------------------------------------------------------
    logger.info("=" * 40)
    logger.info("Writing results")

    # Normalize weakest dist keys
    norm_weakest = {
        "range_score": weakest_dist.get("range_score", 0) + weakest_dist.get("range", 0),
        "vol_score": weakest_dist.get("vol_score", 0) + weakest_dist.get("volume", 0),
        "thin_score": weakest_dist.get("thin_score", 0) + weakest_dist.get("thinness", 0),
        "body_score": weakest_dist.get("body_score", 0) + weakest_dist.get("body", 0),
    }

    output = {
        "audit_defects": [],
        "audit_fixes": [],
        "labeled_set": labeled_set,
        "threshold_sweep": sweep,
        "selected_threshold": selected_threshold,
        "selected_precision": selected_precision,
        "selected_recall": selected_recall,
        "full_catalog": full_catalog,
        "weakest_signal_distribution": norm_weakest,
        "spot_check": spot,
        "escalation_flags": escalation_flags,
        "processing_stats": {
            "total_events_attempted": len(all_results),
            "success": len(success_results),
            "errors": len(error_results),
            "skipped": len(skipped_results),
            "elapsed_sec": round(elapsed, 1),
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output, RESULTS_DIR / "phase_f0_results.json")
    logger.info(f"Results written to {RESULTS_DIR / 'phase_f0_results.json'}")

    # Also write full per-event results (without trajectories to keep size manageable)
    per_event_slim = []
    for r in all_results:
        slim = {k: v for k, v in r.items()
                if k not in ("range_scores", "vol_scores", "thin_scores",
                             "body_scores", "q_raw", "q_tilde", "traceback",
                             "signal_means_post30")}
        per_event_slim.append(slim)
    write_json_atomic(per_event_slim, RESULTS_DIR / "phase_f0_per_event.json")
    logger.info(f"Per-event results written to {RESULTS_DIR / 'phase_f0_per_event.json'}")

    # Cleanup checkpoints
    cleanup_checkpoints(PHASE_NAME)
    logger.info("Checkpoints cleaned up")

    # Report escalation flags
    if escalation_flags:
        logger.warning("=" * 60)
        logger.warning("ESCALATION FLAGS:")
        for flag in escalation_flags:
            logger.warning(f"  - {flag}")
        logger.warning("=" * 60)
    else:
        logger.info("No escalation flags. Phase F0 complete.")


if __name__ == "__main__":
    main()
