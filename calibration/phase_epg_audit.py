#!/usr/bin/env python3
"""
Phase D (EPG) -- Retroactive Audit
====================================
Re-evaluates Phase B/C/D analyses with the EPG mask applied.

For each training event, replays Hawkes + EPG to determine gate state at
burst time. Only events where ALL upstream layers pass are included:
  1. Setup Filter (already filtered in Phase C — all events in results passed)
  2. EPG PASS (not WARMUP, not FAIL) at burst time
  3. Hawkes burst onset (burst_trade_idx exists in Phase C results)

Then re-computes key Phase B/C/D metrics with and without the EPG mask,
producing a side-by-side comparison.

Writes to: results/epg/retroactive_audit.md
Reads from: training split only
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sys
import tempfile
import time
import traceback as tb_module
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.schemas.mom_db import FILTERED_DIR, CONFIG_DIR, NS_PER_SECOND
from data.loaders.trades import load_trades, list_events, _et_offset_ns
from data.loaders.quotes import load_quotes
from core.hawkes.engine import hawkes_replay_fixed_beta
from core.ofi.trade_ofi import compute_trade_ofi

# ── Constants ──────────────────────────────────────────────────────────

PHASE_NAME = "phase_epg_audit"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "epg"
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LN2 = math.log(2)

# EPG parameters (from config/epg_params.json)
K_MULTIPLIER = 5
HALF_LIFE_SEC = 300.0
PEAK_THRESHOLD_P = 0.65
WARMUP_SEC = 300.0


# ── Logging ────────────────────────────────────────────────────────────

def setup_logging() -> logging.Logger:
    LOG_DIR.mkdir(exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"{PHASE_NAME}_{timestamp}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | pid=%(process)d | %(message)s",
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(),
        ],
    )
    logger = logging.getLogger(PHASE_NAME)
    logger.info(f"Logging to {log_path}")
    return logger


log = setup_logging()


# ── Test split assertion ───────────────────────────────────────────────

def assert_test_split_not_touched(event_dates: list[str]) -> None:
    holdout_path = CONFIG_DIR / "holdout_boundary.json"
    with open(holdout_path) as f:
        boundary = json.load(f)
    boundary_date = boundary["test_split_start_date"]
    violations = [d for d in event_dates if d is not None and d >= boundary_date]
    if violations:
        raise ValueError(
            f"TEST SPLIT VIOLATION: {len(violations)} events at or after "
            f"holdout boundary {boundary_date}."
        )


# ── Utilities ──────────────────────────────────────────────────────────

def write_json_atomic(data, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=output_path.parent, suffix=".tmp", delete=False,
    ) as f:
        json.dump(data, f, indent=2)
        tmp_path = Path(f.name)
    os.replace(str(tmp_path), str(output_path))
    log.info(f"Written: {output_path}")


def compute_lambda_v_series(t_sec, prices, sizes, half_life_sec):
    """Compute exponentially decaying dollar volume intensity at each trade."""
    n = len(t_sec)
    lv = np.zeros(n, dtype=np.float64)
    if n == 0:
        return lv
    rate_const = LN2 / half_life_sec
    dv_0 = float(prices[0]) * float(sizes[0])
    lv[0] = dv_0 * rate_const
    for i in range(1, n):
        dt = t_sec[i] - t_sec[i - 1]
        decay = math.exp(-LN2 * dt / half_life_sec) if dt > 0 else 1.0
        dv = float(prices[i]) * float(sizes[i])
        lv[i] = lv[i - 1] * decay + dv * rate_const
    return lv


# ══════════════════════════════════════════════════════════════════════
#  WORKER — Determine EPG state at burst time
# ══════════════════════════════════════════════════════════════════════


def _process_event(args: dict) -> dict:
    """Determine EPG PASS/FAIL/WARMUP at burst time for one event."""
    ticker = args["ticker"]
    date = args["date"]
    mom_pct = args["mom_pct"]
    event_idx = args["event_idx"]
    burst_trade_idx = args["burst_trade_idx"]
    burst_t_sec_expected = args.get("burst_t_sec")
    lambda_ref = args["lambda_ref"]

    try:
        td = load_trades(ticker, date, mom_pct)
        N = td.n_trades
        if N < 30 or burst_trade_idx >= N:
            return {
                "ticker": ticker, "date": date, "event_idx": event_idx,
                "status": "skipped", "reason": "insufficient trades or invalid burst idx",
            }

        # ── Hawkes replay to get lambda_hat ──
        hawkes_cfg = args.get("hawkes_cfg")
        hawkes_median = args["hawkes_median"]
        rho_E = hawkes_median.get("rho", 0.9999)

        if hawkes_cfg is not None:
            fp = hawkes_cfg["final_params"]
        else:
            fp = hawkes_median

        # Load quotes for side classification
        qd = load_quotes(ticker, date, mom_pct)
        if qd is None or qd.n_quotes < 10:
            return {
                "ticker": ticker, "date": date, "event_idx": event_idx,
                "status": "skipped", "reason": "insufficient quotes",
            }

        # Classify sides
        q_bar_cfg = args["q_bar_cfg"]
        tier = args.get("tier", "wide")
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
        sides = ofi_result.sides

        # Replay
        lam_buy_out = np.zeros(N, dtype=np.float64)
        lam_sell_out = np.zeros(N, dtype=np.float64)
        E_out = np.zeros(N, dtype=np.float64)
        Edot_out = np.zeros(N, dtype=np.float64)

        hawkes_replay_fixed_beta(
            t_sec=td.t_sec, sides=sides,
            alpha_self_buy=fp["alpha_buy_self"],
            alpha_cross_buy=fp["alpha_buy_cross"],
            alpha_self_sell=fp["alpha_sell_self"],
            alpha_cross_sell=fp["alpha_sell_cross"],
            mu_buy=fp["mu_buy"],
            mu_sell=fp["mu_sell"],
            beta_mle=fp["beta"],
            rho_E=rho_E,
            lam_buy_out=lam_buy_out, lam_sell_out=lam_sell_out,
            E_out=E_out, Edot_out=Edot_out,
        )

        lambda_hat = lam_buy_out + lam_sell_out

        # ── Find T_event (k=5 crossing) ──
        threshold = K_MULTIPLIER * lambda_ref
        t_event_idx = None
        for i in range(N):
            if lambda_hat[i] > threshold:
                t_event_idx = i
                break

        if t_event_idx is None:
            return {
                "ticker": ticker, "date": date, "event_idx": event_idx,
                "status": "success",
                "epg_state": "NO_CROSSING",
                "epg_pass": False,
                "burst_trade_idx": burst_trade_idx,
            }

        t_event_sec = td.t_sec[t_event_idx]
        burst_t_sec = td.t_sec[burst_trade_idx]

        # ── Check timing relative to T_event ──
        if burst_trade_idx < t_event_idx:
            # Burst happened before T_event
            return {
                "ticker": ticker, "date": date, "event_idx": event_idx,
                "status": "success",
                "epg_state": "BEFORE_T_EVENT",
                "epg_pass": False,
                "burst_trade_idx": burst_trade_idx,
                "t_event_sec": float(t_event_sec),
                "burst_t_sec": float(burst_t_sec),
            }

        time_since_t_event = burst_t_sec - t_event_sec

        if time_since_t_event < WARMUP_SEC:
            return {
                "ticker": ticker, "date": date, "event_idx": event_idx,
                "status": "success",
                "epg_state": "WARMUP",
                "epg_pass": False,
                "burst_trade_idx": burst_trade_idx,
                "t_event_sec": float(t_event_sec),
                "burst_t_sec": float(burst_t_sec),
                "time_since_t_event": float(time_since_t_event),
            }

        # ── Compute lambda_V and check threshold at burst ──
        lv = compute_lambda_v_series(td.t_sec, td.prices, td.sizes, HALF_LIFE_SEC)

        # Running peak from T_event to burst
        lv_post = lv[t_event_idx:burst_trade_idx + 1]
        if len(lv_post) == 0:
            return {
                "ticker": ticker, "date": date, "event_idx": event_idx,
                "status": "success",
                "epg_state": "NO_DATA",
                "epg_pass": False,
                "burst_trade_idx": burst_trade_idx,
            }

        running_peak = np.maximum.accumulate(lv_post)
        lv_at_burst = lv[burst_trade_idx]
        peak_at_burst = running_peak[-1]
        threshold_at_burst = PEAK_THRESHOLD_P * peak_at_burst

        if lv_at_burst >= threshold_at_burst:
            epg_state = "PASS"
            epg_pass = True
        else:
            epg_state = "FAIL"
            epg_pass = False

        return {
            "ticker": ticker, "date": date, "event_idx": event_idx,
            "status": "success",
            "epg_state": epg_state,
            "epg_pass": epg_pass,
            "burst_trade_idx": burst_trade_idx,
            "t_event_sec": float(t_event_sec),
            "burst_t_sec": float(burst_t_sec),
            "time_since_t_event": float(time_since_t_event),
            "lv_at_burst": float(lv_at_burst),
            "peak_at_burst": float(peak_at_burst),
            "threshold_at_burst": float(threshold_at_burst),
        }

    except Exception as e:
        return {
            "ticker": ticker, "date": date, "event_idx": event_idx,
            "status": "error", "error": str(e),
            "traceback": tb_module.format_exc(),
        }


# ══════════════════════════════════════════════════════════════════════
#  POST-PROCESSING — Compare metrics with/without EPG mask
# ══════════════════════════════════════════════════════════════════════


def compute_perm_frac(delta_5s, delta_60s):
    """OLS slope of delta_60s on delta_5s."""
    mask = np.isfinite(delta_5s) & np.isfinite(delta_60s)
    x = delta_5s[mask]
    y = delta_60s[mask]
    if len(x) < 10:
        return None, None, len(x)
    xm = x - x.mean()
    ym = y - y.mean()
    denom = np.dot(xm, xm)
    if denom < 1e-12:
        return None, None, len(x)
    slope = np.dot(xm, ym) / denom
    r2 = (np.dot(xm, ym) ** 2) / (denom * np.dot(ym, ym)) if np.dot(ym, ym) > 0 else 0
    return float(slope), float(r2), len(x)


def run_comparison(phase_c_results, phase_d_results, epg_mask):
    """
    Re-compute key Phase B/C/D metrics with and without EPG mask.
    Returns a comparison dict.
    """
    # Index Phase D by key
    d_by_key = {(r["ticker"], r["date"]): r for r in phase_d_results
                if r.get("status") == "success"}

    # Build arrays for all events and EPG-filtered events
    all_events = []
    epg_events = []

    for r in phase_c_results:
        if r.get("status") != "success":
            continue
        key = (r["ticker"], r["date"])
        d_result = d_by_key.get(key, {})

        entry = {
            "key": key,
            "tier": r.get("tier", "wide"),
            "delta_mid_5s": r.get("delta_mid_5s"),
            "delta_mid_60s": r.get("delta_mid_60s"),
            "E_at_burst": r.get("E_at_burst"),
            "E_peak": r.get("E_peak"),
            "exhaustion_E": r.get("exhaustion_E"),
            "is_clean": r.get("is_clean", False),
            "ambiguity_rate": r.get("ambiguity_rate"),
            "ofi_norm_at_burst": r.get("ofi_norm_at_burst"),
            "n_base": r.get("n_base"),
            "burst_t_sec": r.get("burst_t_sec"),
            "mid_at_burst": r.get("mid_at_burst"),
            "direction": d_result.get("direction"),
            "va_at_burst": d_result.get("va_at_burst"),
            "va_positive_at_burst": d_result.get("va_positive_at_burst"),
            "pnl_60s": d_result.get("pnl_60s"),
            "exit3_results": d_result.get("exit3_results", {}),
        }
        all_events.append(entry)
        if epg_mask.get(key, False):
            epg_events.append(entry)

    comparison = {}

    # ── Metric 1: perm_frac per tier ──
    for label, subset in [("all", all_events), ("epg_pass", epg_events)]:
        for tier in ["tight", "medium", "wide"]:
            tier_entries = [e for e in subset if e["tier"] == tier and e["is_clean"]]
            d5 = np.array([e["delta_mid_5s"] for e in tier_entries
                           if e["delta_mid_5s"] is not None], dtype=np.float64)
            d60 = np.array([e["delta_mid_60s"] for e in tier_entries
                            if e["delta_mid_60s"] is not None], dtype=np.float64)
            min_len = min(len(d5), len(d60))
            slope, r2, n = compute_perm_frac(d5[:min_len], d60[:min_len])
            comparison.setdefault("perm_frac", {})[f"{label}_{tier}"] = {
                "slope": slope, "r2": r2, "n": n,
            }

    # ── Metric 2: Ambiguity rate ──
    for label, subset in [("all", all_events), ("epg_pass", epg_events)]:
        amb_rates = [e["ambiguity_rate"] for e in subset
                     if e["ambiguity_rate"] is not None]
        if amb_rates:
            comparison.setdefault("ambiguity_rate", {})[label] = {
                "median": round(float(np.median(amb_rates)), 4),
                "mean": round(float(np.mean(amb_rates)), 4),
                "n": len(amb_rates),
            }

    # ── Metric 3: EXIT 2 exhaustion E distribution ──
    for label, subset in [("all", all_events), ("epg_pass", epg_events)]:
        exh = [e["exhaustion_E"] for e in subset
               if e["exhaustion_E"] is not None and np.isfinite(e["exhaustion_E"])]
        if exh:
            arr = np.array(exh)
            comparison.setdefault("exit2_exhaustion_E", {})[label] = {
                "median": round(float(np.median(arr)), 4),
                "p25": round(float(np.percentile(arr, 25)), 4),
                "p75": round(float(np.percentile(arr, 75)), 4),
                "mean": round(float(np.mean(arr)), 4),
                "n": len(exh),
            }

    # ── Metric 4: EXIT 3 fire rate and PnL impact ──
    for label, subset in [("all", all_events), ("epg_pass", epg_events)]:
        e3_fires = 0
        e3_pnl_captured = []
        e3_total = 0
        for e in subset:
            e3 = e["exit3_results"].get("0.7", {})
            if not e3:
                continue
            e3_total += 1
            if e3.get("exit_type") == "EXIT_3":
                e3_fires += 1
                pnl = e3.get("pnl_at_exit")
                if pnl is not None:
                    e3_pnl_captured.append(pnl)
        comparison.setdefault("exit3", {})[label] = {
            "fire_rate": round(e3_fires / max(e3_total, 1), 4),
            "n_fires": e3_fires,
            "n_total": e3_total,
            "median_pnl": round(float(np.median(e3_pnl_captured)), 4) if e3_pnl_captured else None,
            "mean_pnl": round(float(np.mean(e3_pnl_captured)), 4) if e3_pnl_captured else None,
        }

    # ── Metric 5: vol_accel at burst (positive rate) ──
    for label, subset in [("all", all_events), ("epg_pass", epg_events)]:
        va_pos = sum(1 for e in subset if e.get("va_positive_at_burst"))
        va_total = sum(1 for e in subset if e.get("va_at_burst") is not None)
        comparison.setdefault("vol_accel_at_burst", {})[label] = {
            "positive_rate": round(va_pos / max(va_total, 1), 4),
            "n_positive": va_pos,
            "n_total": va_total,
        }

    # ── Metric 6: PnL 60s distribution ──
    for label, subset in [("all", all_events), ("epg_pass", epg_events)]:
        pnls = [e["pnl_60s"] for e in subset
                if e.get("pnl_60s") is not None and np.isfinite(e["pnl_60s"])]
        if pnls:
            arr = np.array(pnls)
            comparison.setdefault("pnl_60s", {})[label] = {
                "median": round(float(np.median(arr)), 4),
                "mean": round(float(np.mean(arr)), 4),
                "pct_positive": round(float(np.mean(arr > 0) * 100), 1),
                "n": len(pnls),
            }

    # ── Metric 7: OFI_norm at burst ──
    for label, subset in [("all", all_events), ("epg_pass", epg_events)]:
        ofi_vals = [e["ofi_norm_at_burst"] for e in subset
                    if e.get("ofi_norm_at_burst") is not None
                    and np.isfinite(e["ofi_norm_at_burst"])]
        if ofi_vals:
            arr = np.array(ofi_vals)
            comparison.setdefault("ofi_norm_at_burst", {})[label] = {
                "median": round(float(np.median(arr)), 4),
                "mean": round(float(np.mean(arr)), 4),
                "n": len(ofi_vals),
            }

    # ── Summary counts ──
    comparison["event_counts"] = {
        "all_phase_c": len(all_events),
        "epg_pass": len(epg_events),
        "epg_filter_rate": round(len(epg_events) / max(len(all_events), 1), 4),
    }

    return comparison


def write_audit_report(comparison, epg_state_counts, output_path):
    """Generate retroactive_audit.md."""
    lines = [
        "# Phase D (EPG) — Retroactive Audit",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## EPG State at Burst Time",
        "",
        "| State | Count | % |",
        "|-------|-------|---|",
    ]

    total = sum(epg_state_counts.values())
    for state in ["PASS", "WARMUP", "BEFORE_T_EVENT", "FAIL", "NO_CROSSING", "NO_DATA"]:
        n = epg_state_counts.get(state, 0)
        pct = n / max(total, 1) * 100
        lines.append(f"| {state} | {n} | {pct:.1f}% |")
    lines.append(f"| **Total** | **{total}** | |")
    lines.append("")

    ec = comparison["event_counts"]
    lines.append(f"**EPG pass rate at burst:** {ec['epg_filter_rate']:.1%} "
                 f"({ec['epg_pass']}/{ec['all_phase_c']})")
    lines.append("")

    # perm_frac comparison
    lines.append("## perm_frac per Tier (Phase C)")
    lines.append("")
    lines.append("| Tier | All: slope | All: R² | All: n | EPG: slope | EPG: R² | EPG: n | Change |")
    lines.append("|------|-----------|---------|--------|-----------|---------|--------|--------|")
    pf = comparison.get("perm_frac", {})
    for tier in ["tight", "medium", "wide"]:
        a = pf.get(f"all_{tier}", {})
        e = pf.get(f"epg_pass_{tier}", {})
        a_slope = a.get("slope")
        e_slope = e.get("slope")
        if a_slope is not None and e_slope is not None and abs(a_slope) > 1e-6:
            change = (e_slope - a_slope) / abs(a_slope) * 100
            change_str = f"{change:+.1f}%"
            if abs(change) > 10:
                change_str += " **FLAG**"
        else:
            change_str = "N/A"
        lines.append(
            f"| {tier} | {_fmt(a_slope)} | {_fmt(a.get('r2'))} | {a.get('n', 0)} "
            f"| {_fmt(e_slope)} | {_fmt(e.get('r2'))} | {e.get('n', 0)} | {change_str} |"
        )
    lines.append("")

    # Ambiguity rate
    lines.append("## Ambiguity Rate (Phase B)")
    lines.append("")
    amb = comparison.get("ambiguity_rate", {})
    a_amb = amb.get("all", {})
    e_amb = amb.get("epg_pass", {})
    lines.append(f"- All events: median={a_amb.get('median', 'N/A')}, n={a_amb.get('n', 0)}")
    lines.append(f"- EPG pass: median={e_amb.get('median', 'N/A')}, n={e_amb.get('n', 0)}")
    if a_amb.get("median") and e_amb.get("median"):
        change = (e_amb["median"] - a_amb["median"]) / abs(a_amb["median"]) * 100
        flag = " **FLAG**" if abs(change) > 10 else ""
        lines.append(f"- Change: {change:+.1f}%{flag}")
    lines.append("")

    # EXIT 2 exhaustion
    lines.append("## EXIT 2 Exhaustion E Distribution (Phase C)")
    lines.append("")
    lines.append("| Subset | Median | P25 | P75 | n |")
    lines.append("|--------|--------|-----|-----|---|")
    exh = comparison.get("exit2_exhaustion_E", {})
    for label in ["all", "epg_pass"]:
        d = exh.get(label, {})
        lines.append(f"| {label} | {_fmt(d.get('median'))} | {_fmt(d.get('p25'))} "
                     f"| {_fmt(d.get('p75'))} | {d.get('n', 0)} |")
    lines.append("")

    # EXIT 3
    lines.append("## EXIT 3 (Phase D)")
    lines.append("")
    e3 = comparison.get("exit3", {})
    a_e3 = e3.get("all", {})
    e_e3 = e3.get("epg_pass", {})
    lines.append(f"- All: fire_rate={a_e3.get('fire_rate', 'N/A')}, "
                 f"n_fires={a_e3.get('n_fires', 0)}/{a_e3.get('n_total', 0)}, "
                 f"median_pnl={_fmt(a_e3.get('median_pnl'))}")
    lines.append(f"- EPG pass: fire_rate={e_e3.get('fire_rate', 'N/A')}, "
                 f"n_fires={e_e3.get('n_fires', 0)}/{e_e3.get('n_total', 0)}, "
                 f"median_pnl={_fmt(e_e3.get('median_pnl'))}")
    lines.append("")

    # Vol accel
    lines.append("## Volume Acceleration at Burst (Phase D)")
    lines.append("")
    va = comparison.get("vol_accel_at_burst", {})
    a_va = va.get("all", {})
    e_va = va.get("epg_pass", {})
    lines.append(f"- All: positive_rate={a_va.get('positive_rate', 'N/A')}, "
                 f"n={a_va.get('n_positive', 0)}/{a_va.get('n_total', 0)}")
    lines.append(f"- EPG pass: positive_rate={e_va.get('positive_rate', 'N/A')}, "
                 f"n={e_va.get('n_positive', 0)}/{e_va.get('n_total', 0)}")
    lines.append("")

    # PnL 60s
    lines.append("## PnL at 60s (Phase D)")
    lines.append("")
    pnl = comparison.get("pnl_60s", {})
    a_pnl = pnl.get("all", {})
    e_pnl = pnl.get("epg_pass", {})
    lines.append(f"- All: median=${_fmt(a_pnl.get('median'))}, "
                 f"mean=${_fmt(a_pnl.get('mean'))}, "
                 f"%pos={a_pnl.get('pct_positive', 'N/A')}%, n={a_pnl.get('n', 0)}")
    lines.append(f"- EPG pass: median=${_fmt(e_pnl.get('median'))}, "
                 f"mean=${_fmt(e_pnl.get('mean'))}, "
                 f"%pos={e_pnl.get('pct_positive', 'N/A')}%, n={e_pnl.get('n', 0)}")
    lines.append("")

    # OFI norm
    lines.append("## OFI_norm at Burst (Phase B)")
    lines.append("")
    ofi = comparison.get("ofi_norm_at_burst", {})
    a_ofi = ofi.get("all", {})
    e_ofi = ofi.get("epg_pass", {})
    lines.append(f"- All: median={_fmt(a_ofi.get('median'))}, n={a_ofi.get('n', 0)}")
    lines.append(f"- EPG pass: median={_fmt(e_ofi.get('median'))}, n={e_ofi.get('n', 0)}")
    lines.append("")

    # Flags summary
    lines.append("## Threshold Change Flags (>10% relative)")
    lines.append("")
    flags = []
    for tier in ["tight", "medium", "wide"]:
        a = pf.get(f"all_{tier}", {})
        e = pf.get(f"epg_pass_{tier}", {})
        if a.get("slope") and e.get("slope") and abs(a["slope"]) > 1e-6:
            change = abs((e["slope"] - a["slope"]) / a["slope"] * 100)
            if change > 10:
                flags.append(f"perm_frac ({tier}): {change:.1f}% change")
    if a_amb.get("median") and e_amb.get("median") and abs(a_amb["median"]) > 1e-6:
        change = abs((e_amb["median"] - a_amb["median"]) / a_amb["median"] * 100)
        if change > 10:
            flags.append(f"ambiguity_rate: {change:.1f}% change")

    if flags:
        for f_str in flags:
            lines.append(f"- **{f_str}**")
    else:
        lines.append("- None. All thresholds within 10% of original values.")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("**Owner must review this audit before Phase E begins.**")

    text = "\n".join(lines)
    with open(output_path, "w") as f:
        f.write(text)
    log.info(f"Written audit report: {output_path}")


def _fmt(val):
    if val is None:
        return "N/A"
    return f"{val:.4f}"


# ══════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════


def parse_args():
    parser = argparse.ArgumentParser(description="Phase D (EPG) -- Retroactive Audit")
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load event catalog (training only) ──
    all_events = list_events(min_mom=50.0, require_date=True)
    holdout_path = CONFIG_DIR / "holdout_boundary.json"
    with open(holdout_path) as f:
        boundary = json.load(f)
    train_end = boundary["train_end_date"]
    events = [e for e in all_events if e["date"] < train_end]
    assert_test_split_not_touched([e["date"] for e in events])
    log.info(f"Training events: {len(events)}")

    # ── Load Phase C results (for burst_trade_idx) ──
    phase_c_path = (
        Path(__file__).resolve().parent.parent
        / "results" / "phase_c" / "phase_c_full_results.json"
    )
    with open(phase_c_path) as f:
        txt = re.sub(r": NaN", ": null", f.read())
    phase_c_results = json.loads(txt)
    c_by_key = {}
    for r in phase_c_results:
        if r.get("status") == "success":
            c_by_key[(r["ticker"], r["date"])] = r
    log.info(f"Loaded {len(c_by_key)} Phase C results")

    # ── Load Phase D results ──
    phase_d_path = (
        Path(__file__).resolve().parent.parent
        / "results" / "phase_d" / "phase_d_full_results.json"
    )
    with open(phase_d_path) as f:
        txt = re.sub(r": NaN", ": null", f.read())
    phase_d_results = json.loads(txt)
    log.info(f"Loaded {len(phase_d_results)} Phase D results")

    # ── Load Hawkes params ──
    hawkes_path = CONFIG_DIR / "hawkes_params.json"
    with open(hawkes_path) as f:
        hawkes_median = json.load(f)

    phase_a_path = (
        Path(__file__).resolve().parent.parent
        / "results" / "phase_a" / "production_fit_results.json"
    )
    per_event_params = {}
    if phase_a_path.exists():
        with open(phase_a_path) as f:
            phase_a_results = json.load(f)
        for r in phase_a_results:
            if r.get("status") == "success" and "final_params" in r:
                per_event_params[(r["ticker"], r["date"])] = r

    qbar_path = CONFIG_DIR / "q_bar_tiers.json"
    with open(qbar_path) as f:
        q_bar_cfg = json.load(f)

    # ── Build work items (only events with Phase C burst data) ──
    work_items = []
    for i, ev in enumerate(events):
        key = (ev["ticker"], ev["date"])
        c_result = c_by_key.get(key)
        if c_result is None:
            continue
        burst_idx = c_result.get("burst_trade_idx")
        if burst_idx is None:
            continue

        work_items.append({
            "ticker": ev["ticker"],
            "date": ev["date"],
            "mom_pct": ev["mom_pct"],
            "event_idx": i,
            "burst_trade_idx": burst_idx,
            "burst_t_sec": c_result.get("burst_t_sec"),
            "lambda_ref": c_result.get("lambda_ref", hawkes_median.get("mu_buy", 0.5) + hawkes_median.get("mu_sell", 0.5)),
            "tier": c_result.get("tier", "wide"),
            "hawkes_cfg": per_event_params.get(key),
            "hawkes_median": hawkes_median,
            "q_bar_cfg": q_bar_cfg,
        })

    if args.max_events:
        work_items = work_items[:args.max_events]

    log.info(f"Work items: {len(work_items)}")

    # ── Process in parallel ──
    t0 = time.time()
    epg_results = []
    n_success = 0
    n_err = 0

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(_process_event, item): item for item in work_items}
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as e:
                item = futures[future]
                log.error(f"Worker exception: {item['ticker']} {item['date']}: {e}")
                result = {"ticker": item["ticker"], "date": item["date"],
                          "status": "error", "error": str(e)}

            epg_results.append(result)
            if result["status"] == "success":
                n_success += 1
            elif result["status"] == "error":
                n_err += 1
                log.error(f"Event {result.get('ticker')} {result.get('date')} "
                          f"error: {result.get('error')}")
            elif result["status"] == "skipped":
                log.warning(f"Skipped {result.get('ticker')} {result.get('date')}: "
                            f"{result.get('reason')}")

            done = len(epg_results)
            if done % 500 == 0:
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed > 0 else 0
                log.info(f"Progress: {done}/{len(work_items)} ({100*done/len(work_items):.1f}%) "
                         f"Rate: {rate:.1f}/s")

    elapsed = time.time() - t0
    log.info(f"EPG state determination: {len(epg_results)} events in {elapsed:.1f}s "
             f"(success={n_success}, errors={n_err})")

    # ── Build EPG mask ──
    epg_mask = {}
    epg_state_counts = defaultdict(int)
    for r in epg_results:
        if r["status"] != "success":
            continue
        key = (r["ticker"], r["date"])
        epg_mask[key] = r.get("epg_pass", False)
        epg_state_counts[r.get("epg_state", "UNKNOWN")] += 1

    n_pass = sum(1 for v in epg_mask.values() if v)
    n_fail = sum(1 for v in epg_mask.values() if not v)
    log.info(f"EPG mask: {n_pass} PASS, {n_fail} FAIL/WARMUP/etc")
    log.info(f"EPG state distribution: {dict(epg_state_counts)}")

    # ── Filter Phase C results to training events ──
    training_keys = set((e["ticker"], e["date"]) for e in events)
    phase_c_train = [r for r in phase_c_results
                     if r.get("status") == "success"
                     and (r["ticker"], r["date"]) in training_keys]
    phase_d_train = [r for r in phase_d_results
                     if r.get("status") == "success"
                     and (r["ticker"], r["date"]) in training_keys]
    log.info(f"Training Phase C events: {len(phase_c_train)}, Phase D: {len(phase_d_train)}")

    # ── Run comparison ──
    comparison = run_comparison(phase_c_train, phase_d_train, epg_mask)

    # ── Save results ──
    write_json_atomic(comparison, RESULTS_DIR / "retroactive_audit_data.json")
    write_json_atomic(dict(epg_state_counts), RESULTS_DIR / "epg_state_at_burst.json")

    write_audit_report(comparison, epg_state_counts,
                       RESULTS_DIR / "retroactive_audit.md")

    log.info("Retroactive audit complete.")


if __name__ == "__main__":
    main()
