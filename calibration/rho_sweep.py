"""
Phase A — Forgetting Rate (rho) Sensitivity Sweep

Fits Hawkes on a subsample of training events for multiple rho values,
evaluates on validation set, and reports the optimal rho.

Usage:
    cd d:\\Trading Research\\hawkes-ofi-impact
    python -m calibration.rho_sweep [--n-train 100] [--K 7]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

# ── Project imports ─────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.schemas.mom_db import FILTERED_DIR, CONFIG_DIR
from data.loaders.trades import load_trades
from data.loaders.quotes import load_quotes
from core.hawkes.engine import (
    hawkes_log_likelihood, beta_base_for_K, _branching_ratio_2x2,
)
from core.hawkes.forgetting import fit_hawkes_forgetting
from calibration.phase_a_hawkes import classify_sides, _warmup_numba

# ── Logging ─────────────────────────────────────────────────────────────
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_DIR.mkdir(exist_ok=True)
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "phase_a"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "rho_sweep.log", mode="a"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)


# ── Single event fitting (reused from phase_a) ─────────────────────────

def _fit_single_event_rho(args: dict) -> dict | None:
    """Fit Hawkes on a single event with a given rho."""
    ticker = args["ticker"]
    date = args["date"]
    K = args["K"]
    rho = args["rho"]

    beta_base = beta_base_for_K(K)

    try:
        candidates = list(FILTERED_DIR.glob(f"{ticker}_{date}_*"))
        if not candidates:
            return None
        mom = float(candidates[0].name.split("_")[2])
        trades = load_trades(ticker, date, mom)
    except Exception:
        return None

    if trades.n_trades < 100:
        return None

    duration = trades.t_sec[-1] if trades.n_trades > 1 else 0.0
    if duration < 1.0:
        return None
    lambda_ref = trades.n_trades / duration

    try:
        candidates = list(FILTERED_DIR.glob(f"{ticker}_{date}_*"))
        qpath = candidates[0] / "quotes.parquet" if candidates else None
        if qpath and qpath.exists():
            mom = float(candidates[0].name.split("_")[2])
            quotes = load_quotes(ticker, date, mom)
        else:
            quotes = None
    except Exception:
        quotes = None

    sides = classify_sides(trades, quotes)
    T = float(trades.t_sec[-1])

    try:
        params = fit_hawkes_forgetting(
            t_sec=trades.t_sec,
            sides=sides,
            beta_base=beta_base,
            K=K,
            rho=rho,
            lambda_ref=lambda_ref,
            T=T,
            symmetric=True,
            n_restarts=3,
        )
    except Exception as e:
        return {"ticker": ticker, "date": date, "rho": rho, "error": str(e)}

    n_base = float(_branching_ratio_2x2(
        params.alpha_buy_self, params.alpha_buy_cross,
        params.alpha_sell_self, params.alpha_sell_cross,
        beta_base,
    ))

    return {
        "ticker": ticker,
        "date": date,
        "K": K,
        "rho": rho,
        "n_trades": trades.n_trades,
        "lambda_ref": lambda_ref,
        "log_likelihood": params.log_likelihood,
        "n_base": n_base,
        "mu_buy": params.mu_buy,
        "mu_sell": params.mu_sell,
        "alpha_buy_self": params.alpha_buy_self.tolist(),
        "alpha_buy_cross": params.alpha_buy_cross.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description="Phase A: Forgetting Rate Sweep")
    parser.add_argument("--n-train", type=int, default=100, help="Training subsample size")
    parser.add_argument("--K", type=int, default=7, help="Kernel count")
    args = parser.parse_args()

    t_start = time.perf_counter()
    log.info("=" * 60)
    log.info("Phase A — Forgetting Rate (rho) Sweep")
    log.info(f"K={args.K}, n_train={args.n_train}")
    log.info("=" * 60)

    # ── Load splits ─────────────────────────────────────────────────
    splits_path = CONFIG_DIR / "splits.json"
    with open(splits_path) as f:
        splits = json.load(f)

    holdout_path = CONFIG_DIR / "holdout_boundary.json"
    with open(holdout_path) as f:
        holdout = json.load(f)

    train_events = splits["train"][:args.n_train]
    val_events = splits["validation"][:50]  # Cap validation at 50
    test_boundary = holdout["test_split_start_date"]

    # Safety: no test-split contamination
    for ev in train_events + val_events:
        assert ev["date"] < test_boundary

    log.info(f"Train subsample: {len(train_events)} events")
    log.info(f"Validation: {len(val_events)} events")

    # ── Warmup ──────────────────────────────────────────────────────
    _warmup_numba()

    # ── Sweep rho values ──────────────────────────────────────────────
    rho_values = [0.990, 0.995, 0.999, 0.9995, 0.9999]
    K = args.K
    beta_base = beta_base_for_K(K)

    results = {}
    for rho in rho_values:
        log.info(f"--- rho = {rho} ---")

        # Effective memory window (in events)
        eff_window = 1.0 / max(1.0 - rho, 1e-10)
        log.info(f"  Effective memory window: {eff_window:.0f} events")

        # Fit on training subsample
        fit_args = [
            {"ticker": e["ticker"], "date": e["date"], "K": K, "rho": rho}
            for e in train_events
        ]

        with Pool(10) as pool:
            fits = pool.map(_fit_single_event_rho, fit_args)

        fits = [f for f in fits if f is not None and "error" not in f]
        if not fits:
            log.warning(f"rho={rho}: no successful fits")
            continue

        # Train metrics
        train_lls = [f["log_likelihood"] for f in fits]
        n_bases = [f["n_base"] for f in fits]
        mu_buys = [f["mu_buy"] for f in fits]

        # Median params for validation
        median_mu_buy = float(np.median(mu_buys))
        median_mu_sell = float(np.median([f["mu_buy"] for f in fits]))
        alpha_bs = np.median([f["alpha_buy_self"] for f in fits], axis=0)
        alpha_bc = np.median([f["alpha_buy_cross"] for f in fits], axis=0)

        # Validation LL with median params
        val_lls = []
        for ve in val_events:
            try:
                candidates = list(FILTERED_DIR.glob(f"{ve['ticker']}_{ve['date']}_*"))
                if not candidates:
                    continue
                mom = float(candidates[0].name.split("_")[2])
                vt = load_trades(ve["ticker"], ve["date"], mom)
                if vt.n_trades < 100:
                    continue
                try:
                    vq = load_quotes(ve["ticker"], ve["date"], mom)
                except Exception:
                    vq = None
                vsides = classify_sides(vt, vq)
                lam_ref = vt.n_trades / max(vt.t_sec[-1], 1.0)
                vT = float(vt.t_sec[-1])
                vll = float(hawkes_log_likelihood(
                    vt.t_sec, vsides,
                    alpha_bs, alpha_bc, alpha_bs, alpha_bc,
                    median_mu_buy, median_mu_sell,
                    beta_base, lam_ref, vT, 0.01, 0.1,
                ))
                val_lls.append(vll)
            except Exception:
                continue

        val_median_ll = float(np.median(val_lls)) if val_lls else float("nan")

        results[str(rho)] = {
            "rho": rho,
            "effective_window_events": eff_window,
            "n_fits": len(fits),
            "train_median_ll": float(np.median(train_lls)),
            "train_mean_ll": float(np.mean(train_lls)),
            "val_median_ll": val_median_ll,
            "val_n_events": len(val_lls),
            "n_base_median": float(np.median(n_bases)),
            "mu_buy_median": median_mu_buy,
            "median_alpha_buy_self": alpha_bs.tolist(),
        }

        log.info(
            f"  rho={rho}: {len(fits)} fits, train LL={float(np.median(train_lls)):.1f}, "
            f"val LL={val_median_ll:.1f}, n_base={float(np.median(n_bases)):.3f}"
        )

    # ── Select best rho by validation LL ──────────────────────────────
    if results:
        best_rho = max(results.values(), key=lambda r: r.get("val_median_ll", -np.inf))
        log.info(f"=== Selected rho = {best_rho['rho']} (val LL = {best_rho['val_median_ll']:.1f}) ===")
    else:
        best_rho = {"rho": 0.999, "val_median_ll": float("nan")}
        log.warning("No successful fits. Defaulting to rho=0.999.")

    # ── Save results ────────────────────────────────────────────────
    output = {
        "sweep_results": results,
        "selected_rho": best_rho["rho"],
        "K": K,
        "n_train": len(train_events),
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
    }
    out_path = RESULTS_DIR / "rho_sweep.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    log.info(f"Results saved: {out_path}")

    elapsed = time.perf_counter() - t_start
    log.info("=" * 60)
    log.info(f"rho sweep complete in {elapsed:.1f}s")
    log.info(f"Selected rho: {best_rho['rho']}")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
