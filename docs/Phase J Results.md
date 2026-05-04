---
tags:
  - type/results
  - domain/backtest
  - project/hawkes-ofi-impact
  - status/approved
created: 2026-04-08
---
# Phase J Results — Runner Improvements: EXIT_2 Floor, Sell Ratio Gate, Post-Entry OFI, EXIT_5

**Date:** 2026-04-08 (J1–J3) / 2026-04-10 (J4)
**Baseline:** Phase H full val — PF=1.5297, 160,710 trades, 1,088 events
**Status:** Complete (Approved)

See also: [Phase J4 Results.md](Phase J4 Results.md) for the EXIT_5 sweep detail.

---

## J1 — EXIT_2 Floor Revert

EXIT_2 floor reverted from 8.0s (set in H2) back to 5.0s, matching the pre-H2 behavior. The 8.0s floor was evaluated in H3 and found to reduce PF by 1.2% by holding trades past early EXIT_2 signals. Reverting to 5.0s restores original timing.

| Parameter | Before (H2) | After (J1) |
|-----------|-------------|------------|
| `exit2_floor_sec` | 8.0s | 5.0s |

File changed: `config/exit_params.json`

---

## J2 — Sell Ratio Gate

### Original Escalation

No threshold in [0.40, 0.65] satisfied EXIT_1 drop ≥ 3pp AND retention ≥ 70% simultaneously.

### Sweep Results

| Threshold | Retention% | PF | EXIT_1% | EXIT_1 Drop (pp) |
|-----------|-----------|-----|---------|-----------------|
| 0.400 | 35.1 | 1.7907 | 33.3 | 2.53 |
| 0.425 | 42.0 | 1.7665 | 33.6 | 2.26 |
| 0.450 | 49.3 | 1.7662 | 33.9 | 1.93 |
| 0.475 | 56.2 | 1.7215 | 34.3 | 1.50 |
| 0.500 | 63.6 | 1.7032 | 34.5 | 1.34 |
| **0.525** | **70.6** | **1.6848** | **34.5** | **1.38** |
| 0.550 | 76.7 | 1.6857 | 34.6 | 1.25 |

Baseline: n=14,898, PF=1.5313, EXIT_1%=35.8%

### Escalation Finding

EXIT_1% is nearly uniformly distributed across sell_ratio values. The 3pp EXIT_1 drop criterion was not achievable without cutting 65%+ of trades. The filter improves overall trade quality (PF) but does not selectively remove stop-hit trades.

### Revised Criteria Applied

| Criterion | Requirement | Value at 0.525 | Pass |
|-----------|-------------|----------------|------|
| PF improvement | ≥ 8% | +10.0% | YES |
| Retention | ≥ 65% | 70.6% | YES |
| EXIT_1% vs baseline | Must not increase | 34.5% vs 35.8% | YES |

**Selected threshold: 0.525.** Entries blocked when `sell_ratio_at_entry > 0.525`.

Runner change: loads `config/sell_ratio_params.json`; skips entry if sell_ratio > 0.525; adds `sell_ratio_at_entry` to trade records; neutral fallback if config absent.

---

## J3 — Post-Entry OFI Empirical Analysis

**Input:** 160,710 trades from `results/phase_h/h4_full_val/backtest_val_trades.json`
**Runtime:** 79.6s (6 workers)

### NaN Rates by Window

| Window | n_non_nan | n_nan | NaN Rate |
|--------|-----------|-------|---------|
| 1s | 142,599 | 18,111 | 11.3% |
| 2s | 151,881 | 8,829 | 5.5% |
| 3s | 154,930 | 5,780 | 3.6% |

Escalation threshold 30%: not triggered for any window.

### Mean Post-Entry OFI Norm by Exit Type

| Exit Type | 1s | 2s | 3s |
|-----------|-----|-----|-----|
| EXIT_1 | 0.163 | 0.116 | 0.078 |
| EXIT_2 | 0.241 | 0.240 | 0.236 |
| EXIT_3 | 0.220 | 0.217 | 0.209 |
| EXIT_4 | 0.255 | 0.212 | 0.195 |

### Fraction Negative Post-Entry OFI by Exit Type

| Exit Type | 1s | 2s | 3s |
|-----------|-----|-----|-----|
| EXIT_1 | 39.4% | 42.3% | 45.4% |
| EXIT_2 | 30.7% | 28.3% | 26.6% |
| EXIT_3 | 33.9% | 32.7% | 32.0% |
| EXIT_4 | 34.0% | 37.0% | 38.3% |

**EXIT_1 vs EXIT_3 separation (2s window): 42.3% - 32.7% = 9.6pp** (escalation threshold: < 3pp). Mann-Whitney U one-sided p=0.000000 (machine zero) — highly significant.

### Spearman Rho: post_entry_ofi_norm vs pnl_pct

| Window | rho (all trades) | rho (EXIT_1 only) |
|--------|-----------------|------------------|
| 1s | 0.112 | 0.167 |
| 2s | 0.169 | 0.179 |
| 3s | 0.217 | 0.194 |

Strongest at 3s (rho=0.217). **2s window selected as primary per spec.** All p-values: machine zero.

**Finding:** Trades that stop out (EXIT_1) have substantially more adverse post-entry OFI than trades exiting via momentum signals. This confirms post-entry OFI as a valid early-exit predictor — motivating EXIT_5 (Phase J4).

---

## J4 — EXIT_5 Threshold Sweep and Full Val

### Summary

EXIT_5: cut position when `post_entry_ofi_norm < -threshold` in [2s, 5s] window after entry, cutting losing trades before they reach the hard stop.

**Selected threshold: 0.30** (highest PF among thresholds with EXIT_5% ≤ 20%).

**Sweep approach:** Single pass over 3,981 training events (470,303 trades) with `exit5_capture_mode=True`. Runner stores (ofi, next_price, hold_sec) snapshots per tick in the window; all 7 thresholds evaluated in O(n) post-processing. Runtime: 12.3h (vs ~96h for 8 separate passes).

### Sweep Results (Training, 3,981 events)

Baseline (EXIT_5 disabled): n=470,303, PF=1.9630, EXIT_1%=27.8%

| Threshold | PF | EXIT_5% | EXIT_1% | Pass? |
|-----------|----|---------|---------|-------|
| 0.05 | 2.0353 | 32.0% | 18.8% | no (E5%>20) |
| 0.10 | 2.0273 | 29.2% | 19.5% | no (E5%>20) |
| 0.15 | 2.0151 | 26.6% | 20.2% | no (E5%>20) |
| 0.20 | 2.0053 | 24.2% | 20.9% | no (E5%>20) |
| 0.25 | 1.9959 | 21.9% | 21.6% | no (E5%>20) |
| **0.30** | **2.0070** | **19.7%** | **22.2%** | **YES** |
| 0.40 | 1.9921 | 15.8% | 23.4% | YES |

### Full Val Results (J4, EXIT_5 enabled, all 1,228 val events)

| Metric | H4 Baseline | J4 (EXIT_5=0.30) | Delta |
|--------|-------------|-----------------|-------|
| n_trades | 160,710 | 161,193 | +483 |
| Profit Factor | 1.5297 | **1.7291** | **+13.0%** |
| Win Rate | 45.3% | 47.0% | +1.7pp |
| EXIT_1% | 34.6% | **25.4%** | **-9.2pp** |
| EXIT_5% | 0% | 20.0% | — |
| WF 5th pct > 1.0 | 100% (min 1.449) | 100% (min 1.503) | improved |

EXIT_5 converts 9.2pp of EXIT_1 (stop-outs) into EXIT_5 exits with mean PnL -0.07% vs EXIT_1 mean PnL -0.80%. The mechanism: cutting positions with confirmed adverse sell pressure before the full stop is hit.

**J4 full val results are in `results/phase_e_v6/backtest_val_summary.json`** (final approved config run).

### Config Changes

| File | Change |
|------|--------|
| `config/exit_params.json` | exit5_enabled=true, exit5_ofi_threshold=0.30, exit5_min_hold_sec=2.0, exit5_max_hold_sec=5.0 |

---

## All Output Files

| Path | Description |
|------|-------------|
| `config/exit_params.json` | exit2_floor_sec=5.0 (J1); EXIT_5 params (J4) |
| `config/sell_ratio_params.json` | sell_ratio_threshold=0.525 (J2) |
| `results/phase_j/j2_resolution/j2_resolution_summary.json` | J2 escalation resolution record |
| `results/phase_j/j3_post_entry_ofi/post_entry_ofi_features.parquet` | 160,710 trade OFI features |
| `results/phase_j/j3_post_entry_ofi/nan_report.json` | NaN rates by window |
| `results/phase_j/j3_post_entry_ofi/statistical_tests.json` | Full statistical test results |
| `results/phase_j/j3_post_entry_ofi/charts/01–04.html` | 4 Plotly charts |
| `results/phase_j/j4_exit5/exit5_sweep_results.json` | Full sweep, 7 thresholds |
| `results/phase_j/j4_exit5/val_comparison.json` | 100-event val disabled vs enabled |
| `results/phase_j/j4_exit5/charts_val/01–04.html` | 4 Plotly charts |
| `results/phase_e_v6/backtest_val_summary.json` | J4 full val final metrics |
| `results/phase_e_v6/backtest_val_trades.json` | J4 full val trade records (161,193 trades) |
| `backtest/runner.py` | sell_ratio gate (J2) + EXIT_5 (J4) |
| `calibration/phase_j2_sell_ratio.py` | J2 sweep script |
| `calibration/phase_j3_post_entry_ofi.py` | J3 OFI empirical script |
| `calibration/phase_j4_exit5_sweep.py` | J4 single-pass sweep |
| `calibration/phase_j4_smoke.py` | J4 smoke test |
| `calibration/phase_j4_val.py` | J4 val comparison script |
