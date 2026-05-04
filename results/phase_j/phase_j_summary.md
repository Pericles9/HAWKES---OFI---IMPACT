---
tags:
  - type/results
  - domain/backtest
  - project/hawkes-ofi-impact
  - status/needs-review
created: 2026-04-08
---

# Phase J Summary

**Baseline:** Phase H full val — PF=1.5297, 160,710 trades, 1,088 events

---

## J1 — EXIT_2 Floor Revert

| Parameter | Before | After |
|---|---|---|
| `exit2_floor_sec` | 8.0s | 5.0s |

File changed: `config/exit_params.json`

---

## J2 — Sell Ratio Gate

### Original Escalation

No threshold in [0.40, 0.65] satisfied EXIT_1 drop >= 3pp AND retention >= 70% simultaneously.

Calibration dataset: `results/phase_g/features/phase_g_trades.parquet` — 14,898 trades, val split (2023-11-17 to 2024-07-22)

| Threshold | Retention% | PF | EXIT_1% | EXIT_1 Drop (pp) |
|---|---|---|---|---|
| 0.400 | 35.1 | 1.7907 | 33.3 | 2.53 |
| 0.425 | 42.0 | 1.7665 | 33.6 | 2.26 |
| 0.450 | 49.3 | 1.7662 | 33.9 | 1.93 |
| 0.475 | 56.2 | 1.7215 | 34.3 | 1.50 |
| 0.500 | 63.6 | 1.7032 | 34.5 | 1.34 |
| **0.525** | **70.6** | **1.6848** | **34.5** | **1.38** |
| 0.550 | 76.7 | 1.6857 | 34.6 | 1.25 |
| 0.575 | 82.2 | 1.6564 | 34.7 | 1.14 |
| 0.600 | 86.5 | 1.6258 | 34.8 | 1.07 |
| 0.625 | 90.2 | 1.5980 | 35.0 | 0.86 |
| 0.650 | 93.5 | 1.5716 | 35.3 | 0.58 |

Baseline: n=14,898, PF=1.5313, EXIT_1%=35.8%, Win%=45.5%

### Escalation Finding

EXIT_1% is nearly uniformly distributed across sell_ratio values. The 3pp EXIT_1 drop criterion was not achievable without cutting 65% of trades. The filter improves overall trade quality (PF) but does not selectively remove stop-hit trades.

### Revised Criteria Applied

| Criterion | Requirement | Value at 0.525 | Pass |
|---|---|---|---|
| PF improvement | >= 8% | +10.0% | YES |
| Retention | >= 65% | 70.6% | YES |
| EXIT_1% vs baseline | Must not increase | 34.5% vs 35.8% (decreased) | YES |

**Selected threshold: 0.525**

### Runner Change Confirmation

`backtest/runner.py` updated:
- Loads `config/sell_ratio_params.json` at startup
- In entry loop (after all existing gates): skips entry if `sell_ratio_at_entry > 0.525`
- Adds `sell_ratio_at_entry` field to all trade records
- Logs session-level skip count only (no per-trade logging)
- Neutral fallback if config absent (no gate applied)

Output files:
- `config/sell_ratio_params.json`
- `results/phase_j/j2_resolution/j2_resolution_summary.json`

---

## J3 — Post-Entry OFI Empirical Analysis

**Input:** 160,710 trades from `results/phase_h/h4_full_val/backtest_val_trades.json`  
**Runtime:** 79.6 seconds (6 workers, event-level multiprocessing)  
**Output parquet:** `results/phase_j/j3_post_entry_ofi/post_entry_ofi_features.parquet` (160,710 rows)

### NaN Rates

| Window | n_non_nan | n_nan | NaN Rate |
|---|---|---|---|
| 1s | 142,599 | 18,111 | 11.3% |
| 2s | 151,881 | 8,829 | 5.5% |
| 3s | 154,930 | 5,780 | 3.6% |

Escalation threshold 30%: not triggered for any window.

### Mean Post-Entry OFI Norm by Exit Type

| Exit Type | 1s | 2s | 3s |
|---|---|---|---|
| EXIT_1 | 0.1625 | 0.1164 | 0.0775 |
| EXIT_2 | 0.2408 | 0.2403 | 0.2362 |
| EXIT_3 | 0.2200 | 0.2173 | 0.2092 |
| EXIT_4 | 0.2551 | 0.2115 | 0.1945 |

### Fraction Negative Post-Entry OFI by Exit Type

| Exit Type | 1s | 2s | 3s |
|---|---|---|---|
| EXIT_1 | 0.3935 | 0.4229 | 0.4544 |
| EXIT_2 | 0.3067 | 0.2825 | 0.2658 |
| EXIT_3 | 0.3389 | 0.3267 | 0.3204 |
| EXIT_4 | 0.3399 | 0.3702 | 0.3834 |

EXIT_1 vs EXIT_3 separation (2s window): 42.3% - 32.7% = **9.6pp**  
Escalation threshold 3pp: not triggered.

### Mann-Whitney U Test: EXIT_1 vs EXIT_3 (one-sided, alternative=less)

| Window | U Statistic | p-value |
|---|---|---|
| 1s | 1,345,093,690.5 | 0.000000 |
| 2s | 1,462,155,893.5 | 0.000000 |
| 3s | 1,448,281,513.0 | 0.000000 |

All p-values: 0.000000 (machine zero). Escalation threshold p > 0.05 for all windows: not triggered.

### Spearman Rho: post_entry_ofi_norm vs pnl_pct

| Window | rho (all trades) | p (all) | rho (EXIT_1 only) | p (EXIT_1) |
|---|---|---|---|---|
| 1s | 0.1122 | 0.000000 | 0.1670 | 0.000000 |
| 2s | 0.1690 | 0.000000 | 0.1787 | 0.000000 |
| 3s | 0.2172 | 0.000000 | 0.1940 | 0.000000 |

Strongest separation at 3s window (rho=0.217 all, 0.194 EXIT_1 only). 2s is primary window per spec.

### Escalation Status

No escalation triggered on any criterion.

### Chart Output

| Chart | Path |
|---|---|
| OFI distribution by exit type (violin, 2s) | `results/phase_j/j3_post_entry_ofi/charts/01_ofi_dist_by_exit_type.html` |
| Fraction negative OFI by exit type (grouped bar) | `results/phase_j/j3_post_entry_ofi/charts/02_negative_ofi_rate_by_exit_type.html` |
| OFI vs pnl% scatter, EXIT_1 5k sample (2s) | `results/phase_j/j3_post_entry_ofi/charts/03_ofi_vs_pnl_exit1.html` |
| Mean OFI by exit type across windows (line) | `results/phase_j/j3_post_entry_ofi/charts/04_mean_ofi_by_window.html` |

---

## Output File Index

| File | Description |
|---|---|
| `config/exit_params.json` | exit2_floor_sec=5.0 (J1) |
| `config/sell_ratio_params.json` | sell_ratio_threshold=0.525 (J2) |
| `results/phase_j/j2_resolution/j2_resolution_summary.json` | J2 escalation resolution record |
| `results/phase_j/j3_post_entry_ofi/post_entry_ofi_features.parquet` | 160,710 trade OFI features |
| `results/phase_j/j3_post_entry_ofi/nan_report.json` | NaN rates by window |
| `results/phase_j/j3_post_entry_ofi/statistical_tests.json` | Full statistical test results |
| `results/phase_j/j3_post_entry_ofi/charts/01-04.html` | 4 Plotly charts |
| `backtest/runner.py` | sell_ratio gate wired in |

---

*Pending owner review and approval gate before proceeding to J4.*
