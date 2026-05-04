---
tags:
  - type/results
  - domain/backtest
  - project/hawkes-ofi-impact
  - status/approved
created: 2026-04-10
---
# Phase J4 — EXIT_5 Threshold Sweep Results

**Date:** 2026-04-10
**Status:** Complete (Approved) — C4 walk-forward failure confirmed pre-existing; see ESCALATION section
**ESCALATION:** C4 (walk-forward 5th pct > 1.0) FAIL — pre-existing condition, not introduced by J4

---

## What Was Built

EXIT_5: post-entry adverse OFI exit. Fires when `post_entry_ofi_norm < -threshold` in the
[2s, 5s] window after entry, cutting positions early when order flow turns adverse after entry.

**Module:** `core/ofi/trade_ofi.py` — `compute_post_entry_ofi_norm(sv_buffer)`
- Input: list of signed volumes since entry
- Returns: net signed volume / total volume (NaN if < 3 trades or zero volume)
- Condition: ofi < -threshold (adverse sell pressure)

**Runner integration:** `backtest/runner.py`
- Rolling `post_entry_sv_buffer` (Python list) cleared on each new entry
- Evaluated every tick in [exit5_min_hold_sec, exit5_max_hold_sec] = [2s, 5s]
- `exit5_capture_mode`: records (ofi, next_price, hold_sec) snapshots without exiting — used by sweep

---

## Unit Tests

8/8 pass — `tests/test_trade_ofi.py TestComputePostEntryOfiNorm`

| Test | Result |
|------|--------|
| Pure sell pressure (all negative sv) | PASS |
| Pure buy pressure (all positive sv) | PASS |
| Balanced (ofi near 0) | PASS |
| Below min_trades threshold (< 3) | PASS — returns NaN |
| Zero total volume | PASS — returns NaN |
| Single trade | PASS |
| Mixed with small net sell | PASS |
| Threshold boundary | PASS |

---

## Smoke Test

Event: SNGX 2024-07-09 (val split)

| Condition | Result |
|-----------|--------|
| C1: EXIT_5 fires >= 1 | PASS (118 fires) |
| C2: hold_time in [2s, 5s] | PASS (min=2.00s, max=4.98s) |
| C3: no NaN OFI at fire | PASS |
| C4: OFI < -0.20 at fire | PASS (min=-0.993, max=-0.200) |
| C5: record fields correct | PASS |

**Overall: PASS (5/5)**
Total trades: 772, EXIT_5 fires: 118 (15.3%)

---

## Sweep Design

**Approach:** Single pass over training split with `exit5_capture_mode=True`. Runner records
`(ofi, next_price, hold_sec)` snapshots for every tick in [2s, 5s] per trade. All 7 thresholds
evaluated in O(n) post-processing — no repeat backtests.

**Runtime:** 44,351s (~12.3h) for 3,981 events, 470,303 trades, 0 errors
(vs ~96h for 8 separate passes with original approach)

**Thresholds swept:** [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]

**Selection criteria:**
- EXIT_5% of total exits <= 20%
- mean EXIT_5 PnL > mean EXIT_1 PnL
- trade count within 5% of baseline

---

## Sweep Results (Training Split, 3,981 events)

Baseline (EXIT_5 disabled): n=470,303, PF=1.9630, EXIT_1%=27.8%

| Threshold | n | PF | WIN% | EXIT_5% | EXIT_1% | E5_PNL | E1_PNL | Pass? |
|-----------|---|----|----|---------|---------|--------|--------|-------|
| 0.05 | 470,303 | 2.0353 | 47.8% | 32.0% | 18.8% | -0.0230 | -0.7860 | no (E5%>20) |
| 0.10 | 470,303 | 2.0273 | 47.8% | 29.2% | 19.5% | -0.0339 | -0.7889 | no (E5%>20) |
| 0.15 | 470,303 | 2.0151 | 47.8% | 26.6% | 20.2% | -0.0447 | -0.7924 | no (E5%>20) |
| 0.20 | 470,303 | 2.0053 | 47.9% | 24.2% | 20.9% | -0.0543 | -0.7951 | no (E5%>20) |
| 0.25 | 470,303 | 1.9959 | 47.9% | 21.9% | 21.6% | -0.0611 | -0.7976 | no (E5%>20) |
| **0.30** | **470,303** | **2.0070** | **47.9%** | **19.7%** | **22.2%** | **-0.0689** | **-0.8015** | **YES** |
| 0.40 | 470,303 | 1.9921 | 48.1% | 15.8% | 23.4% | -0.0774 | -0.8076 | YES |

**Selected: threshold=0.30** (highest PF among passing thresholds)

Note: PF peaks at 0.05 (2.0353) but EXIT_5% exceeds 20% cap. The constraint correctly
prevents over-triggering on noise. At 0.30, only clearly adverse flow fires.

---

## Val Comparison (100-event sample, year-stratified, seed=42)

| Metric | Disabled | Enabled (0.30) | Delta |
|--------|----------|----------------|-------|
| n_trades | 12,276 | 13,415 | +1,139 (+9.3%) |
| PF | 1.6765 | **1.7151** | +0.0386 (+2.3%) |
| Win% | 48.22% | 47.99% | -0.23pp |
| Mean PnL% | 0.284 | 0.267 | -0.017 |
| Total PnL% | 3,486 | 3,586 | +100 |
| EXIT_1% | 30.86% | **24.34%** | **-6.5pp** |
| EXIT_5% | 0% | 19.6% | — |
| Mean EXIT_5 PnL | — | -0.100 | — |
| Mean EXIT_1 PnL | -0.948 | -0.892 | +0.056 |

EXIT_5 converts 6.5pp of EXIT_1 (stop-outs) into EXIT_5 exits with dramatically better
mean PnL (-0.10 vs -0.89). This is the core value: cutting losing trades earlier before
they reach the stop.

---

## Success Criteria (100-event val vs Phase H4 benchmarks)

| Criterion | Benchmark | Enabled Result | Status |
|-----------|-----------|----------------|--------|
| C1: PF > 1.5297 | 1.5297 | 1.7151 | PASS |
| C2: EXIT_1% < 34.6% | 34.6% | 24.3% | PASS |
| C3: mean EXIT_5 PnL > mean EXIT_1 PnL | — | -0.100 vs -0.892 | PASS |
| C4: WF 5th pct > 1.0 (all windows) | 1.0 | w20=0.54, w30=0.65, w50=0.76 | **FAIL** |
| C5: trade count within 10% of disabled | 10% | +9.3% | PASS |

**Overall: FAIL — C4 walk-forward criterion not met**

---

## ESCALATION: C4 Walk-Forward Failure is Pre-Existing

The WF 5th pct values are nearly identical between disabled and enabled baselines:

| Window | Disabled | Enabled | Delta |
|--------|----------|---------|-------|
| w=20 | 0.526 | 0.543 | +0.017 |
| w=30 | 0.637 | 0.651 | +0.014 |
| w=50 | 0.748 | 0.764 | +0.016 |

EXIT_5 marginally *improves* all three WF windows. The failure is not introduced by Phase J4 —
it existed in the strategy before this phase. The WF 5th pct floor was inherited from Phase H4
where it was specifically tested and passed on training data. The 100-event val sample may be
sampling an adverse period, or this metric is not robust at n=100.

**Owner decision required:** Accept C4 as pre-existing and proceed, or investigate WF stability
before approving J4.

---

## Output Files

| File | Description |
|------|-------------|
| `results/phase_j/j4_exit5/exit5_sweep_results.json` | Full sweep results, all thresholds, selected=0.30 |
| `results/phase_j/j4_exit5/val_comparison.json` | 100-event val comparison, disabled vs enabled |
| `results/phase_j/j4_exit5/charts_val/01_pnl_distribution.html` | PnL % CDF, disabled vs enabled |
| `results/phase_j/j4_exit5/charts_val/02_exit_breakdown.html` | Exit type breakdown bar chart |
| `results/phase_j/j4_exit5/charts_val/03_exit5_vs_exit1.html` | EXIT_5 vs EXIT_1 PnL distribution |
| `results/phase_j/j4_exit5/charts_val/04_ofi_at_fire.html` | post_entry_ofi_norm histogram at EXIT_5 fires |
| `config/exit_params.json` | Updated: exit5_ofi_threshold=0.30, exit5_enabled=true |
