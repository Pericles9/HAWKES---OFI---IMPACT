---
tags:
  - type/results
  - domain/backtest
  - project/hawkes-ofi-impact
  - status/needs-review
created: 2026-04-04
---
# Phase F — MFE/MAE Excursion Analysis Results

**Date:** 2026-03-29
**Run:** 100-event stratified val sample, seed=42, OFI gate active (threshold=0.0)

---

## Reproducibility Check

| Metric | Phase F Run | Baseline (Phase E + OFI gate) | Diff |
|--------|-------------|-------------------------------|------|
| Trade count | 15,557 | 15,557 | 0.0% |
| Profit Factor | 1.6183 | 1.6183 | 0.0000 |
| EXIT_1 count | 5,712 | 5,712 | 0.0% |

**PASS** — exact reproduction.

---

## Step 3A — MAE/MFE Distribution by Exit Type

### MAE Percentiles (% from entry mid)

| Exit Type | n | P10 | P25 | P50 | P75 | P90 |
|-----------|---|-----|-----|-----|-----|-----|
| EXIT_1 | 5,712 | -1.39 | -1.06 | **-0.89** | -0.81 | -0.77 |
| EXIT_2 | 4,554 | -0.56 | -0.40 | -0.11 | 0.00 | 0.00 |
| EXIT_3 | 5,056 | -0.60 | -0.42 | -0.13 | 0.00 | 0.00 |
| EXIT_4 | 235 | -0.64 | -0.47 | -0.01 | 0.00 | 0.00 |

### MFE Percentiles (% from entry mid)

| Exit Type | n | P10 | P25 | P50 | P75 | P90 |
|-----------|---|-----|-----|-----|-----|-----|
| EXIT_1 | 5,712 | 0.00 | 0.00 | **0.00** | 0.41 | 0.96 |
| EXIT_2 | 4,554 | 0.00 | 0.33 | 0.85 | 1.76 | 3.15 |
| EXIT_3 | 5,056 | 0.00 | 0.34 | 0.89 | 1.87 | 3.48 |
| EXIT_4 | 235 | 0.11 | 0.45 | 1.57 | 2.95 | 5.97 |

### Key Diagnostic Fractions

| Exit Type | Never >10bps adverse | Went >50bps adverse | Hit full 75bps stop |
|-----------|---------------------|--------------------|--------------------|
| EXIT_1 | 0.0% | **100.0%** | **100.0%** |
| EXIT_2 | 48.6% | 15.2% | 0.0% |
| EXIT_3 | 47.7% | 16.9% | 0.0% |
| EXIT_4 | 54.0% | 21.7% | 2.1% |

**Finding:** Every single EXIT_1 trade hit the full 75 bps stop. There are zero early stop-outs — the stop is binding for every EXIT_1. This is by construction (EXIT_1 only triggers when `adverse_move_bps >= 75`), but the excursion data confirms there's no partial-stop mechanism operating.

---

## Step 3C — EXIT_1 Loss Deep Dive

5,047 EXIT_1 losses (out of 5,712 EXIT_1 total — 88.4% are losses).

### PnL Percentiles

| P10 | P25 | P50 | P75 | P90 |
|-----|-----|-----|-----|-----|
| -1.83% | -1.30% | **-0.93%** | -0.66% | -0.42% |

### MAE Percentiles (worst point reached)

| P10 | P25 | P50 | P75 | P90 | P95 |
|-----|-----|-----|-----|-----|-----|
| -1.32% | -1.03% | **-0.88%** | -0.80% | -0.77% | -0.76% |

### MFE Percentiles (best point before reversing)

| P10 | P25 | P50 | P75 | P90 | P95 |
|-----|-----|-----|-----|-----|-----|
| 0.00% | 0.00% | **0.02%** | 0.43% | 0.96% | 1.43% |

### Critical Fractions

| Metric | Value | Interpretation |
|--------|-------|----------------|
| MFE < 0.05% (never favorable) | **51.6%** | Half of EXIT_1 losses went adverse immediately from entry |
| MFE > 0.20% (saw 20+ bps green) | **37.9%** | ~38% saw meaningful favorable excursion before reversing |
| \|PnL - MAE\| < 0.05 (exited at worst) | **14.3%** | Only 14% exited at or near the exact bottom |

**Interpretation:** EXIT_1 losses are bimodal:
- **51.6% immediate adverse** — these entries are simply wrong from the start. The signal was right about burst activity but wrong about short-term direction. No stop width helps here; these would lose money at any stop level.
- **37.9% saw green first** — these entries were initially correct but mean-reverted. They captured a favorable move (median 0.43% at P75), then the price reversed past -75 bps. A tighter stop wouldn't have helped these — they went positive first, then blew through *any* feasible stop level on the reversal.
- **14.3% exited at the worst point** — meaning 85.7% actually recovered somewhat from their worst drawdown before the stop triggered. The stop is firing after the worst of the adverse move, not at the exact bottom.

---

## Step 3D — EXIT_1 Loss by OFI Quartile

| OFI Quartile | n | Median MAE (%) | Median PnL (%) |
|-------------|---|----------------|----------------|
| Q1 (lowest) | 1,262 | -0.901 | -1.00 |
| Q2 | 1,261 | -0.877 | -0.94 |
| Q3 | 1,262 | -0.877 | -0.91 |
| Q4 (highest) | 1,262 | -0.877 | -0.90 |

**MAE range across quartiles: 2.42 bps** — negligible. OFI magnitude at entry does not predict the severity of adverse excursion among EXIT_1 losses. Higher OFI conviction at entry does not protect against stops.

---

## Step 3E — Winner Drawdown

7,081 winners across all exit types.

### MAE Percentiles (worst drawdown before winning)

| P10 | P25 | P50 | P75 | P90 |
|-----|-----|-----|-----|-----|
| -0.59% | -0.32% | **-0.02%** | 0.00% | 0.00% |

### Stop Sensitivity

| Hypothetical stop | Winners cut | Interpretation |
|-------------------|-------------|----------------|
| -20 bps | **35.2%** | Cutting more than a third of all winners |
| -40 bps | **20.9%** | Cutting one in five winners |

**Finding:** A tighter stop is strongly counter-indicated. At -40 bps, you lose 20.9% of winners. At -20 bps, you lose 35.2%. Given that EXIT_1 losses cluster at the full -75 bps floor anyway (median MAE = -0.88%), tightening the stop would primarily cut winners that dip before recovering — not catch losers earlier.

---

## Interpretation — Stop Width vs. Entry Quality

The data points clearly to **entry quality** as the primary issue, not stop width.

Evidence:

1. **All EXIT_1 trades hit the full 75 bps stop.** There is no "early warning" range where a tighter stop catches losers sooner. The stop is already firing at the boundary; losers blow through it.

2. **51.6% of EXIT_1 losses have MFE < 0.05%.** These entries go adverse within the first tick. No stop protects against a bad entry — the only fix is to not enter.

3. **37.9% of EXIT_1 losses saw 20+ bps green first.** These entries were initially correct. They experienced a legitimate favorable move before a sharp reversal. A tighter stop would be worse here — it would trigger on the noise before the reversal is even identifiable.

4. **A -40 bps stop would cut 20.9% of winners.** That's roughly 1,480 winning trades lost. The average winner makes +0.85% (MFE P50 across non-EXIT_1 types). Cutting 1,480 of those at a median pnl of ~+0.5% costs roughly 740% of cumulative PnL. This overwhelms any benefit from catching EXIT_1 losers earlier.

5. **OFI quartile analysis shows no gradient.** Higher OFI at entry does not predict better MAE among EXIT_1 losses. The OFI sign filter already captured what it can; magnitude doesn't help further.

---

## Recommendation

**Improve entry, not stop width.**

The 75 bps stop is not too wide. It is doing its job — catching genuinely adverse moves that go well past -75 bps (median MAE for EXIT_1 = -0.88%). Tightening it would kill winners, not save losers.

The actionable finding is that 51.6% of EXIT_1 losses are immediately adverse. These are entries where the signal detected a burst but picked the wrong side of it. The OFI sign filter already reduced EXIT_1 by 30.7% (from Phase E baseline); further entry improvements would need a signal that distinguishes "burst with follow-through" from "burst that reverses within seconds."

Potential avenues:
- **Order imbalance persistence:** OFI > 0 is a snapshot. A signal that measures whether OFI is *increasing* over the last few seconds (building conviction) vs. *peaked and fading* (transient burst) could separate the 51.6% from the 48.4%
- **Spread behavior at entry:** Wide and narrowing (liquidity returning) vs. wide and widening (liquidity withdrawing) may predict immediate reversal risk
- **E_dot at entry:** The Hawkes derivative is already computed. Positive Edot (intensity still rising) vs. negative (intensity fading) at the exact entry tick

These are Phase G candidates. Phase F establishes that stop tuning is a dead end and entry refinement is the only lever.

---

## Output Files

| File | Description |
|------|-------------|
| `results/phase_f/phase_f_trades.parquet` | 15,557 trades with mfe_pct, mae_pct |
| `results/phase_f/phase_f_scatter_sample.parquet` | 5,001 trade subsample for scatter |
| `results/phase_f/phase_f_summary.json` | All metrics from Steps 3A-3E |
| `results/phase_f/Phase_F_Results.md` | This document |

## Related

- [[Scanner-Hawkes-OFI Impact]] — strategy spec (MFE/MAE excursion analysis context)
- [[Phase E v6 Test Run Results]] — backtest run that produced the trades analysed here
- [[Phase_F_v2_Results]] — feature correlation analysis that followed (invalidated by n_base bug)
- [[Phase_F_v2_1_Results]] — corrected feature correlation analysis (supersedes v2)
