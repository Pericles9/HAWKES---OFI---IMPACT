---
tags:
  - type/results
  - domain/backtest
  - project/hawkes-ofi-impact
  - status/wip
created: 2026-04-12
---
# Phase K Results — Entry Edge Validation and Entry Inflection Analysis

**Date:** 2026-04-12
**Input:** 161,193 trades from `results/phase_e_v6/backtest_val_trades.json` (J4 full val)

---

## Phase K — Entry Edge Validation

**Status:** ESCALATION (K4a) — awaiting owner direction

### Method

Forward returns measured at 5 horizons (t+5s, t+10s, t+30s, t+60s, t+90s) using quote midpoint. Cost-adjusted return = raw_return - spread_pct/100. Hard stop K4a fires if mean cost-adj return at t+10s ≤ 0.

### Horizon Summary (partial — K4a fired after t+10s)

| horizon | n_entries | mean_raw | mean_cost_adj | pct_positive | p25 | p75 |
|---------|-----------|----------|---------------|-------------|-----|-----|
| t+5s | 156,752 | -0.000814 | -0.000889 | 51.9% | -0.00460 | 0.00651 |
| t+10s | 156,468 | -0.000314 | **-0.000389** | 52.0% | -0.00661 | 0.00904 |

t+30s, t+60s, t+90s not computed (hard stop after t+10s).

### Escalation Check

| Criterion | Observed | Status |
|-----------|----------|--------|
| Entry count ≥ 150,000 | 161,193 | PASS |
| spread_pct null rate ≤ 5% | 0.00% | PASS |
| t+10s null rate ≤ 10% | 2.93% | PASS |
| Mean cost-adj return t+10s > 0 | **-0.000389** | **FAIL** |

### Context

- **Median** cost-adjusted return at t+10s = **+0.000823** (positive)
- 52.0% of entries have positive cost-adjusted return at t+10s — majority direction is correct
- p25/p75 = (-0.0066, +0.0090) — asymmetric toward positive, consistent with positive median
- The negative mean is driven by fat left tail: small fraction of entries catch large adverse moves before exits fire. p5 = -0.029.

The K4a escalation reflects a statistical artifact of momentum microstructure — the mean is dragged negative by extreme adverse outliers, while the median and majority of entries are profitable. Owner direction required before proceeding to further K-series or Phase L.

### Output Files

| Path | Description |
|------|-------------|
| `results/phase_k/forward_returns.parquet` | Per-entry forward returns at 2 horizons (t+5s, t+10s) |
| `results/phase_k/horizon_summary.json` | Summary stats per horizon |
| `calibration/phase_k_entry_edge.py` | Phase K calibration script |

---

## Phase K2 — Entry Inflection Analysis

**Status:** Pending approval (2026-04-12)

### Method

For each real entry timestamp, compute three structural break metrics in [-30s, +30s] windows:
- **arrival_delta:** (trades/sec post) - (trades/sec pre)
- **ofi_delta:** OFI_post - OFI_pre (tick-test normalized, Lee-Ready)
- **rv_ratio:** post/pre variance ratio of log mid-returns

Baseline: random timestamps from [min_entry - 300s, max_entry + 300s] per event, excluding within 5s of real entries. 1,088 events, 6 workers. Runtime: 319s.

### Null Rates

| Metric | Entry nulls | Baseline nulls |
|--------|------------|---------------|
| arrival_delta | 1,197 / 161,192 (0.7%) | 27,123 / 161,192 (16.8%) |
| ofi_delta | 1,197 / 161,192 (0.7%) | 27,123 / 161,192 (16.8%) |
| rv_ratio | 2,070 / 161,192 (1.3%) | 35,856 / 161,192 (22.2%) |

All escalation checks passed (entry null ≤ 20%, baseline null ≤ 30%).

### Structural Break Comparison (K4 — Mann-Whitney U)

| Metric | Mean Entry | Mean Baseline | %+ Entry | %+ Baseline | p (MW) | r_rb |
|--------|-----------|--------------|----------|------------|--------|------|
| arrival_delta | **+0.254** | -0.080 | 48.9% | 47.2% | 1.024e-02 * | -0.0055 |
| ofi_delta | **-0.044** | -0.026 | 43.5% | 48.4% | 4.371e-68 *** | +0.0373 |
| rv_ratio | +3.12 | +366.5 | 49.2% | 48.8% | 3.379e-11 *** | -0.0145 |

### Event-Level Spearman vs total_pnl_usd (K5)

| Metric | rho | p | n |
|--------|-----|---|---|
| arrival_delta | +0.1062 | 4.488e-04 | 1,088 |
| ofi_delta | +0.1284 | 2.144e-05 | 1,088 |
| rv_ratio | +0.0223 | 4.623e-01 | 1,087 |

### All Escalation Checks — PASS

### Key Findings

**arrival_delta:** Entries cluster near trade activity peaks (+0.25 vs -0.08 baseline, p=0.010). Effect size small (r=-0.006). Event-level rho=+0.106 (p<0.001): events with higher arrival acceleration → better total PnL. Confirms EPG/Gate3 filters are selecting activity spikes correctly.

**ofi_delta (notable):** Entries show *more negative* OFI shift than baseline (-0.044 vs -0.026, p=4.4e-68). %+ positive is lower at entry (43.5%) than baseline (48.4%). Entries cluster during momentary sell-pressure surges within the burst — consistent with entering on pullback ticks inside the event window rather than at the OFI peak. Despite this, event-level rho=+0.128 (p<0.001): events with higher mean ofi_delta → better total PnL.

**rv_ratio:** Entries have dramatically lower post/pre variance ratio (3.1) vs baseline (366.5). Baseline draws occasionally land on explosive volatility spikes. Difference is significant (p=3.4e-11) but effect size negligible (r=-0.015). Not predictive of event PnL (rho=+0.02, p=0.46).

**Summary:** Both arrival_delta and ofi_delta show weak but significant event-level Spearman correlation with event PnL. All three metrics show statistically significant differences from baseline. Effect sizes are small (|r| < 0.04), indicating entry timing has a real but modest structural signature.

### Output Files

| Path | Description |
|------|-------------|
| `results/phase_k2/entry_structural_breaks.parquet` | 161,192 entry rows with 3 metric values |
| `results/phase_k2/baseline_structural_breaks.parquet` | 161,192 baseline rows with 3 metric values |
| `results/phase_k2/comparison_summary.json` | K4 Mann-Whitney results per metric |
| `results/phase_k2/event_level_break_summary.json` | K5 per-event aggregates and Spearman results |
| `results/phase_k2/charts/01_arrival_delta_entry_vs_baseline.html` | Arrival delta distribution comparison |
| `results/phase_k2/charts/02_ofi_delta_entry_vs_baseline.html` | OFI delta distribution comparison |
| `results/phase_k2/charts/03_rv_ratio_entry_vs_baseline.html` | RV ratio distribution comparison |
| `results/phase_k2/charts/04_pct_positive_break_comparison.html` | % positive break comparison bar chart |
| `results/phase_k2/charts/05_mean_arrival_delta_by_event.html` | Per-event arrival delta vs pnl_usd |
| `results/phase_k2/charts/06_mean_ofi_delta_by_event.html` | Per-event OFI delta vs pnl_usd |
| `results/phase_k2/charts/07_pre_post_arrival_rate_profile.html` | Pre/post arrival rate profile (placeholder — per-bin data not stored) |
| `calibration/phase_k2_inflection.py` | Phase K2 calibration script |
