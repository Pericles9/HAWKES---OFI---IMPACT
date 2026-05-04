---
tags:
  - type/results
  - domain/backtest
  - project/hawkes-ofi-impact
  - status/needs-review
created: 2026-04-04
---
# Phase F v2.1 — Trade Feature Correlation & Excursion Analysis Results

**Date:** 2026-03-31
**Run:** 100-event stratified val sample, seed=42, OFI gate active (threshold=0.0)

**This run supersedes Phase F v2.** Phase F v2 had a runner defect where `n_base_at_entry` was computed from the static config dict (`hawkes_params.json` median) instead of from the currently active refitted HawkesParams. This produced a constant n_base=0.145 across all 15,557 trades, masking any Hawkes branching ratio variation.

The fix added `n_base_out` array to `_hawkes_replay_with_refit()`, which records `(alpha_buy_self + alpha_sell_self) / beta` from the active params at each trade. n_base now ranges [0.000, 1.800] with 13,601 unique values across the val run.

All other Hawkes features (E(t), Edot, lambda_total, lambda_buy, lambda_sell) were already correct in v2 — their output arrays were driven by the refitted params. Only n_base was affected. Correlations for all non-n_base features are identical between v2 and v2.1. See `results/runner_audit/runner_audit_report.md` for the full diagnosis.

---

## Reproducibility Check

| Metric | Phase F v2.1 | Phase F v2 | Diff |
|--------|-------------|-----------|------|
| Trade count | 15,557 | 15,557 | 0.0% |
| Profit Factor | 1.6183 | 1.6183 | 0.0000 |
| EXIT_1 count | 5,712 | 5,712 | 0.0% |

**PASS** — exact reproduction. The n_base fix does not affect gate/exit logic.

---

## n_base Distribution Change

| Metric | Phase F v2 (broken) | Phase F v2.1 (fixed) |
|--------|-------------------|---------------------|
| Unique values | 1 | 13,601 |
| Range | [0.145, 0.145] | [0.000, 1.800] |
| Mean | 0.145 | 0.800 |
| Median | 0.145 | 0.841 |
| Std | 0.000 | 0.514 |
| Events with constant n_base | 89 (100%) | 0 (0%) |
| Median unique n_base per event | 1 | 121 |

---

## Gap % Coverage

| Metric | Value |
|--------|-------|
| Trades with gap_pct | 0 / 15,557 |
| Coverage | 0.0% |
| Reason | Daily parquet files do not contain prior-date data for val-split events |

Gap_pct is NaN for all trades. Charts 42-45 render empty. Unchanged from v2.

---

## Top 5 Correlators — All Trades

### vs pnl_pct

| Rank | Feature | Spearman rho | p-value | Pearson r | Change from v2 |
|------|---------|--------------|---------|-----------|----------------|
| 1 | lambda_sell_at_entry | -0.0853 | 1.7e-26 | -0.0545 | unchanged |
| 2 | lambda_total_at_entry | -0.0700 | 2.4e-18 | -0.0482 | unchanged |
| 3 | **n_base_at_entry** | **+0.0627** | **5.0e-15** | **+0.0679** | **NEW (was excluded)** |
| 4 | lambda_buy_at_entry | -0.0535 | 2.4e-11 | -0.0352 | unchanged |
| 5 | microprice_dev_at_entry | +0.0502 | 3.6e-10 | +0.0104 | unchanged |

### vs mfe_pct

| Rank | Feature | Spearman rho | p-value | Change from v2 |
|------|---------|--------------|---------|----------------|
| 1 | quote_imbalance_at_entry | +0.1360 | 4.1e-65 | unchanged |
| 2 | spread_bps_at_entry | +0.1252 | 2.4e-55 | unchanged |
| 3 | microprice_dev_at_entry | +0.1035 | 2.6e-38 | unchanged |
| 4 | time_of_day_sec | -0.0669 | 6.9e-17 | unchanged |
| 5 | lambda_buy_at_entry | +0.0620 | 1.0e-14 | unchanged |

### vs mae_pct

| Rank | Feature | Spearman rho | p-value | Pearson r | Change from v2 |
|------|---------|--------------|---------|-----------|----------------|
| 1 | spread_bps_at_entry | -0.1314 | 7.2e-61 | -0.4524 | unchanged |
| 2 | microprice_dev_at_entry | +0.1107 | 1.4e-43 | +0.0835 | unchanged |
| 3 | quote_imbalance_at_entry | +0.0931 | 2.7e-31 | +0.0589 | unchanged |
| 4 | lambda_sell_at_entry | -0.0749 | 8.8e-21 | -0.0574 | unchanged |
| 5 | lambda_total_at_entry | -0.0543 | 1.3e-11 | -0.0466 | unchanged |

---

## Hawkes Feature Correlations (v2 vs v2.1 comparison)

| Feature | vs pnl_pct (Spearman rho) | v2 | v2.1 | Status |
|---------|--------------------------|-----|------|--------|
| e_at_entry | +0.0451 | +0.0451 | +0.0451 | Identical |
| e_dot_at_entry | +0.0390 | +0.0390 | +0.0390 | Identical |
| n_base_at_entry | NaN (excluded) | NaN | **+0.0627** | **Fixed** |
| lambda_total_at_entry | -0.0700 | -0.0700 | -0.0700 | Identical |
| lambda_buy_at_entry | -0.0535 | -0.0535 | -0.0535 | Identical |
| lambda_sell_at_entry | -0.0853 | -0.0853 | -0.0853 | Identical |

This confirms the audit finding: the lambda/E/Edot output arrays were already correct in v2 (driven by refitted params inside `_hawkes_replay_with_refit()`). Only `n_base_at_entry` was wrong because it was computed from the static config dict outside the replay function.

---

## Key Findings

1. **n_base is now a meaningful feature.** Spearman rho=+0.063 vs pnl_pct (p=5e-15). Higher n_base at entry (more self-excitation) correlates with better trade outcomes. This is the 3rd strongest correlator after lambda_sell and lambda_total.

2. **n_base is positively correlated while lambda features are negatively correlated.** This is consistent with the Hawkes interpretation: n_base = (alpha_buy_self + alpha_sell_self) / beta measures the branching ratio (how much each trade excites the next), while lambda measures the raw intensity. Higher intensity (lambda) at entry = worse outcomes (entering during a frenzy), but higher branching ratio (n_base) = better outcomes (genuine self-sustaining momentum vs. noise-driven spike).

3. **All non-n_base correlations are unchanged.** The fix was minimal and correct — no unintended side effects on any other feature.

4. **Correlation magnitudes remain small.** The strongest individual correlator vs pnl_pct is |rho|=0.085 (lambda_sell). No single feature has strong predictive power alone.

---

## Chart Inventory (50 charts)

Identical structure to v2. All charts in `results/phase_f_v2_1/charts/`. Key difference: charts 07 and 20 (n_base distributions) now show meaningful distributions instead of single-value spikes.

### Section 1 — Correlation Heatmaps (4 charts: 01-04)
### Section 2 — Feature Distributions by Outcome (13 charts: 05-17)
### Section 3 — Feature Distributions by Exit Type (13 charts: 18-30)
### Section 4 — MFE/MAE Distributions (8 charts: 31-38)
### Section 5 — PnL Distributions (3 charts: 39-41)
### Section 6 — Gap % Analysis (4 charts: 42-45, empty due to data gap)
### Section 7 — Joint Feature Heatmaps (3 charts: 46-48)
### Section 8 — Time of Day (2 charts: 49-50)

---

## Output Files

| File | Description |
|------|-------------|
| `results/phase_f_v2_1/phase_f_v2_1_trades.parquet` | 15,557 trades with corrected Hawkes features |
| `results/phase_f_v2_1/phase_f_v2_correlations.json` | Pearson + Spearman, all trades and by exit type |
| `results/phase_f_v2_1/charts/` | 50 standalone Plotly HTML charts |
| `results/phase_f_v2_1/Phase_F_v2_1_Results.md` | This document |
| `results/runner_audit/runner_audit_report.md` | Full audit findings and fix description |
| `results/runner_audit/single_event_refit_trace.txt` | Single-event refit verification trace |

## Related

- [[Phase_F_v2_Results]] — invalidated predecessor (n_base was constant)
- [[runner_audit_report]] — root cause analysis and fix for the n_base capture bug
- [[Phase_F_Results]] — MFE/MAE excursion analysis
- [[Scanner-Hawkes-OFI Impact]] — strategy spec
