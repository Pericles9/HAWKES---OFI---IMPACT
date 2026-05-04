---
tags:
  - type/results
  - domain/backtest
  - project/hawkes-ofi-impact
  - status/approved
created: 2026-04-06
---
# Phase G Results — Feature Analysis, RTH Filter, Position Sizer

**Date:** 2026-04-06
**Baseline:** Phase F v2.2 — 100-event val (seed=42), PF=1.5313, 14,898 trades
**Status:** Complete (Approved)

---

## G1 — RTH Filter Test

### ESCALATION TRIGGERED

**Criterion:** Filtered trade count < 8,000.
**Result:** Extended-only trade count = **4,148** (72.2% below threshold).

72% of baseline trades (10,750) occur during regular trading hours (9:30–16:00 ET). The assumption that RTH was a small fraction of the sample was wrong.

### Comparison Table

| Metric | Baseline (all sessions) | Extended-only (G1) |
|--------|------------------------|--------------------|
| Trades | 14,898 | **4,148** |
| Trade count change | — | -72.2% |
| Profit Factor | 1.5313 | **1.8311** |
| Win Rate | 45.5% | 45.4% |
| SQN | 14.70 | 10.15 |
| Mean PnL % | 0.22% | **0.34%** |
| WF median PF | 1.5645 | **1.8323** |
| WF 5th pct > 1.0 | 100% | 100% |

**Finding:** Extended-hours-only trades show materially higher PF (1.83 vs 1.53) and mean PnL. However, the escalation (trade count < 8,000 threshold) means this cannot be used as a standalone filter without further investigation. RTH is the majority of events — restricting to extended hours removes most of the strategy's capacity.

**Owner decision:** Escalation noted; RTH filter not applied. Extended-hours alpha quality is worth revisiting in a dedicated phase.

---

## G2 — Feature Computation

7 new per-trade features added to the runner output and validated.

### Null Report (n=14,898)

| Feature | Null Count | Null Rate | Status |
|---------|-----------|-----------|--------|
| T_event_t_sec | 0 | 0.00% | OK |
| burst_age_sec | 0 | 0.00% | OK |
| e_peak_since_tevent_at_entry | 0 | 0.00% | OK |
| burst_count | 0 | 0.00% | OK |
| E_margin (derived) | 0 | 0.00% | OK |
| sell_ratio (derived) | 0 | 0.00% | OK |
| e_peak_ratio (derived) | 0 | 0.00% | OK |

All 7 features: **0 nulls, no escalation.**

### Feature Statistics

| Feature | Min | Median | Max | Std |
|---------|-----|--------|-----|-----|
| T_event_t_sec | 0.003 | 5914.1 | 32281.6 | 7442.5 |
| burst_age_sec | 300.0 | 8422.8 | 40033.8 | 8085.4 |
| e_peak_since_tevent_at_entry | 4.53 | 77.58 | 820.85 | 147.05 |
| burst_count | 1 | 105 | 806 | 145.6 |
| E_margin | -0.200 | 0.291 | 0.997 | 0.350 |
| sell_ratio | 0.020 | 0.452 | 0.999 | 0.138 |
| e_peak_ratio | 0.001 | 0.028 | 1.000 | 0.135 |

Notable: `burst_age_sec` minimum = 300s matches EPG warmup. `e_peak_ratio` median = 0.028 — at entry, E(t) is typically only 2.8% of the burst peak (main excitation has mostly decayed by entry time).

---

## G3 — Feature Correlation Analysis

No feature exceeds |rho| > 0.5 vs pnl_pct. No escalation.

### Spearman Correlations — New Features vs pnl_pct / mfe_pct / mae_pct (All Trades, n=14,898)

| Feature | vs pnl_pct | vs mfe_pct | vs mae_pct |
|---------|-----------|-----------|-----------|
| sell_ratio | **-0.072** (p=8.5e-19) | **-0.169** (p=6.7e-96) | -0.078 (p=2.0e-21) |
| e_peak_ratio | +0.055 (p=2.9e-11) | -0.025 (p=2.7e-3) | +0.039 (p=1.9e-6) |
| E_margin | +0.046 (p=1.6e-8) | +0.013 (p=0.11, ns) | +0.019 (p=2.2e-2) |
| burst_count | -0.039 (p=1.8e-6) | **-0.067** (p=3.0e-16) | +0.077 (p=3.8e-21) |
| burst_age_sec | -0.015 (p=0.069, ns) | **-0.070** (p=7.5e-18) | **+0.081** (p=6.9e-23) |

### EXIT_2 Subset Only (n=4,628)

| Feature | vs pnl_pct | Notes |
|---------|-----------|-------|
| burst_age_sec | **-0.123** (p=5.7e-17) | Strongest EXIT_2 predictor — older entries lose more |
| sell_ratio | -0.106 (p=6.1e-13) | |
| e_peak_ratio | -0.106 (p=6.4e-13) | Sign flip vs all-trades (+0.055) |
| burst_count | -0.092 (p=3.0e-10) | |
| E_margin | +0.008 (p=0.576, ns) | Not predictive for EXIT_2 |

### Key Structural Finding

`E_margin` vs hold_sec Spearman rho=+0.293 (p=2.1e-293) — the strongest correlation found. Higher E headroom at entry → substantially longer hold times. This is the mechanism: more excitation headroom means EXIT_2 (subcritical E) fires later, extending hold duration.

### S Score (G4 composite)

S_score = f(E_margin, sell_ratio, burst_age_sec). Spearman rho=+0.056 vs pnl_pct (p=5.7e-12). Below 0.5 threshold — no escalation.

---

## G4 — Position Sizer Implementation

`core/sizing/position_sizer.py` built and tested. 9/9 unit tests pass.

### Test Results

| Test | Result |
|------|--------|
| test_s_floor | PASS |
| test_s_ceiling | PASS |
| test_s_multiplicative | PASS |
| test_cap_not_binding | PASS |
| test_cap_binding | PASS |
| test_relative_sizing_preserved | PASS |
| test_scale_floor | PASS |
| test_equity_update | PASS |
| test_zero_lambda_total | PASS |

S score formula: `S = max(0.25, S_e × S_s × S_a)` where:
- S_e: E_margin component
- S_s: sell_ratio (lambda_sell / lambda_total) component
- S_a: burst_age_sec component

Position size: `min(S × half_kelly × equity, max_pos_cap)`

---

## Output Files

| Path | Description |
|------|-------------|
| `results/phase_g/rth_filter/backtest_val_summary.json` | G1 extended-only run metrics |
| `results/phase_g/features/backtest_val_trades.json` | G2 runner output (raw trades, 14,898) |
| `results/phase_g/features/phase_g_trades.parquet` | G2 parquet with 7 new feature columns |
| `results/phase_g/features/feature_null_report.json` | G2 null rate report |
| `results/phase_g/correlations/phase_g_correlations.json` | G3 Spearman + Pearson results |
| `results/phase_g/correlations/charts/01–10` | G3 — 10 Plotly HTML charts |
| `core/sizing/position_sizer.py` | G4 PositionSizer production module |
| `core/sizing/__init__.py` | G4 package init |
| `tests/test_position_sizer.py` | G4 unit tests (9/9 passing) |
| `calibration/phase_g1_charts.py` | G1 chart script (ready; not run due to escalation) |
| `calibration/phase_g2_features.py` | G2 feature computation script |
| `calibration/phase_g3_correlations.py` | G3 correlation + chart script |
