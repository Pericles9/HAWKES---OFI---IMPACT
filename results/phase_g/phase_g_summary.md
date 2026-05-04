# Phase G Summary

**Date:** 2026-04-06
**Baseline:** Phase F v2.2 — 100-event val sample (seed=42), PF=1.5313, 14,898 trades
**Status:** Pending owner approval

---

## G1 — RTH Filter Test

### ESCALATION TRIGGERED

**Criterion:** Filtered trade count < 8,000.
**Result:** Extended-only trade count = **4,148** (72.2% below threshold).

The assumption that RTH is a small fraction of the sample was wrong. 72% of baseline trades (10,750) occur during regular trading hours (9:30–16:00 ET).

### Comparison Table

| Metric | Baseline (all sessions) | Extended-only (G1) |
|--------|------------------------|-------------------|
| Trades | 14,898 | **4,148** |
| Trade count change | — | -72.2% |
| Profit Factor | 1.5313 | **1.8311** |
| Win Rate | 45.5% | 45.4% |
| SQN | 14.70 | 10.15 |
| Mean PnL % | 0.22% | **0.34%** |
| Median PnL % | 0.0% | 0.0% |
| Mean hold (s) | 11.2 | 11.9 |
| WF median PF | 1.5645 | **1.8323** |
| WF 5th pct > 1.0 | 100% | 100% |

### Exit Breakdown (Extended-only)

| Exit Type | Count | % |
|-----------|-------|---|
| EXIT_1 (stop) | 1,574 | 37.9% |
| EXIT_2 (subcritical E) | 1,071 | 25.8% |
| EXIT_3 (vol decel) | 1,459 | 35.2% |
| EXIT_4 (time) | 44 | 1.1% |

### Walk-Forward (Extended-only)

| Window | N Trades | PF 5th | PF 50th | PF 95th | Win% |
|--------|----------|--------|---------|---------|------|
| 2023-11-21 → 2024-02-20 | 2,388 | 1.641 | 1.832 | 2.049 | 45.4% |
| 2024-02-20 → 2024-05-21 | 916 | 1.454 | 1.799 | 2.277 | 44.0% |
| 2024-05-21 → 2024-08-20 | 844 | 1.594 | 1.875 | 2.206 | 47.0% |

### Output Files

| File | Status |
|------|--------|
| `results/phase_g/rth_filter/backtest_val_summary.json` | Written |
| `results/phase_g/rth_filter/rth_filter_summary.json` | Not written (escalation halted chart script) |
| `results/phase_g/rth_filter/charts/` | Not generated (escalation) |

---

## G2 — Feature Computation

### Null Report

| Feature | Null Count | Null Rate | Status |
|---------|-----------|-----------|--------|
| T_event_t_sec | 0 | 0.00% | OK |
| burst_age_sec | 0 | 0.00% | OK |
| e_peak_since_tevent_at_entry | 0 | 0.00% | OK |
| burst_count | 0 | 0.00% | OK |
| E_margin (derived) | 0 | 0.00% | OK |
| sell_ratio (derived) | 0 | 0.00% | OK |
| e_peak_ratio (derived) | 0 | 0.00% | OK |

All 7 new feature columns: **0 nulls, no escalation.**

### Feature Statistics

| Feature | Min | Median | Max | Std |
|---------|-----|--------|-----|-----|
| T_event_t_sec | 0.003 | 5914.1 | 32281.6 | 7442.5 |
| burst_age_sec | 300.0 | 8422.8 | 40033.8 | 8085.4 |
| e_peak_since_tevent | 4.53 | 77.58 | 820.85 | 147.05 |
| burst_count | 1 | 105 | 806 | 145.6 |
| E_margin | -0.200 | 0.291 | 0.997 | 0.350 |
| sell_ratio | 0.020 | 0.452 | 0.999 | 0.138 |
| e_peak_ratio | 0.001 | 0.028 | 1.000 | 0.135 |

`burst_age_sec` minimum = 300s matches EPG warmup (entries can't fire until 300s post-T_event). No negative values.
`e_peak_ratio` median = 0.028: at entry, E(t) is typically 2.8% of the burst peak — the main excitation has mostly decayed by the time entries occur.

### Output Files

| File | Status |
|------|--------|
| `results/phase_g/features/backtest_val_trades.json` | Written (14,898 trades, PF=1.5313) |
| `results/phase_g/features/phase_g_trades.parquet` | Written (3.3 MB, 14,898 rows) |
| `results/phase_g/features/feature_null_report.json` | Written |

---

## G3 — Feature Correlation Analysis

No new feature exceeds |rho| > 0.5 vs pnl_pct. No escalation.

### Spearman Correlations — New Features vs pnl_pct / mfe_pct / mae_pct

#### All Trades (n=14,898)

| Feature | vs pnl_pct | vs mfe_pct | vs mae_pct |
|---------|-----------|-----------|-----------|
| sell_ratio | **-0.072** (p=8.5e-19) | **-0.169** (p=6.7e-96) | -0.078 (p=2.0e-21) |
| e_peak_ratio | +0.055 (p=2.9e-11) | -0.025 (p=2.7e-3) | +0.039 (p=1.9e-6) |
| E_margin | +0.046 (p=1.6e-8) | +0.013 (p=0.11, ns) | +0.019 (p=2.2e-2) |
| burst_count | -0.039 (p=1.8e-6) | **-0.067** (p=3.0e-16) | +0.077 (p=3.8e-21) |
| burst_age_sec | -0.015 (p=0.069, ns) | **-0.070** (p=7.5e-18) | **+0.081** (p=6.9e-23) |

#### EXIT_2 Subset Only (n=4,628)

| Feature | vs pnl_pct | Notes |
|---------|-----------|-------|
| burst_age_sec | **-0.123** (p=5.7e-17) | Strongest EXIT_2 predictor — older entries lose more |
| sell_ratio | -0.106 (p=6.1e-13) | |
| e_peak_ratio | -0.106 (p=6.4e-13) | Sign flip vs all-trades (+0.055) |
| burst_count | -0.092 (p=3.0e-10) | |
| E_margin | +0.008 (p=0.576, ns) | E_margin not predictive for EXIT_2 specifically |

#### New Features vs hold_sec (Spearman)

| Feature | rho | p-value |
|---------|-----|---------|
| E_margin | **+0.293** | 2.1e-293 |
| burst_age_sec | +0.064 | 6.3e-15 |

`E_margin` vs hold_sec is the strongest correlation found: higher E headroom at entry → substantially longer hold times (trades don't exit early via EXIT_2).

### S Score (G4 composite)

S_score vs pnl_pct Spearman: rho=+0.056, p=5.7e-12. Below 0.5 threshold — no escalation.

### Output Files

| File | Status |
|------|--------|
| `results/phase_g/correlations/phase_g_correlations.json` | Written |
| `results/phase_g/correlations/charts/01_correlation_heatmap_all.html` | Written |
| `results/phase_g/correlations/charts/02_correlation_heatmap_exit2.html` | Written |
| `results/phase_g/correlations/charts/03_e_margin_by_outcome.html` | Written |
| `results/phase_g/correlations/charts/04_burst_age_by_outcome.html` | Written |
| `results/phase_g/correlations/charts/05_sell_ratio_by_outcome.html` | Written |
| `results/phase_g/correlations/charts/06_e_peak_ratio_by_outcome.html` | Written |
| `results/phase_g/correlations/charts/07_burst_count_by_outcome.html` | Written |
| `results/phase_g/correlations/charts/08_e_margin_vs_pnl_exit2.html` | Written |
| `results/phase_g/correlations/charts/09_burst_age_vs_pnl_exit2.html` | Written |
| `results/phase_g/correlations/charts/10_s_score_vs_pnl.html` | Written |

---

## G4 — Position Sizing Implementation

### Test Results: 9/9 PASS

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

`test_relative_sizing_preserved` (core invariant) — PASS.

### Output Files

| File | Status |
|------|--------|
| `core/sizing/position_sizer.py` | Written |
| `core/sizing/__init__.py` | Written |
| `tests/test_position_sizer.py` | Written — 9/9 passing |
| `backtest/runner.py` stub | Written — importable, instantiates without error |

---

## All Output Files

| Path | Description |
|------|-------------|
| `results/phase_g/rth_filter/backtest_val_summary.json` | G1 extended-only run metrics |
| `results/phase_g/features/backtest_val_trades.json` | G2 runner output (raw trades with new fields) |
| `results/phase_g/features/backtest_val_summary.json` | G2 run summary |
| `results/phase_g/features/phase_g_trades.parquet` | G2 parquet with all 7 new feature columns |
| `results/phase_g/features/feature_null_report.json` | G2 null rate report |
| `results/phase_g/correlations/phase_g_correlations.json` | G3 Pearson + Spearman results |
| `results/phase_g/correlations/charts/01–10` | G3 — 10 Plotly HTML charts |
| `core/sizing/position_sizer.py` | G4 PositionSizer production module |
| `tests/test_position_sizer.py` | G4 unit tests (9/9 passing) |
| `backtest/runner.py` | Updated — session filter, G2 tracking fields, G4 stub |
| `calibration/phase_g1_charts.py` | G1 chart script (ready; not run due to escalation) |
| `calibration/phase_g2_features.py` | G2 post-processing script |
| `calibration/phase_g3_correlations.py` | G3 correlation + chart script |
