---
tags:
  - type/results
  - domain/backtest
  - project/hawkes-ofi-impact
  - status/wip
created: 2026-04-12
---
# Phase L Results — Momentum Exhaustion & Burstiness Research

**Date:** 2026-04-12
**Input:** 1,088 events from `results/phase_h/h4_full_val/event_level_summary.json` (target PnL) and `results/phase_e_v6/backtest_val_trades.json` (trade features)
**Runtime:** 44.1s (32.6s parallel, 6 workers, ~33 events/sec)
**Status:** Pending approval

---

## Method

Six event-level features computed and correlated against `total_pnl_usd` from the H4 full validation run:

| Feature | Window | Source | Description |
|---------|--------|---------|-------------|
| cvd_slope | [T_event, T+300s] | trades | Linear slope of CVD(t) in shares/s |
| cvd_div | [T_event, T+300s] | trades + quotes | Spearman(CVD, mid) at 11 × 30s intervals |
| burstiness_cv | [T_event, T+300s] | trades | CV of inter-arrival times (std/mean) |
| ofi_autocorr | [T+300s, T+660s] | trades | Lag-1 autocorrelation of tick-test directions |
| sell_ratio_cv | all entries | J4 trades | CV of sell_ratio_at_entry across entries in event |
| spread_slope | [T_event, T+300s] | quotes | Linear slope of spread_pct(t) in %/s |

L5 (sell_ratio_cv) computed in main process from J4 trade records; no tick data needed. All tick features use tick-test Lee-Ready classification inline (no external classifier).

---

## Null Rates — All Escalation Checks PASS

| Feature | n_null | n_total | null_rate | Status |
|---------|--------|---------|-----------|--------|
| cvd_slope | 38 | 1,088 | 3.5% | PASS (≤20%) |
| cvd_div | 86 | 1,088 | 7.9% | PASS |
| burstiness_cv | 38 | 1,088 | 3.5% | PASS |
| ofi_autocorr | 121 | 1,088 | 11.1% | PASS |
| spread_slope | 100 | 1,088 | 9.2% | PASS |
| sell_ratio_cv | 15 | 1,088 | 1.4% | PASS |

---

## Feature Correlations vs total_pnl_usd (Spearman)

| Feature | rho | p | 95% CI | n | Sig |
|---------|-----|---|--------|---|-----|
| cvd_slope | +0.0040 | 0.899 | [-0.057, +0.072] | 1,050 | — |
| cvd_div | +0.0261 | 0.409 | [-0.033, +0.083] | 1,002 | — |
| burstiness_cv | -0.0440 | 0.155 | [-0.103, +0.013] | 1,050 | — |
| **ofi_autocorr** | **+0.1292** | **5.60e-05** | **[+0.074, +0.190]** | **967** | **\*\*\*** |
| **sell_ratio_cv** | **-0.0786** | **0.010** | **[-0.139, -0.017]** | **1,073** | **\*\*** |
| spread_slope | -0.0070 | 0.826 | [-0.069, +0.053] | 988 | — |
| burstiness_fano | -0.0901 | 0.003 | — | 1,050 | ** |

Bootstrap CI: 1,000 resamples, seed=42.

---

## Pairwise Feature Correlations (selected)

| Feature pair | Spearman rho |
|-------------|-------------|
| ofi_autocorr vs cvd_div | +0.216 |
| ofi_autocorr vs burstiness_cv | +0.128 |
| ofi_autocorr vs sell_ratio_cv | -0.132 |
| burstiness_cv vs spread_slope | +0.146 |
| cvd_slope vs cvd_div | +0.091 |

---

## Key Findings

**ofi_autocorr (primary finding):** The lag-1 autocorrelation of trade direction in [T+300s, T+660s] predicts event PnL (rho=+0.129, p=5.6e-05). Events with more persistent directional flow in the EPG warmup window produce better outcomes. This is the strongest single-feature predictor in the phase. The pairwise correlation with cvd_div (+0.216) suggests coherence: events where CVD and price move together also have more persistent OFI.

**sell_ratio_cv (secondary finding):** Higher intra-event variability in sell_ratio_at_entry → lower PnL (rho=-0.079, p=0.010). Events where sell pressure at entry is erratic (oscillating between high/low sell ratio across entries) perform worse than events with consistent directional character. Anticorrelated with ofi_autocorr (-0.132), consistent with interpretation.

**burstiness_fano:** The Fano factor (variance/mean of inter-arrival times) shows rho=-0.090 (p=0.003). More clustered trade arrivals relative to their mean rate predicts worse event PnL. This aligns with the sell_ratio_cv finding: events with irregular microstructure perform worse.

**cvd_slope, cvd_div, burstiness_cv, spread_slope:** No significant predictive relationship with event PnL. CVD momentum direction in the first 300s is not differentially predictive (rho=+0.004). Spread trajectory is flat (rho=-0.007). Inter-arrival CV by itself is not significant (p=0.155), though its Fano counterpart is.

**Summary:** Two features survive significance testing: ofi_autocorr (***) and sell_ratio_cv (**). Both point to the same underlying phenomenon — events with coherent, persistent directional structure in the burst produce better backtest outcomes than events with erratic flow.

---

## Output Files

| Path | Description |
|------|-------------|
| `results/phase_l/event_features_l.parquet` | 1,088 event rows with 6 features + pnl target |
| `results/phase_l/feature_correlations.json` | Spearman rho, p-values, bootstrap CI per feature |
| `results/phase_l/null_report.json` | Null rate per feature (escalation check record) |
| `results/phase_l/charts/01_cvd_slope_scatter.html` | CVD slope vs event PnL scatter |
| `results/phase_l/charts/02_cvd_div_scatter.html` | CVD-price divergence vs event PnL scatter |
| `results/phase_l/charts/03_burstiness_cv_scatter.html` | Burstiness CV vs event PnL scatter |
| `results/phase_l/charts/04_ofi_autocorr_scatter.html` | OFI autocorrelation vs event PnL scatter |
| `results/phase_l/charts/05_sell_ratio_cv_scatter.html` | Sell ratio CV vs event PnL scatter |
| `results/phase_l/charts/06_spread_slope_scatter.html` | Spread slope vs event PnL scatter |
| `results/phase_l/charts/07_feature_correlations_bar.html` | Correlation bar chart with 95% bootstrap CI |
| `results/phase_l/charts/08_feature_correlation_matrix.html` | 6×6 pairwise Spearman correlation heatmap |
| `results/phase_l/charts/09_quartile_violin.html` | PnL distribution by feature quartile (6 panels) |
| `results/phase_l/charts/10_cvd_slope_candlestick.html` | Candlestick grid (top/median/bottom events) — CVD signal |
| `results/phase_l/charts/11_cvd_div_candlestick.html` | Candlestick grid — CVD+mid overlay |
| `results/phase_l/charts/12_burstiness_cv_candlestick.html` | Candlestick grid — inter-arrival signal |
| `results/phase_l/charts/13_ofi_autocorr_candlestick.html` | Candlestick grid — OFI direction in EPG window |
| `results/phase_l/charts/14_sell_ratio_cv_candlestick.html` | Candlestick grid — sell ratio CV |
| `results/phase_l/charts/15_spread_slope_candlestick.html` | Candlestick grid — spread trajectory |
| `calibration/phase_l_features.py` | Phase L calibration script |
