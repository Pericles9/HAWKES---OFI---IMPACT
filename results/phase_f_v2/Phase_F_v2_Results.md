---
tags:
  - type/results
  - domain/backtest
  - project/hawkes-ofi-impact
  - status/abandoned
created: 2026-04-04
---
# Phase F v2 — Trade Feature Correlation & Excursion Analysis Results

**Date:** 2026-03-30
**Run:** 100-event stratified val sample, seed=42, OFI gate active (threshold=0.0)

---

## Reproducibility Check

| Metric | Phase F v2 | Baseline | Diff |
|--------|-----------|----------|------|
| Trade count | 15,557 | 15,557 | 0.0% |
| Profit Factor | 1.6183 | 1.6183 | 0.0000 |
| EXIT_1 count | 5,712 | 5,712 | 0.0% |

**PASS** — exact reproduction.

---

## Gap % Coverage

| Metric | Value |
|--------|-------|
| Trades with gap_pct | 0 / 15,557 |
| Coverage | 0.0% |
| Reason | Daily parquet files do not contain prior-date data for val-split events |

Gap_pct is NaN for all trades. Charts 42-45 render empty. This is a data availability limitation, not a code error.

---

## Top 5 Correlators — All Trades

### vs pnl_pct

| Rank | Feature | Pearson r | p-value | Spearman rho | p-value |
|------|---------|-----------|---------|--------------|---------|
| 1 | time_of_day_sec | -0.0623 | 7.6e-15 | -0.0459 | 5.2e-08 |
| 2 | lambda_sell_at_entry | -0.0545 | 1.0e-11 | -0.0853 | 1.7e-26 |
| 3 | lambda_total_at_entry | -0.0482 | 1.8e-09 | -0.0700 | 2.4e-18 |
| 4 | quote_imbalance_at_entry | 0.0407 | 3.7e-07 | 0.0478 | 1.3e-09 |
| 5 | microprice_dev_at_entry | 0.0382 | 1.5e-06 | 0.0502 | 3.6e-10 |

### vs mfe_pct

| Rank | Feature | Spearman rho | p-value |
|------|---------|--------------|---------|
| 1 | quote_imbalance_at_entry | 0.1360 | 4.1e-65 |
| 2 | spread_bps_at_entry | 0.1252 | 2.4e-55 |
| 3 | microprice_dev_at_entry | 0.1035 | 2.6e-38 |
| 4 | time_of_day_sec | -0.0669 | 6.9e-17 |
| 5 | lambda_buy_at_entry | -0.0538 | 2.0e-11 |

### vs mae_pct

| Rank | Feature | Pearson r | p-value | Spearman rho | p-value |
|------|---------|-----------|---------|--------------|---------|
| 1 | spread_bps_at_entry | -0.4524 | ~0 | -0.1314 | 7.2e-61 |
| 2 | microprice_dev_at_entry | 0.0835 | 1.8e-25 | 0.1107 | 1.4e-43 |
| 3 | time_of_day_sec | 0.0814 | 2.6e-24 | 0.0626 | 5.6e-15 |
| 4 | quote_imbalance_at_entry | 0.0589 | 1.9e-13 | 0.0931 | 2.7e-31 |
| 5 | lambda_sell_at_entry | -0.0381 | 1.6e-06 | -0.0749 | 8.8e-21 |

**Note:** `n_base_at_entry` is constant (0.145) across all trades because median Hawkes params are used for all events. It is excluded from rankings.

---

## Top Spearman Correlators (used for Section 7 joint charts)

Feature A: **n_base_at_entry** (excluded — constant)
Actual Feature A: **lambda_sell_at_entry** (Spearman rho = -0.085 vs pnl_pct)
Actual Feature B: **lambda_total_at_entry** (Spearman rho = -0.070 vs pnl_pct)

---

## Chart Inventory (50 charts)

### Section 1 — Correlation Heatmaps

| File | Description |
|------|-------------|
| `01_pearson_all.html` | Pearson r heatmap, features vs targets, all trades |
| `02_spearman_all.html` | Spearman rho heatmap, features vs targets, all trades |
| `03_pearson_by_exit.html` | Pearson r heatmap, 2x2 grid by exit type |
| `04_spearman_by_exit.html` | Spearman rho heatmap, 2x2 grid by exit type |

### Section 2 — Feature Distributions by Outcome (Win vs Loss)

| File | Description |
|------|-------------|
| `05_feature_dist_e_at_entry.html` | E(t) at entry |
| `06_feature_dist_e_dot_at_entry.html` | Edot at entry |
| `07_feature_dist_n_base_at_entry.html` | n_base at entry (constant — spike) |
| `08_feature_dist_lambda_total_at_entry.html` | Total lambda at entry |
| `09_feature_dist_lambda_buy_at_entry.html` | Lambda buy at entry |
| `10_feature_dist_lambda_sell_at_entry.html` | Lambda sell at entry |
| `11_feature_dist_ofi_norm_at_entry.html` | OFI_norm at entry |
| `12_feature_dist_quote_imbalance_at_entry.html` | Quote imbalance at entry |
| `13_feature_dist_microprice_dev_at_entry.html` | Microprice deviation from mid (bps) |
| `14_feature_dist_spread_bps_at_entry.html` | Spread at entry (bps) |
| `15_feature_dist_vol_accel_at_entry.html` | Volume acceleration at entry |
| `16_feature_dist_time_of_day_sec.html` | Time of day (seconds since 04:00 ET) |
| `17_feature_dist_gap_pct.html` | Gap % (empty — no data) |

### Section 3 — Feature Distributions by Exit Type

| File | Description |
|------|-------------|
| `18_feature_exit_e_at_entry.html` | E(t) at entry by exit type |
| `19_feature_exit_e_dot_at_entry.html` | Edot at entry by exit type |
| `20_feature_exit_n_base_at_entry.html` | n_base at entry by exit type |
| `21_feature_exit_lambda_total_at_entry.html` | Total lambda by exit type |
| `22_feature_exit_lambda_buy_at_entry.html` | Lambda buy by exit type |
| `23_feature_exit_lambda_sell_at_entry.html` | Lambda sell by exit type |
| `24_feature_exit_ofi_norm_at_entry.html` | OFI_norm by exit type |
| `25_feature_exit_quote_imbalance_at_entry.html` | Quote imbalance by exit type |
| `26_feature_exit_microprice_dev_at_entry.html` | Microprice deviation by exit type |
| `27_feature_exit_spread_bps_at_entry.html` | Spread (bps) by exit type |
| `28_feature_exit_vol_accel_at_entry.html` | Vol acceleration by exit type |
| `29_feature_exit_time_of_day_sec.html` | Time of day by exit type |
| `30_feature_exit_gap_pct.html` | Gap % by exit type (empty) |

### Section 4 — MFE/MAE Distributions

| File | Description |
|------|-------------|
| `31_mae_box_exit.html` | MAE box plot by exit type |
| `32_mfe_box_exit.html` | MFE box plot by exit type |
| `33_mae_box_outcome.html` | MAE box plot by outcome |
| `34_mfe_box_outcome.html` | MFE box plot by outcome |
| `35_scatter_exit.html` | MFE vs MAE scatter, colored by exit type |
| `36_scatter_outcome.html` | MFE vs MAE scatter, colored by outcome |
| `37_mae_heatmap.html` | MAE heatmap: exit type x outcome x bin |
| `38_mfe_heatmap.html` | MFE heatmap: exit type x outcome x bin |

### Section 5 — PnL Distributions

| File | Description |
|------|-------------|
| `39_pnl_by_exit.html` | PnL histogram by exit type |
| `40_pnl_by_outcome.html` | PnL histogram by outcome |
| `41_hold_by_exit.html` | Hold time histogram by exit type |

### Section 6 — Gap % Analysis

| File | Description |
|------|-------------|
| `42_gap_by_outcome.html` | Gap % by outcome (empty — no data) |
| `43_gap_by_exit.html` | Gap % by exit type (empty — no data) |
| `44_gap_vs_pnl.html` | Gap % vs PnL scatter (empty — no data) |
| `45_gap_vs_mae.html` | Gap % vs MAE scatter (empty — no data) |

### Section 7 — Joint Feature Heatmaps

| File | Description |
|------|-------------|
| `46_2d_n_base_at_entry_pnl.html` | n_base vs pnl_pct 2D density |
| `47_2d_lambda_sell_at_entry_pnl.html` | lambda_sell vs pnl_pct 2D density |
| `48_joint_n_base_at_entry_lambda_sell_at_entry.html` | n_base vs lambda_sell scatter by outcome |

### Section 8 — Time of Day

| File | Description |
|------|-------------|
| `49_pnl_by_tod.html` | PnL by time of day 2D density |
| `50_winrate_by_tod.html` | Win rate by time of day (30-min bins) |

---

## Output Files

| File | Description |
|------|-------------|
| `results/phase_f_v2/phase_f_v2_trades.parquet` | 15,557 trades with all entry features |
| `results/phase_f_v2/phase_f_v2_correlations.json` | Pearson + Spearman, all trades and by exit type |
| `results/phase_f_v2/charts/` | 50 standalone Plotly HTML charts |
| `results/phase_f_v2/Phase_F_v2_Results.md` | This document |

## Related

- [[Phase_F_Results]] — MFE/MAE excursion analysis that preceded this
- [[Phase_F_v2_1_Results]] — corrected version (n_base bug fixed); supersedes this document
- [[runner_audit_report]] — root cause of the n_base constant bug found in this run
- [[Scanner-Hawkes-OFI Impact]] — strategy spec
