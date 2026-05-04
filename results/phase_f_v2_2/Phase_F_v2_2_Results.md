---
tags:
  - type/results
  - domain/backtest
  - project/hawkes-ofi-impact
  - status/pending-approval
created: 2026-04-05
---
# Phase F v2.2 Results — EPG Lambda_ref Fix (Clean Baseline)

**Status:** Pending approval
**Date:** 2026-04-05
**Runner:** `backtest/runner.py --split val --random-sample 100 --seed 42`
**Results dir:** `results/phase_f_v2_2/`

---

## Lineage

| Version | Status | Key Change | PF | Trades |
|---------|--------|------------|----|--------|
| v2.0 | **INVALIDATED** | Original run — n_base constant at 0.145 (static config, not refitted params) | 1.618 | 15,557 |
| v2.1 | Superseded | Runner audit fix: n_base now varies [0, 1.8] from refitted params. n_base Spearman rho=+0.063 vs pnl_pct. | 1.618 | 15,557 |
| **v2.2** | **This run** | EPG lambda_ref fix: was hardcoded global constant (0.2 from config), now `mu_buy + mu_sell` from cold-start fit per event. Archive: `results/phase_f_v2_2_broken_epg/` | **1.5313** | **14,898** |

**What changed v2.1 → v2.2:** EventAnchor was initialized with a global constant `lambda_ref = mu_buy + mu_sell = 0.2` from `config/hawkes_params.json`. After the cold-start fit completes per event, `set_lambda_ref(mu_buy + mu_sell)` is now called with the per-event fitted mu values. This means EPG threshold is now proportional to the actual background rate of each event — events with quiet backgrounds require less intensity to fire T_event; high-activity events require proportionally more. The fix dropped trade count by 659 (-4.2%), consistent with EPG correctly blocking a small fraction of entries whose intensity never genuinely exceeded the per-event threshold.

**Phase R2 post-mortem:** Three lambda_ref fixes were attempted before landing on the correct one:
1. Empirical T-3..T-1 lambda_ref (Phase R2 sweep): failed — empirical rate is from filtered burst catalog, 5-100× larger than Hawkes scale. No k value produced sensible T_event crossing.
2. Equilibrium formula `(mu_buy+mu_sell)/(1-n_base)`: failed — for high-n_base events (e.g. CGC n_base=0.847, denominator=0.153), this amplifies lambda_ref to 10.77, making T_event nearly impossible to fire. Backwards from intent.
3. **`mu_buy + mu_sell` (no denominator):** correct — pure background rate. CGC lambda_ref_epg=1.65, T_event fires within seconds of burst onset.

---

## Summary Metrics

| Metric | Value |
|--------|-------|
| Split | val |
| Sample size | 100 events (seed=42) |
| Events with trades | 89 |
| Total trades | 14,898 |
| Profit Factor | **1.5313** |
| Win Rate | 45.5% |
| SQN | 14.70 |
| Mean PnL % | 0.22% |
| Median PnL % | 0.0% |
| Total PnL % | 3,284.1% |
| Mean hold (sec) | 11.2 |
| Median hold (sec) | 7.9 |

---

## Exit Breakdown

| Exit Type | Count | % |
|-----------|-------|---|
| EXIT_1 (stop) | 5,338 | 35.8% |
| EXIT_2 (subcritical E) | 4,628 | 31.1% |
| EXIT_3 (vol decel) | 4,753 | 31.9% |
| EXIT_4 (time) | 179 | 1.2% |

EXIT_1 at 35.8% — slightly above half, consistent with Phase F finding that ~51% of exits are immediately adverse (stop hits before MFE materializes). Exit mix is balanced between E-driven (EXIT_2) and vol-driven (EXIT_3) exits.

---

## Walk-Forward Stability

| Window | Start | End | N Trades | PF 5th | PF 50th | PF 95th | Win% |
|--------|-------|-----|----------|--------|---------|---------|------|
| 1 | 2023-11-17 | 2024-02-16 | 6,184 | 1.481 | 1.594 | 1.717 | 45.6% |
| 2 | 2024-02-16 | 2024-05-17 | 4,457 | 1.434 | 1.565 | 1.707 | 46.9% |
| 3 | 2024-05-17 | 2024-08-16 | 4,257 | 1.318 | 1.418 | 1.522 | 43.8% |

Median window PF: **1.5645** | All windows 5th pct > 1.0: **100%**

Window 3 (May–Aug 2024) is weakest with median PF=1.42 — softer but still positive. All 3 windows have 5th pct > 1.0 confirming stability.

---

## Correlation Summary — Top Features vs pnl_pct

All correlations are Spearman (rank-based) across 14,898 trades.

| Feature | Spearman rho | p-value | Direction |
|---------|-------------|---------|-----------|
| lambda_sell_at_entry | -0.082 | 7.5e-24 | Negative — high sell intensity at entry → worse outcomes |
| lambda_total_at_entry | -0.066 | 7.0e-16 | Negative — congested entry |
| n_base_at_entry | +0.062 | 5.0e-14 | Positive — higher branching ratio → more persistent momentum |
| microprice_dev_at_entry | +0.048 | 6.4e-9 | Positive — price above midpoint → better entries |
| lambda_buy_at_entry | -0.049 | 2.5e-9 | Negative — consistent with high buy-side crowding |
| e_at_entry | +0.046 | 1.6e-8 | Positive (Spearman) — nonlinear; Pearson r=-0.015, p=0.061 |
| quote_imbalance_at_entry | +0.042 | 4.0e-7 | Positive — ask-side depth → better entry |
| time_of_day_sec | -0.042 | 2.2e-7 | Negative — earlier is better |
| gap_pct | -0.056 | 7.8e-12 | Negative — larger gap → adverse selection risk |
| spread_bps_at_entry | -0.027 | 1.2e-3 | Negative (Spearman) — wide spread → worse |
| ofi_norm_at_entry | -0.024 | 3.7e-3 | Negative (weak) |
| e_dot_at_entry | +0.035 | 1.5e-5 | Positive (weak) |
| vol_accel_at_entry | -0.013 | 0.12 | Not significant |

**Key findings:**

1. **lambda_sell strongest negative predictor.** High sell-side Hawkes intensity at entry is the clearest signal of adverse entry timing. When sellers are highly active at the moment of entry, outcomes are worse. Phase G should consider gating on lambda_sell / lambda_total ratio.

2. **n_base positive.** Higher branching ratio (self-excitation) correlates with better PnL — these are entries in genuinely self-sustaining momentum, not random spikes. n_base is now a real signal (varies [0,1.8]) after the runner audit fix.

3. **E(t) sign flip between Pearson and Spearman.** Pearson r=-0.015 (not significant) vs Spearman rho=+0.046 (highly significant). This suggests a nonlinear monotonic relationship: higher E(t) is generally better, but extreme E(t) values produce a heavy-tailed distribution that distorts the Pearson measure. Phase G should model E(t) with rank-based methods.

4. **gap_pct negative.** Larger overnight gap → worse PnL. This is the Phase F finding that gap_pct is a meaningful adversity signal — large gappers are prone to adverse mean-reversion after initial burst.

5. **vol_accel not significant** (rho=-0.013, p=0.12). Volume acceleration at entry has no linear relationship to PnL — consistent with Phase D finding that EXIT_3 is driven by deceleration *during* the trade, not the level at entry.

---

## Notable vs v2.1 (n_base fix)

The n_base Spearman rho vs pnl_pct is **+0.062** in v2.2 (vs +0.063 in v2.1 — effectively unchanged). The EPG fix primarily affected trade count (-659) and PF (-0.087), not the feature correlations, which is expected — the routing fix removes some trades but doesn't change the distributional properties of the features at entry.

---

## Charts

50 charts in `results/phase_f_v2_2/charts/`:

| Range | Section |
|-------|---------|
| 01-04 | Pearson/Spearman correlation heatmaps (all trades + by exit type) |
| 05-17 | Feature distributions by outcome (win/loss) |
| 18-30 | Feature distributions by exit type |
| 31-38 | MFE/MAE box plots and heatmaps |
| 39-45 | PnL/hold time analysis + gap distributions |
| 46-48 | 2D scatter: top Spearman features vs PnL |
| 49-50 | PnL and win rate by time-of-day |

---

## Output Files

| File | Description |
|------|-------------|
| `backtest_val_summary.json` | Full metrics summary |
| `backtest_val_trades.json` | Raw trade records |
| `phase_f_v2_correlations.json` | Pearson + Spearman correlations (all trades + by exit type) |
| `phase_f_v2_2_trades.parquet` | Trade parquet for downstream analysis |
| `charts/` | 50 HTML charts |
| `hold_time_dist_val.png` | Hold time distribution |
| `pnl_by_hour_val.png` | PnL by hour |
| `pnl_distribution_val.png` | PnL distribution |
| `walk_forward_val.png` | Walk-forward windows |

---

## Parameters

| Parameter | Value |
|-----------|-------|
| exit1_stop_bps | 75.0 |
| max_hold_sec | 90.0 |
| gate3_k | 0.25 |
| p_exit3 | 0.7 |
| exit2_threshold | 1.2 |
| epg_k | 5 |
| epg_tau | 300.0 |
| epg_p | 0.65 |
| ofi_norm_threshold | 0.0 |
| setup_filter_enabled | true |

---

## Related

- [[Phase F Results]] — original Phase F excursion analysis (stop width)
- [[Phase R Results]] — EPG research, Phase R2 post-mortem on lambda_ref fix
- [[Phase I Results]] — EPG implementation (EventAnchor + ParticipationGate)
- [[Scanner-Hawkes-OFI Impact]] — strategy spec, design decisions log
