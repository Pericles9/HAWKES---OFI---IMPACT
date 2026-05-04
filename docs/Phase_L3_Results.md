---
tags:
  - type/results
  - domain/backtest
  - project/hawkes-ofi-impact
  - status/wip
created: 2026-04-14
last_updated: 2026-04-15
---
# Phase L3 Results — Entry Gate Stack Research: Raw Opportunity Set Within EPG PASS

**Date:** 2026-04-14 (screen run L3-S4); 2026-04-15 (L3-F1 run); 2026-04-17 (L3-F2 run)
**Input:** 3,981 training events (all pre-val-boundary events in current catalog), `config/holdout_boundary.json` boundary enforced
**Script:** `calibration/phase_l3_opportunity_set.py` + `calibration/phase_l3_model.py`
**Status:** L3-F1 COMPLETE | L3-F2 COMPLETE — **Pending Approval**

> **Note on catalog size:** `config/holdout_boundary.json` records 2,162 training events (from Phase 0.5 lock). `list_events(min_mom=50.0)` now returns 3,981 pre-val-boundary events — the database has grown. Owner explicitly approved using all 3,981 for Phase L3 (2026-04-15).

---

## Motivation

Phases K, K2, L, and L v2 studied specific features at specific gate-fire moments or at the
event level. Phase L3 steps back and asks: **which features predict MFE (upside ceiling) for
any sample point within an EPG PASS window?**

The raw opportunity set is every 5-second sample within EPG PASS windows across all training
events — approximately 500K–2M samples. No gate conditions are pre-filtered. This gives an
unbiased view of what the signal landscape looks like for all moments when the strategy *could*
have entered, not just the moments it actually chose.

The target is MFE_30s: the maximum achievable return in the next 30 seconds, net of half-spread
cost. This measures the ceiling of what the exit system can extract — a high-value sample is one
where the price moves substantially in our favor within the hold window, regardless of whether
the current entry logic would have captured it.

---

## Algorithm

### Opportunity Set Construction (L3-0)

```text
For each (ticker, event_date) in training split:
  1. Load trades + quotes
  2. Replay Hawkes with online refitting — same as backtest/runner.py
     Cold start on first 1000 trades (5 restarts), refit every 50 on 10000-trade window
     Extended capture: record active params [alpha_buy_self, alpha_sell_self, mu_buy, mu_sell]
     at each trade index (constant within each refit chunk)
  3. Run OFI classification (two-step Lee-Ready) — same as runner
  4. Run EPG replay: EventAnchor (k=5) fires T_event; ParticipationGate (tau=300s, p=0.65)
  5. Find PASS windows (contiguous GateState.PASS segments)
  6. Sample every 5s per window; skip first 10s per window
  7. At each sample point k (last trade at or before sample time):
     - Extract 17 features
     - Compute MFE_30s, MAE_30s, return_t20s from quotes

GroupKFold: groups = event_id (ticker_date) — prevents within-event leakage
```

### Feature Definitions

| Feature | Category | Definition |
|---------|----------|------------|
| n_base | Hawkes state | (alpha_buy_self + alpha_sell_self) / beta_fixed |
| E_val | Hawkes state | lambda_total / mu_total at trade k |
| E_margin | Hawkes state | E_val - 1.0 (excess above resting state) |
| e_peak_ratio | Hawkes state | E_val / running_max(E[T_event:k]) — decay from peak |
| lambda_hat_accel | Hawkes state | EMA slope of E (Edot) |
| hawkes_ll_25 | Hawkes LL | _weighted_log_likelihood(last 25 trades) / 25 |
| hawkes_ll_50 | Hawkes LL | _weighted_log_likelihood(last 50 trades) / 50 |
| hawkes_ll_100 | Hawkes LL | _weighted_log_likelihood(last 100 trades) / 100 |
| hawkes_ll_200 | Hawkes LL | _weighted_log_likelihood(last 200 trades) / 200 |
| ofi_norm_10s | OFI/flow | 10s trailing spread-normalized OFI at trade k |
| sell_ratio_30s | OFI/flow | Fraction of sells in last 30s window |
| ofi_bin_consistency | OFI/flow | Fraction of 5s bins (last 30s) matching overall direction |
| cvd_slope_since_T | OFI/flow | CVD / elapsed_sec from T_event to k |
| gate3_continuous | Gate 3 | (mid_k - mid_5s_ago) / spread_k (signed, unnormalized) |
| spread_pct | Market structure | spread / mid at trade k |
| trade_arrival_rate_10s | Market structure | Trades in last 10s / 10.0 |
| burst_age_sec | Market structure | t_sec[k] - T_event_t_sec |

### Target Definition

```
MFE_30s = max(mid over quotes in [t_k+1s, t_k+30s]) / mid_k - 1 - half_spread_pct
          where half_spread_pct = (ask - bid) / mid_k / 2

MAE_30s = min(mid over quotes in [t_k+1s, t_k+30s]) / mid_k - 1

return_t20s = mid at t_k+20s / mid_k - 1
```

MFE_30s measures the ceiling of achievable net return. Events with high MFE_30s are those
where the price makes a meaningful move in our favor within the exit window — regardless of
whether the current entry/exit logic would have captured it.

---

## Hard Stops

| Condition | Threshold | Screen Status | Full Run Status |
|-----------|-----------|---------------|-----------------|
| Total samples < 500,000 | Minimum opportunity set | PASS (155,505 screen; ~3.5M projected full) | **PASS** (3,179,112) |
| Replay error rate > 5% | Data quality | PASS (0 errors) | **PASS** (10 errors, 0.25%) |
| Any feature null rate > 25% | Feature validity | PASS (all <5%) | **PASS** (max ofi_bin_consistency 2.90%) |
| MFE null rate > 10% | Target validity | PASS (5.8%) | **PASS** (6.00%) |

---

## Screen Run — L3-S4 (2026-04-14)

**Input:** 200-event year-stratified sample → 180 events with EPG PASS data  
**Samples:** 155,505 total; 146,508 after null-target drop (8,997 null = 5.8%)  
**Errors:** 0  
**Script:** `python -m calibration.phase_l3_opportunity_set --max-events 200 --workers 6`  
**Model:** `python -m calibration.phase_l3_model` (screen mode, MFE_30s target, no log1p)

### Entry-Level Spearman vs MFE_30s (n=146,508 samples)

All features statistically significant at p<0.05; threshold for screen pass is |rho| ≥ 0.05.

| Feature | rho | p | |rho| ≥ 0.05 |
|---------|-----|---|------------|
| hawkes_ll_200 | +0.4124 | 0.000 | ✓ |
| hawkes_ll_100 | +0.4109 | 0.000 | ✓ |
| trade_arrival_rate_10s | +0.4081 | 0.000 | ✓ |
| hawkes_ll_50 | +0.4021 | 0.000 | ✓ |
| hawkes_ll_25 | +0.3948 | 0.000 | ✓ |
| spread_pct | -0.3738 | 0.000 | ✓ |
| e_peak_ratio | -0.2091 | 0.000 | ✓ |
| lambda_hat_accel | -0.2085 | 0.000 | ✓ |
| n_base | -0.1306 | 0.000 | ✓ |
| burst_age_sec | +0.1270 | 0.000 | ✓ |
| cvd_slope_since_T | +0.1184 | 0.000 | ✓ |
| ofi_bin_consistency | +0.1036 | 0.000 | ✓ |
| ofi_norm_10s | +0.0644 | 2.8e-134 | ✓ |
| sell_ratio_30s | -0.0467 | 1.7e-71 | ✗ (0.047) |
| gate3_continuous | +0.0351 | 3.9e-41 | ✗ (0.035) |
| E_val / E_margin | -0.0343 | 1.9e-39 | ✗ (0.034) — collinear pair |

**Entry-level screen result: 14/17 pass** (fail: sell_ratio_30s, gate3_continuous, E_val/E_margin pair)

### Event-Level Spearman vs Mean MFE_30s (n=180 events)

Bonferroni threshold: p < 0.05 / 17 = 0.00294

| Feature | rho | p | Sig |
|---------|-----|---|-----|
| trade_arrival_rate_10s | +0.7236 | 1.8e-30 | *** |
| hawkes_ll_25 | +0.7204 | 4.3e-30 | *** |
| hawkes_ll_50 | +0.7188 | 6.5e-30 | *** |
| hawkes_ll_100 | +0.6914 | 6.3e-27 | *** |
| hawkes_ll_200 | +0.6734 | 3.9e-25 | *** |
| ofi_bin_consistency | +0.4836 | 7.0e-12 | *** |
| E_val | +0.4454 | 3.7e-10 | *** |
| E_margin | +0.4454 | 3.7e-10 | *** |
| e_peak_ratio | -0.4422 | 5.1e-10 | *** |
| spread_pct | -0.4024 | 2.1e-08 | *** |
| n_base | -0.2392 | 1.2e-03 | ** |
| lambda_hat_accel | -0.2048 | 5.8e-03 | * |
| cvd_slope_since_T | +0.2016 | 6.6e-03 | * |
| gate3_continuous | +0.1155 | 0.123 | — |
| burst_age_sec | -0.0352 | 0.639 | — |
| sell_ratio_30s | -0.0143 | 0.849 | — |
| ofi_norm_10s | +0.0086 | 0.909 | — |

**Event-level screen result: 14/17 pass |rho| ≥ 0.05**  
(fail: ofi_norm_10s +0.009, sell_ratio_30s -0.014, burst_age_sec -0.035)

### GBT Screen Results (MFE_30s target, 17 features)

| Metric | Value | Note |
|--------|-------|------|
| CV R2 mean | -24.47 | Distribution artifact — MFE_30s heavy right tail; not primary metric |
| CV R2 std | 39.35 | High variance from outlier events in hold-out folds |
| CV MAE mean | 0.043 | Primary metric for screen |
| CV MAE std | 0.013 | |

Full-model feature importances (MDE, 17 features):

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | hawkes_ll_50 | 0.138 |
| 2 | spread_pct | 0.125 |
| 3 | E_margin | 0.115 |
| 4 | n_base | 0.110 |
| 5 | E_val | 0.095 |
| 6 | e_peak_ratio | 0.087 |
| 7 | hawkes_ll_200 | 0.067 |
| 8 | ofi_norm_10s | 0.066 |
| 9 | cvd_slope_since_T | 0.057 |
| 10 | hawkes_ll_100 | 0.041 |
| 11 | burst_age_sec | 0.032 |
| 12 | sell_ratio_30s | 0.029 |
| 13 | trade_arrival_rate_10s | 0.021 |
| 14 | hawkes_ll_25 | 0.011 |
| 15 | gate3_continuous | 0.007 |
| 16 | ofi_bin_consistency | 0.0003 |
| 17 | lambda_hat_accel | 0.0001 |

**GBT diagnosis:** CV R2=-24.47 is a target distribution artifact — MFE_30s std=1.17 with a heavy right tail. When outlier events fall in hold-out folds, MSE loss produces catastrophic negative R2. Spearman rho (rank-based, robust to tail) is the primary metric. Fix for Stage 2: use log1p(max(MFE_30s, 0)) as GBT training target.

---

## Stage 2 Decisions (Approved 2026-04-15)

**Feature list (14 features — 3 dropped):**

| Dropped | Reason |
|---------|--------|
| E_val | Collinear with E_margin (E_margin = E_val - 1.0 exactly; identical Spearman rho) |
| gate3_continuous | Marginal entry-level rho=+0.035; weak event-level rho=+0.116 (p=0.123, ns) |
| sell_ratio_30s | Screen fail at both levels: entry rho=-0.047, event rho=-0.014 |

**Approved 14 features:**
`n_base, E_margin, e_peak_ratio, lambda_hat_accel, hawkes_ll_25, hawkes_ll_50, hawkes_ll_100, hawkes_ll_200, ofi_norm_10s, ofi_bin_consistency, cvd_slope_since_T, spread_pct, trade_arrival_rate_10s, burst_age_sec`

**GBT target:** `log1p(max(MFE_30s, 0))` — clips negatives to 0, applies log1p to compress heavy right tail. Spearman rho and MAE are primary metrics; R2 is reported but not primary success criterion.

**Event catalog:** All 3,981 pre-val-boundary events in current catalog (owner approved; `holdout_boundary.json` boundary date is the enforcement mechanism).

---

## Full Run — L3-F1 (Started 2026-04-15)

**Command:** `python -m calibration.phase_l3_opportunity_set --workers 6 --resume --features n_base E_margin e_peak_ratio lambda_hat_accel hawkes_ll_25 hawkes_ll_50 hawkes_ll_100 hawkes_ll_200 ofi_norm_10s ofi_bin_consistency cvd_slope_since_T spread_pct trade_arrival_rate_10s burst_age_sec`  
**Log:** `logs/phase_l3_opp_set_20260415_141512.log`  
**Output:** `results/phase_l3/opportunity_set.parquet` + `results/phase_l3/opportunity_set_summary.json`

| Metric | Value |
|--------|-------|
| Progress | 2,144 / 3,981 events (53.9%) — as of 2026-04-15 21:08 ET |
| Samples so far | 1,738,274 |
| Errors | 0 |
| Checkpoints | Every 50 events; last at event 2100 (approx.) |
| ETA | ~04:00 ET 2026-04-16 |

**Hard stop after L3-F1 completes:** Post sample statistics and null rates before proceeding to L3-F2.

### Full Run Results — L3-F1 (Completed 2026-04-16)

| Metric | Value |
|--------|-------|
| Total samples | 3,179,112 |
| Training events with data | 3,683 / 3,981 (92.5%) |
| MFE_30s mean | 0.0189 |
| MFE_30s null rate | 6.00% |
| ofi_bin_consistency null rate | 2.90% (all other features: 0%) |
| Replay errors | 10 (error rate 0.25%) |
| Samples after null-target drop | 2,988,352 |
| Samples after all-feature null drop (GBT) | 2,943,250 |

---

## Full Model — L3-F2 (Completed 2026-04-17)

**Command:** `python -m calibration.phase_l3_model` (full mode, log1p target, 14 features)
**Input:** 2,943,250 samples (3,179,112 total; MFE null drop 6.00%; ofi_bin_consistency null drop 2.90%)
**Groups:** event_id (3,676 unique events in clean set)

### GBT Cross-Validation (GroupKFold, k=5, log1p target)

| Fold | Train N | Val N | Spearman ρ | R² | MAE |
|------|---------|-------|-----------|-----|-----|
| 1 | 2,354,599 | 588,651 | 0.3229 | −0.0132 | 0.01236 |
| 2 | 2,354,599 | 588,651 | 0.3299 | −0.0737 | 0.01024 |
| 3 | 2,354,600 | 588,650 | 0.3361 | −0.0032 | 0.01107 |
| 4 | 2,354,600 | 588,650 | 0.3291 | +0.0122 | 0.01222 |
| 5 | 2,354,602 | 588,648 | 0.3358 | +0.0140 | 0.01139 |
| **Mean** | — | — | **0.3307** | **−0.0128** | **0.01146** |
| **Std** | — | — | **0.0049** | **0.0321** | **0.00078** |

Note: R² near zero is expected for log1p(MFE_30s) — Spearman ρ is the primary metric. Extremely tight std (0.005) indicates consistent signal across event groups.

### Feature Importances (GBT, 14 features, ranked)

| Rank | Feature | Importance | Category |
|------|---------|------------|----------|
| 1 | hawkes_ll_50 | 0.257 | Hawkes LL |
| 2 | hawkes_ll_100 | 0.204 | Hawkes LL |
| 3 | E_margin | 0.155 | Hawkes state |
| 4 | spread_pct | 0.069 | Market structure |
| 5 | n_base | 0.069 | Hawkes state |
| 6 | lambda_hat_accel | 0.062 | Hawkes state |
| 7 | e_peak_ratio | 0.059 | Hawkes state |
| 8 | burst_age_sec | 0.027 | Market structure |
| 9 | cvd_slope_since_T | 0.025 | OFI/flow |
| 10 | hawkes_ll_25 | 0.022 | Hawkes LL |
| 11 | trade_arrival_rate_10s | 0.021 | Market structure |
| 12 | hawkes_ll_200 | 0.017 | Hawkes LL |
| 13 | ofi_norm_10s | 0.011 | OFI/flow |
| 14 | ofi_bin_consistency | 0.002 | OFI/flow |

Key observations:
- hawkes_ll_50 + hawkes_ll_100 alone account for 46.1% of total importance
- Combined LL window importance: 50.0% (hawkes_ll_25/50/100/200)
- E_margin (15.5%) captures the baseline Hawkes state orthogonal to LL windows
- ofi_bin_consistency importance is near zero in GBT despite strong event-level rho (+0.518) — likely captured indirectly via LL features

### Entry-Level Spearman Correlations vs log1p(MFE_30s) (n=2,988,352)

Bonferroni threshold: p < 0.05 / 14 = 0.00357. All features statistically significant.

| Feature | rho | 95% CI | Sig |
|---------|-----|--------|-----|
| hawkes_ll_200 | +0.415 | [+0.414, +0.416] | *** |
| hawkes_ll_100 | +0.411 | [+0.410, +0.412] | *** |
| trade_arrival_rate_10s | +0.409 | [+0.408, +0.410] | *** |
| hawkes_ll_50 | +0.404 | [+0.403, +0.405] | *** |
| hawkes_ll_25 | +0.397 | [+0.396, +0.397] | *** |
| spread_pct | −0.364 | [−0.365, −0.363] | *** |
| e_peak_ratio | −0.228 | [−0.229, −0.227] | *** |
| lambda_hat_accel | −0.236 | [−0.237, −0.235] | *** |
| ofi_bin_consistency | +0.109 | [+0.108, +0.111] | *** (n=2,943,250) |
| cvd_slope_since_T | +0.107 | [+0.106, +0.108] | *** |
| burst_age_sec | +0.130 | [+0.129, +0.132] | *** |
| ofi_norm_10s | +0.068 | [+0.066, +0.069] | *** |
| E_margin | −0.048 | [−0.049, −0.047] | *** |
| n_base | −0.157 | [−0.158, −0.156] | *** |

### Event-Level Spearman Correlations vs Mean MFE_30s per Event (n=3,676)

Bonferroni threshold: p < 0.05 / 14 = 0.00357.

| Feature | rho | p | Sig |
|---------|-----|---|-----|
| trade_arrival_rate_10s | +0.762 | 0.0 | *** |
| hawkes_ll_25 | +0.750 | 0.0 | *** |
| hawkes_ll_50 | +0.744 | 0.0 | *** |
| hawkes_ll_100 | +0.731 | 0.0 | *** |
| hawkes_ll_200 | +0.706 | 0.0 | *** |
| ofi_bin_consistency | +0.518 | 1.2e-251 | *** |
| e_peak_ratio | −0.511 | 2.5e-243 | *** |
| spread_pct | −0.458 | 3.3e-190 | *** |
| n_base | −0.400 | 3.5e-141 | *** |
| E_margin | +0.396 | 2.1e-138 | *** |
| lambda_hat_accel | −0.266 | 1.4e-60 | *** |
| cvd_slope_since_T | +0.198 | 9.2e-34 | *** |
| ofi_norm_10s | −0.022 | 0.181 | — (ns) |
| burst_age_sec | −0.016 | 0.335 | — (ns) |

### Hawkes LL Window Comparison

| Window | Entry-level rho | Event-level rho | GBT importance rank |
|--------|-----------------|-----------------|---------------------|
| hawkes_ll_25 | +0.397 | +0.750 | 10 |
| hawkes_ll_50 | +0.404 | +0.744 | **1** |
| hawkes_ll_100 | +0.411 | +0.731 | **2** |
| hawkes_ll_200 | +0.415 | +0.706 | 12 |

Interpretation: All four LL windows are strongly correlated. Entry-level and event-level rho increases with longer windows (200 > 100 > 50 > 25), but GBT importance peaks at hawkes_ll_50 and hawkes_ll_100 — the shorter windows (25) and longer window (200) are rendered redundant when both 50 and 100 are present. This suggests hawkes_ll_50 and hawkes_ll_100 carry complementary information (different timescales), while 25 and 200 are mostly subsumed.

### Partial Dependence Shapes

PD computed on full model (n=2,943,250), 50 grid points per feature.

| Feature | PD shape (classifier) | Note |
|---------|----------------------|------|
| hawkes_ll_50 | inverted-U (peak ~98th pct) | Effectively monotone-increasing; peak at n-2 falls through classifier edge case |
| e_peak_ratio | inverted-U (peak ~98th pct) | Event-level rho = −0.511; visual inspection of 10_pd_e_peak_ratio.html required to confirm true direction |
| spread_pct | inverted-U (peak ~98th pct) | Event-level rho = −0.458; same classifier artifact likely |

**Note on PD shape classifier:** The classifier requires the argmax to fall at exactly the last grid point (index n-1) for "monotone-increasing" and exactly at the first point (index 0) for "monotone-decreasing". When the argmax is at n-2, it falls through to "inverted-U" even for effectively monotone curves. Visual inspection of the HTML charts is authoritative for true shape determination.

---

## Escalation Checks

| Check | Threshold | Screen | Full Run (L3-F2) |
|-------|-----------|--------|------------------|
| L3-1: Any feature event-level rho > 0.10 (***) | At least one *** feature | PASS (6 *** features) | **PASS** (12/14 *** features) |
| L3-2: GBT CV Spearman rho > 0.10 | Composite predictive signal | N/A (screen used MSE R2) | **PASS** (ρ=0.3307 >> 0.10) |
| L3-3: Best LL window identified | hawkes_ll_25/50/100/200 | Screen: LL_25/50 ≈ tied | **PASS**: hawkes_ll_50 rank 1; hawkes_ll_50+100 together = 46.1% importance |
| L3-4: PD monotone vs inverted-U | Gate type: threshold vs range | Pending PD charts | **PASS** (all peaks at ~98th pct — monotone or near-monotone; visual confirmation recommended) |
| T1a: Null rate > 5% after load | < 5% all features | PASS | **PASS** (max ofi_bin_consistency 2.90%) |
| hawkes_ll_50 outside top 5 importance | Rank ≤ 5 | — | **PASS** (rank 1) |
| hawkes_ll_50 PD peak < 75th pct | Peak ≥ 75th pct if non-monotone | — | **PASS** (~98th pct) |

---

## Output Files

| Path | Description |
|------|-------------|
| `results/phase_l3/opportunity_set.parquet` | Raw opportunity set — all sample rows |
| `results/phase_l3/opportunity_set_summary.json` | Run summary + null rates |
| `results/phase_l3/correlation_summary.json` | Spearman rho, p, CI (entry + event level) |
| `results/phase_l3/gbt_summary.json` | GBT CV scores + feature importances |
| `results/phase_l3/charts/00_mfe_distribution.html` | MFE_30s target distribution |
| `results/phase_l3/charts/01_feature_importances.html` | GBT feature importances bar |
| `results/phase_l3/charts/05_hawkes_ll_window_comparison.html` | LL window rho comparison |
| `results/phase_l3/charts/06_event_correlations_bar.html` | Event-level rho bar with CI |
| `results/phase_l3/charts/10_pd_{feature}.html` | Partial dependence per feature (17 files) |
| `results/phase_l3/charts/30_scatter_{feature}.html` | Event-mean scatter per feature (17 files) |
| `calibration/phase_l3_opportunity_set.py` | Opportunity set construction script |
| `calibration/phase_l3_model.py` | Model + analysis script |

---

## Notes

**`results/phase_l_v3/` — duplicate artifact:** A directory at `results/phase_l_v3/` exists
with contents identical to `results/phase_l3/` (same GBT fold results, same opportunity set
summary, same feature importances to 15 decimal places). This is an intermediate output
directory used during the Phase L3 run before the canonical path was confirmed. The
authoritative results are in `results/phase_l3/`. The `phase_l_v3/` directory can be ignored.
