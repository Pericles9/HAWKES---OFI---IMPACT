---
tags:
  - type/results
  - domain/backtest
  - project/hawkes-ofi-impact
  - status/approved
created: 2026-04-21
---
# Phase M Results — Burst Trajectory Research

**Date:** 2026-04-21
**Script:** `calibration/phase_m_burst_trajectory.py`
**Input:** 3,981 training events (all pre-val-boundary events in current catalog)
**Runtime:** ~14 hours (5 workers); T6 LVN Spearman alone ~13 min on 2.69M records
**Status:** Complete (Approved)

> **Smoke test (2026-04-19):** 5-event run, 9 min, 40 bursts, 5,324 LVN entries, 0 errors. All hard stops passed. Cold-start exempt features flagged correctly.

---

## Motivation

Prior research phases (K, K2, L, L v2, L3) studied entry-level features and event-level
aggregates. Phase M asks the complementary burst-level question: **which features predict
the quality of an individual burst window (Layer 1 candidates), and does LVN clearance
carry signal at the entry level (Layer 3 candidate)?**

A burst window is a continuous EPG PASS run of ≥5s from T_event. The outcome is burst MFE —
the maximum favorable excursion measured from burst_start_price to the best quote mid
during the window, net of half-spread.

---

## Architecture

### VolumeProfile Class

Event-anchored volume-at-price profile built from ticks starting at T_event.

| Parameter | Value |
|-----------|-------|
| bucket_width | median spread in first 60s of tick replay; fallback 0.01 |
| Maturity condition | >= 500 trades AND >= 600s elapsed since T_event |
| Profile shapes | P (peak in middle), b (bottom-heavy), D (top-heavy) |
| LVN clearance | distance to nearest HVN strictly above entry price, normalized by current spread |

### LVN Sample Queue

A pre-sorted list `(burst_idx, trade_idx_k, m0, s0, mfe, log1p_mfe)` processed via pointer
in the main tick replay loop. LVN clearance is computed **after** `profile.update()` for
trade k, ensuring the profile state reflects all trades through the sample point — no
look-ahead bias.

### Hawkes + EPG Replay

Identical to `backtest/runner.py`: K=1, beta_fixed=0.1, rho=0.99; REFIT_INTERVAL=50,
COLD_START_SIZE=1000. EPG: k=5, tau=300s, p=0.65, warmup=300s.

---

## Run Summary

| Metric | Value |
|--------|-------|
| Training events total | 3,981 |
| Events with data (no error) | 3,971 |
| Errors (missing quotes.parquet) | 10 (0.25%) |
| Burst windows | 31,739 |
| LVN entry samples | 2,690,494 |
| Hard stop violations | 0 |

---

## Hard Stop Results (T1b, T3, T5)

| Check | Threshold | Result | Status |
|-------|-----------|--------|--------|
| T1b: burst null outcome rate | < 30% | 10.9% | PASS |
| T3: epg_pass_fraction null rate | < 40% | 0.0% | PASS |
| T3: epg_flip_count null rate | < 40% | 0.0% | PASS |
| T3: n_base_trend null rate | < 40% | 3.6% | PASS |
| T3: n_base_vs_event_mean null rate | < 40% | 0.0% | PASS |
| T3: prior_burst_mfe_mean null rate | exempt | 13.0% | PASS (cold-start exempt) |
| T3: prior_burst_success_rate null rate | exempt | 25.1% | PASS (cold-start exempt) |
| T3: price_retention null rate | < 40% | 3.3% | PASS |
| T3: cvd_slope_T0 null rate | < 40% | 0.0% | PASS |
| T5: LVN null rate | < 60% | 12.9% | PASS |

Cold-start exempt features (`prior_burst_mfe_mean`, `prior_burst_success_rate`) are
structurally null for the first 1–2 bursts per event — they require prior burst history that
doesn't exist at event start. Exempt from the 40% hard stop check; logged with tag.

---

## Layer 1 — Burst-Level Spearman (outcome = burst MFE)

Bootstrap CI: 1,000 resamples. Features sorted by |rho|.

| Feature | rho | p | 95% CI | n | Sig |
|---------|-----|---|--------|---|-----|
| prior_burst_mfe_mean | +0.531 | 0.0 | [+0.519, +0.541] | 24,600 | *** cold-start exempt |
| prior_burst_success_rate | +0.493 | 0.0 | [+0.481, +0.503] | 21,158 | *** cold-start exempt |
| epg_flip_count | +0.223 | 0.0 | [+0.212, +0.235] | 28,276 | *** |
| n_base_vs_event_mean | +0.115 | 3.1e-84 | [+0.103, +0.127] | 28,276 | *** |
| epg_pass_fraction | +0.112 | 9.1e-80 | [+0.099, +0.123] | 28,276 | *** |
| cvd_slope_T0 | +0.100 | 4.9e-64 | [+0.088, +0.111] | 28,274 | *** |
| n_base_trend | −0.086 | 8.9e-38 | [−0.101, −0.072] | 22,100 | *** |
| poc_distance_pct | +0.079 | 1.2e-31 | [+0.064, +0.092] | 21,813 | *** |
| price_retention | +0.036 | 3.2e-09 | [+0.023, +0.048] | 27,356 | *** |
| profile_shape_encoded | +0.002 | 0.804 | [−0.012, +0.015] | 21,813 | ns |

**profile_shape_encoded** (P=1, b=-1, D=0) showed zero predictive power (p=0.804). The
P/b/D classification does not differentiate burst quality. Drop from any feature set.

---

## Layer 3 — LVN Clearance at Entry Level (n = 2,690,494)

| Feature | rho | p | 95% CI | Cap (99th pct) |
|---------|-----|---|--------|----------------|
| lvn_clearance_pct | +0.1053 | 0.0 | [+0.104, +0.107] | 30.5 ticks |

LVN entries where the profile is immature (< 500 trades OR < 600s elapsed) are excluded
from the Spearman computation (set to null during replay). The 99th-percentile cap of
30.5 ticks is applied before correlation to prevent outliers from inflating the estimate.

The signal is real and modest in size (rho~0.10). LVN clearance is a viable **continuous**
Layer 3 feature; it is not strong enough to use as a binary gate on its own.

---

## Maturity Breakdown

| Cohort | n | Fraction | Mean MFE | Null outcome rate |
|--------|---|----------|----------|-------------------|
| Mature (>= 500 trades AND >= 600s) | 24,474 | 77.1% | +0.049 | 10.9% |
| Immature | 7,265 | 22.9% | +0.020 | 11.0% |

Mature bursts have 2.5x mean MFE vs immature bursts. Null outcome rates are essentially
identical (10.9% vs 11.0%) — maturity amplifies directional signal, it does not filter
noise. A burst is "mature" not because it avoids bad outcomes but because it captures more
upside when conditions are favorable.

---

## Key Findings

**Historical burst features dominate:** `prior_burst_mfe_mean` (rho=+0.531) and
`prior_burst_success_rate` (rho=+0.493) are the two strongest predictors. A stock with a
track record of high-quality bursts earlier in the same event continues to produce
high-quality bursts. These features require at least 1 prior burst with a finite MFE — the
first burst per event is always cold-start null; the second burst is null for
`prior_burst_success_rate` if the first burst was null.

**EPG activity features are the strongest non-historical predictors:** `epg_flip_count`
(rho=+0.223) counts how many times the EPG gate transitioned FAIL→PASS after the initial
warmup. More oscillations → higher quality bursts. `epg_pass_fraction` (rho=+0.112)
measures the fraction of post-warmup time spent in PASS state. Both capture sustained
participation gate activity.

**Hawkes regime features (moderate):** `n_base_vs_event_mean` (rho=+0.115) — bursts where
current branching ratio is above the event mean are higher quality. `cvd_slope_T0`
(rho=+0.100) — stronger directional CVD at burst start is predictive. `n_base_trend`
(rho=−0.086) — an increasing branching ratio trend is negative; suggests the burst is in a
late/saturating phase.

**Volume profile shape is uninformative:** The P/b/D profile classification did not
differentiate burst quality. The feature adds complexity without value — remove it from
consideration.

**LVN clearance (Layer 3):** rho=+0.105 at 2.69M entry samples. The effect is consistent
across the large sample. Recommended treatment: continuous input feature, not a binary gate.

---

## Output Files

| Path | Description |
|------|-------------|
| `results/phase_m/burst_windows.parquet` | 31,739 burst windows with Layer 1 features and outcome |
| `results/phase_m/burst_profile_states.parquet` | VolumeProfile maturity state per burst |
| `results/phase_m/burst_features_layer1.parquet` | Burst-level features (wide format) |
| `results/phase_m/entry_lvn_features.parquet` | 2,690,494 LVN entry samples (mature profiles only) |
| `results/phase_m/layer1_spearman.json` | Layer 1 Spearman rho, p, CI per feature |
| `results/phase_m/layer3_lvn_spearman.json` | LVN clearance Spearman result |
| `results/phase_m/burst_maturity_breakdown.json` | Mature vs immature burst statistics |
| `results/phase_m/charts/01_layer1_rho_bar.html` | Layer 1 Spearman bar chart with 95% CI |
| `results/phase_m/charts/02_lvn_clearance_scatter.html` | LVN clearance vs MFE scatter (LOWESS overlay) |
| `calibration/phase_m_burst_trajectory.py` | Phase M calibration script (~1,344 lines) |

