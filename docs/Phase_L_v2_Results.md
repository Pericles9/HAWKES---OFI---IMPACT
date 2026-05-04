---
tags:
  - type/results
  - domain/backtest
  - project/hawkes-ofi-impact
  - status/wip
created: 2026-04-13
---
# Phase L v2 Results — Mid-Structure OFI Autocorrelation (EPG PASS Windows)

**Date:** 2026-04-13
**Input:** 1,088 events from `results/phase_h/h4_full_val/event_level_summary.json` (target PnL),
`results/phase_e_v6/backtest_val_trades.json` (T_event_t_sec + sell_ratio), and
`results/phase_l/event_features_l.parquet` (Phase L features carried forward)
**Runtime:** ~2 minutes (6 workers)
**Status:** Pending approval

---

## Motivation

Phase L computed `ofi_autocorr` as the lag-1 autocorrelation of **tick-level** trade directions
(consecutive trade-by-trade). This measures sub-second direction persistence driven by HFT
order-splitting — not relevant at the 5–90s timescale where the strategy actually operates.

Phase L v2 recomputes `ofi_autocorr` across **EPG PASS windows** using **5s-binned signed volume**.
This aligns the measurement with the participation gate's definition of when the strategy is active,
and uses a bin width that matches the strategy's minimum timescale.

---

## Algorithm

### EPG Reconstruction (No Hawkes Re-fit Required)

`T_event_t_sec` is stored in each trade record and identifies when the EventAnchor fired.
`ParticipationGate` is replayed from that point forward using only dollar volumes and the
EPG config (half-life=300s, p=0.65, warmup=300s) — no Hawkes intensity recomputation needed.

```
For each event:
  1. Load session trades via load_trades(ticker, date, 0.0)
  2. Activate ParticipationGate at T_event_t_sec
  3. Replay each post-T_event trade: gate.update(price * size, t_sec) → {WARMUP, PASS, FAIL}
  4. Extract contiguous PASS windows (consecutive PASS-state trades)
```

### 5s-Binned OFI Autocorrelation

```
For each PASS window [t_start, t_end]:
  1. Collect trades in window; assign bin_k = floor((t - T_event_t_sec) / 5.0)
  2. Aggregate: signed_vol_k = Σ tick_test_side_i * size_i for trades in bin_k
  3. Fill missing bins in [b_min, b_max] with 0 (no trades = neutral direction)
  4. Require ≥ 6 bins (= 30s minimum window)
  5. Compute Pearson lag-1: corr(bins[:-1], bins[1:])

Event-level: weighted mean (weighted by bin count per window)
```

---

## EPG Pass Window Statistics

| Metric | Value |
|--------|-------|
| Median total PASS seconds per event | 3,732s (~62 min) |
| Median PASS windows per event | 10.0 |
| Events with zero PASS windows | 0 (0.0%) |
| Hard stop threshold (>10% zero) | PASS |
| Hard stop threshold (median < 60s) | PASS |

---

## Null Rates — All Escalation Checks PASS

| Feature | n_null | n_total | null_rate | Status |
|---------|--------|---------|-----------|--------|
| ofi_autocorr_5s | 0 | 1,088 | 0.0% | PASS |
| ofi_autocorr_10s | 0 | 1,088 | 0.0% | PASS |
| pass_window_ac_std | 50 | 1,088 | 4.6% | PASS (≤20%) |

Phase L features carried forward — null rates unchanged from Phase L.

---

## Feature Correlations vs total_pnl_usd (Spearman)

| Feature | rho | p | 95% CI | n | Sig |
|---------|-----|---|--------|---|-----|
| **ofi_autocorr_5s** | **+0.3148** | **1.894e-26** | **[+0.263, +0.369]** | **1,088** | **\*\*\*** |
| **ofi_autocorr_10s** | **+0.2014** | **2.037e-11** | **[+0.144, +0.259]** | **1,088** | **\*\*\*** |
| pass_window_ac_std | +0.0213 | 0.494 | [-0.042, +0.080] | 1,038 | — |
| cvd_slope | +0.0040 | 0.898 | [-0.057, +0.063] | 1,050 | — |
| cvd_div | +0.0261 | 0.409 | [-0.037, +0.086] | 1,002 | — |
| burstiness_cv | -0.0440 | 0.155 | [-0.104, +0.021] | 1,050 | — |
| **burstiness_fano** | **-0.0901** | **0.003** | **[-0.147, -0.035]** | **1,050** | **\*\*** |
| spread_slope | -0.0070 | 0.826 | [-0.068, +0.057] | 988 | — |
| **sell_ratio_cv** | **-0.0786** | **0.010** | **[-0.137, -0.019]** | **1,073** | **\*\*** |

Bootstrap CI: 1,000 resamples, seed=42.

---

## Phase L vs Phase L v2: ofi_autocorr Comparison

| Version | Feature spec | rho | p | CI |
|---------|-------------|-----|---|---|
| Phase L | Tick-level lag-1 (trade-by-trade), window [T+300s, T+660s] | +0.1292 | 5.60e-05 | [+0.074, +0.190] |
| Phase L v2 | 5s-binned signed volume, EPG PASS windows (all) | **+0.3148** | **1.89e-26** | **[+0.263, +0.369]** |

The corrected specification produces a 2.4× improvement in rho (0.315 vs 0.129) with a
dramatically lower p-value (1.9e-26 vs 5.6e-05). This validates the spec's prediction that
the tick-level measure captured sub-second HFT patterns irrelevant to the strategy's timescale.

---

## ofi_autocorr_5s Distribution

| Statistic | Value |
|-----------|-------|
| Mean | +0.0908 |
| Std | 0.0767 |
| Median | +0.0902 |
| Range | Roughly [-0.1, +0.5] across events |

The distribution is centered well above zero, meaning directional persistence in 5s bins is
the norm during EPG PASS windows — consistent with the burst selection mechanism (EPG fires
when dollar volume is above its running peak, which concentrates informed order flow).

---

## Key Findings

**ofi_autocorr_5s (primary finding):** The 5s-binned signed-volume autocorrelation across
EPG PASS windows is the strongest single-event predictor in the phase: rho=+0.315 (***).
Events where consecutive 5s bins show persistent directional flow during participation windows
produce substantially better backtest outcomes. This makes structural sense: the EPG gate
selects windows of high dollar-volume activity, and within those windows, events that show
coherent directional momentum generate better PnL than events with random buy/sell alternation.

**ofi_autocorr_10s:** rho=+0.201 (***). Significant but weaker than 5s — consistent with
information decay at longer horizons within the PASS window. The 5s measure is the primary.

**pass_window_ac_std:** Not significant (p=0.494). The consistency of directional character
across windows does not add incremental information beyond the mean autocorrelation level.

**Phase L features confirmed unchanged:** burstiness_fano (rho=-0.090, **) and sell_ratio_cv
(rho=-0.079, **) replicate exactly from Phase L — both carried forward unchanged.

**cvd_slope, cvd_div, burstiness_cv, spread_slope:** Remain non-significant. These features
were computed on a fixed [T_event, T+300s] warmup window, not conditioned on PASS state.

**Interpretation:** The result identifies a selection effect. The strategy's EPG gate picks
windows of sustained high dollar volume. Within those windows, events with persistent
directional 5s flow (high ofi_autocorr_5s) are the subset where the momentum hypothesis
holds — the order flow is truly directional, not just active. Events with low ofi_autocorr_5s
(oscillating flow) represent noise bursts rather than directional momentum.

---

## Escalation Check: LV2-5 Diagnostic

All 6 sample events in `00_pass_window_diagnostic.html` show:
- PASS fraction well within [0%, 95%] bounds
- Gate oscillates between PASS/FAIL/WARMUP across the session
- EPG reconstruction visually consistent with expected behavior

---

## Output Files

| Path | Description |
|------|-------------|
| `results/phase_l_v2/event_features_l_v2.parquet` | 1,088 event rows: v2 features + Phase L features + pnl target |
| `results/phase_l_v2/epg_pass_windows.parquet` | Per-event PASS window records (start, end, duration) |
| `results/phase_l_v2/correlation_summary.json` | Spearman rho, p-values, bootstrap CI per feature |
| `results/phase_l_v2/charts/00_pass_window_diagnostic.html` | Gate state + price overlay for 6 sample events |
| `results/phase_l_v2/charts/001_ofi_autocorr_5s_scatter.html` | 5s autocorr vs event PnL scatter |
| `results/phase_l_v2/charts/002_ofi_autocorr_10s_scatter.html` | 10s autocorr vs event PnL scatter |
| `results/phase_l_v2/charts/003_pass_window_ac_std_scatter.html` | Pass window AC std vs event PnL |
| `results/phase_l_v2/charts/004_cvd_slope_scatter.html` | CVD slope vs event PnL |
| `results/phase_l_v2/charts/05_feature_correlations_bar.html` | Correlation bar chart with 95% CI |
| `results/phase_l_v2/charts/10_ofi_autocorr_5s_candlestick.html` | Candlestick: top/median/bottom by PnL, EPG shading |
| `results/phase_l_v2/charts/11_ofi_autocorr_10s_candlestick.html` | Candlestick: 10s autocorr, EPG shading |
| `results/phase_l_v2/charts/12_pass_window_ac_std_candlestick.html` | Candlestick: AC std, EPG shading |
| `results/phase_l_v2/charts/13_cvd_slope_candlestick.html` | Candlestick: CVD slope, EPG shading |
| `results/phase_l_v2/charts/14_sell_ratio_cv_candlestick.html` | Candlestick: sell ratio CV, EPG shading |
| `results/phase_l_v2/charts/15_burstiness_cv_candlestick.html` | Candlestick: burstiness CV, EPG shading |
| `calibration/phase_l_v2_ofi_autocorr.py` | Phase L v2 calibration script |
