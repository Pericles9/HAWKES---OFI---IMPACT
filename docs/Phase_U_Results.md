---
tags:
  - type/results
  - domain/backtest
  - project/hawkes-ofi-impact
  - status/needs-review
created: 2026-05-01
---
# Phase U — EXIT_D + LULD Integration Backtest

**Date:** 2026-05-01
**Status:** Complete. Awaiting owner review before production integration.

---

## Overview

Phase U integrates three changes into the screening-only runner:

1. **Gap gate fix** — Replace hard block on non-met gap with queued wait-and-enter. Sets `gap_gate_queued=True` on rising PASS edge if gap < 30%; re-checks each subsequent PASS tick; enters on first tick where gap is met; discards if window closes.
2. **EXIT_D** — Timer-based intensity imbalance exit. `I(t) = λ_sell/(λ_buy+λ_sell)`. If `I(entry) > theta` → disabled for this trade. Otherwise: start timer when `I(t) > theta`, reset when `≤ theta`, fire when elapsed ≥ `tau_min_sec`. Fill at next tick. Exit reason `"exit_d"`.
3. **LULD proximity exit** — Uses `LuldProximityExit` from `core/exits/luld_proximity.py`. One instance per event. Pre-computed across all N ticks before the main loop. Fires when price within 2% of lower Tier 2 LULD band (RTH only). Fill at next tick. Exit reason `"luld_proximity"`.

Exit priority per tick: EXIT_D → LULD → EPG window close.

Config (`config/phase_u.json`): theta=0.75, tau_min_sec=8.0, proximity_pct_threshold=2.0, gap_gate threshold=0.30.

---

## T6 — Smoke Test: ANGH 2023-11-21

| Metric | Value |
|--------|-------|
| n_trades | 19 (Phase S: 17, +11.8%) |
| profit_factor | 1.5271 |
| win_rate | 57.89% |
| exit_d fires | 6 (31.6%) |
| luld_proximity fires | 0 (ANGH is pre-market only; LULD inactive) |
| epg_window_close | 13 (68.4%) |
| gap_gate_queued_entries | 2 |

All T6 escalation checks passed. Runner did not crash; EXIT_D fired; trade count within ±30% of Phase S.

---

## T7 — Full 100-Event Val Run (seed=42)

**Run config:** 100 events, seed=42, year-stratified. 81 events with trades, 18 skipped, 1 error (ATLN 2024-06-26: missing quotes file). 19 zero-trade events < 25 threshold → no escalation.

**Runtime:** 1706.6s (~28.4 minutes)

---

## T8 — Headline Metrics

### Primary Results

| Metric | Value |
|--------|-------|
| n_trades | 385 |
| profit_factor | **1.0962** |
| win_rate | 43.12% |
| mean_pnl_pct | +0.133% |
| median_pnl_pct | 0.000% |
| total_pnl_pct | +51.11% |
| max_win_pct | +32.68% |
| max_loss_pct | −23.28% |
| mean_hold_sec | 151.1s |
| median_hold_sec | 28.5s |

### Exit Reason Breakdown

| Exit reason | n | % trades | PF | mean PnL% |
|-------------|---|----------|-----|-----------|
| exit_d | 113 | 29.35% | 1.7885 | +1.666% |
| epg_window_close | 256 | 66.49% | 0.7881 | −0.163% |
| luld_proximity | 16 | 4.16% | 0.0059 | −5.972% |

**EXIT_D analysis (113 trades):**
- vs natural exit: mean delta = +0.23% (EXIT_D slightly better than natural exit)
- Improved 55.8% of trades vs natural exit; worsened 41.6%
- Natural exit for EXIT_D trades: 95 would have been epg_window_close, 18 would have been luld_proximity

### Gap Gate Stats

| Metric | Phase S | Phase U | Delta |
|--------|---------|---------|-------|
| pass_edges_total | 971 | 971 | 0 |
| blocked_by_gap | 626 | 586 | −40 |
| block_pct | 64.47% | 60.35% | −4.12% |
| queued_entries | 0 | 40 | +40 |
| mean intraday% at entry | — | 172.14% | — |
| median intraday% at entry | — | 53.61% | — |

### Session Breakdown

| Session | n | PF | win% | mean PnL% |
|---------|---|-----|------|-----------|
| pre_market | 104 | 0.9033 | 34.62% | −0.151% |
| regular_hours | 280 | 1.1566 | 46.07% | +0.206% |
| post_market | 1 | ∞ | 100% | +9.09% |

### Risk Metrics

| Metric | Value |
|--------|-------|
| max single-event loss | −29.06% |
| top-3 events contribution | +104.42% of +51.11% total (204%) |
| pseudo-Sharpe (daily) | 1.459 |
| max drawdown (cumulative) | −77.71% |
| win/loss ratio | +582.31% / −531.20% |

---

## T9 — Phase S vs Phase U Comparison

| Metric | Phase S | Phase U | Delta |
|--------|---------|---------|-------|
| n_trades | 345 | 385 | +40 |
| **profit_factor** | **1.2709** | **1.0962** | **−0.1747** |
| win_rate | 43.48% | 43.12% | −0.36% |
| mean_pnl_pct | +0.377% | +0.133% | −0.244% |
| total_pnl_pct | +129.96% | +51.11% | −78.85% |
| mean_hold_sec | 312.2s | 151.1s | −161.1s |
| median_hold_sec | 25.9s | 28.5s | +2.6s |
| gap_gate blocked | 64.47% | 60.35% | −4.12% |
| queued_entries | 0 | 40 | +40 |
| pre_market PF | 1.7338 | 0.9033 | −0.8305 |
| regular_hours PF | 1.1587 | 1.1566 | −0.0021 |

**Key observations:**

1. **PF regressed vs Phase S** (1.27→1.10). Phase U introduces more trades (+40 from queued entries) but at lower quality overall.
2. **EXIT_D is the strongest exit type** (PF=1.79, mean +1.67%). EXIT_D correctly fires on genuine dump conditions. It improves 55.8% of intercepted trades vs their natural exit.
3. **LULD is destructive on this sample**: 16 fires, PF≈0, mean −5.97%. All 16 are RTH trades. These are trades already deep in losses when the stock approaches a halt band. LULD prevents catastrophic losses (the stock did not recover in these cases) but these exits are expensive.
4. **EPG window close quality dropped** (PF 1.27→0.79): EXIT_D cherry-picks the best subset of what would have been EPG exits. The remaining EPG trades are the lower-quality ones. This is the expected selection effect of adding a quality filter.
5. **Pre-market degraded severely** (PF 1.73→0.90): Pre-market accounts for 104 of 385 trades. EXIT_D fires on pre-market too (LULD is RTH-only). The pre-market degradation may indicate EXIT_D fires prematurely on pre-market events with high sell pressure that recovers (pre-market has lower liquidity and wider spreads, making intensity signals noisier).
6. **Regular hours stable** (PF 1.1587→1.1566): The core RTH performance is unchanged. LULD fires are costly but small in number.
7. **Hold time halved** (312s→151s): EXIT_D and LULD both shorten hold times. The shorter median hold (28.5s vs 25.9s) is within noise; mean drop is from EXIT_D cutting long-duration trades.

---

## T10 — EXIT_D Sensitivity Sweep (7θ × 7τ = 49 combos)

**Runtime:** Cache generation 940.8s (81 events, 0 errors). Combo simulation 122.8s (49 combos). No escalation triggers.

**Method:** Per-event Hawkes+EPG replay caches loaded from `results/phase_u/replay_caches/`. EXIT_D re-simulated for each combo using `natural_exit_idx` from per_trade.parquet as backstop. Total trade count fixed at 385 across all combos.

### Full 7×7 Grid (PF)

| theta \ tau | 4s | 6s | 8s | 10s | 12s | 16s | 20s |
|-------------|----|----|----|----|-----|-----|-----|
| **0.65** | **1.3848** | 1.1684 | 1.1107 | 1.1595 | 1.1733 | 1.1265 | 0.9729 |
| **0.70** | 1.1515 | 1.1631 | 1.1650 | 1.0466 | 1.0180 | 0.9378 | 0.9062 |
| **0.75** | 1.0651 | 1.0971 | *1.0962* | 0.9876 | 0.9903 | 0.9973 | 1.0132 |
| **0.80** | 0.9871 | 1.0928 | 1.0551 | 1.0189 | 0.9792 | 1.0451 | 1.0038 |
| **0.85** | 1.0351 | 1.0248 | 1.0263 | 0.9278 | 0.9890 | 0.9688 | 0.9378 |
| **0.90** | 1.0183 | 1.0080 | 0.9920 | 0.9655 | 1.0061 | 1.0345 | 1.0291 |
| **0.95** | 1.0772 | 1.0497 | 1.0544 | 1.0458 | 1.0393 | 1.0389 | 1.0392 |

*Italicised = Phase U default (theta=0.75, tau=8s). Bold = top PF.*

### EXIT_D Fire Count (n_exit_d)

| theta \ tau | 4s | 6s | 8s | 10s | 12s | 16s | 20s |
|-------------|----|----|----|----|-----|-----|-----|
| **0.65** | **134** | 128 | 123 | 117 | 111 | 94 | 86 |
| **0.70** | 134 | 132 | 124 | 118 | 105 | 80 | 68 |
| **0.75** | 131 | 122 | *113* | 99 | 84 | 66 | 51 |
| **0.80** | 108 | 94 | 83 | 74 | 60 | 39 | 26 |
| **0.85** | 86 | 67 | 56 | 44 | 39 | 25 | 16 |
| **0.90** | 43 | 36 | 26 | 21 | 13 | 3 | 2 |
| **0.95** | 14 | 9 | 7 | 5 | 1 | 1 | 1 |

### Top 10 Combos by PF

| Rank | theta | tau_min | PF | win% | n_exit_d |
|------|-------|---------|----|------|----------|
| 1 | 0.65 | 4.0s | **1.3848** | 45.71% | 134 |
| 2 | 0.65 | 12.0s | 1.1733 | 44.16% | 111 |
| 3 | 0.65 | 6.0s | 1.1684 | 44.68% | 128 |
| 4 | 0.70 | 8.0s | 1.1650 | 43.38% | 124 |
| 5 | 0.70 | 6.0s | 1.1631 | 44.42% | 132 |
| 6 | 0.65 | 10.0s | 1.1595 | 44.68% | 117 |
| 7 | 0.70 | 4.0s | 1.1515 | 45.45% | 134 |
| 8 | 0.65 | 16.0s | 1.1265 | 43.90% | 94 |
| 9 | 0.65 | 8.0s | 1.1107 | 44.42% | 123 |
| 10 | 0.75 | 6.0s | 1.0971 | 42.34% | 122 |

### T10 Key Observations

1. **Best combo (theta=0.65, tau=4s) PF=1.3848 exceeds Phase S baseline (1.2709).** This is the only combo in the 49-sweep that outperforms the Phase S baseline.
2. **Lower theta dominates top 10.** All top 9 combos use theta≤0.70. The Phase U default (theta=0.75) first appears at rank 10 (tau=6s).
3. **tau direction is non-monotone.** At theta=0.65: PF peaks at tau=4s (1.3848), dips at tau=8s (1.1107), recovers at tau=12s (1.1733). No clean tau tuning signal.
4. **Phase U default (theta=0.75, tau=8s) confirmed at PF=1.0962** — matches T8 headline exactly. Validates the sweep architecture.
5. **High-theta combos (≥0.85) fire rarely** (1–86 times) and cluster near PF≈1.0. No information gain at these thresholds.
6. **No in-sample overfitting guard.** This sweep re-uses the same 100-event val sample as T7/T8. Best combo may not generalise. Owner decision required before adopting theta=0.65 as production default.

---

## T11 — Charts

Charts written to `results/phase_u/100_val_seed42/charts/`:

| Chart | File | Status |
|-------|------|--------|
| PnL distribution by exit reason | chart_01_pnl_distribution.html | Done |
| Cumulative PnL over time | chart_02_cumulative_pnl.html | Done |
| Hold time distribution | chart_03_hold_time_distribution.html | Done |
| Session bucket breakdown | chart_04_session_breakdown.html | Done |
| Gap gate analysis | chart_05_gap_gate_analysis.html | Done |
| Exit reason breakdown | chart_06_exit_reason_breakdown.html | Done |
| EXIT_D sensitivity heatmap | chart_07_sensitivity_heatmap.html | Done |

---

## T12 — Per-Event Charts

Per-event charts with EXIT_D (◆ orange) + LULD (✕ purple) + entry (▲ green) + EPG close (▽ blue) markers written to `results/phase_u/100_val_seed42/event_charts/`.

**Result:** 51 charts written, 30 skipped (events with no matching trades in per_trade.parquet or missing replay cache).

Script: `backtest/charts_phase_u_events.py`

---

## Architecture Notes

### New Files

| File | Purpose |
|------|---------|
| `backtest/runner_screening_only.py` | Main runner (Phase U rewrite) |
| `backtest/run_phase_u_sensitivity.py` | T10 EXIT_D sensitivity sweep |
| `backtest/charts_phase_u.py` | T11 aggregate charts |
| `backtest/charts_phase_u_events.py` | T12 per-event charts |
| `config/phase_u.json` | Phase U config (theta, tau_min, LULD, gap gate) |

### LULD Pre-computation Design

`LuldProximityExit` is stateful (internal deque). To avoid double-processing, the runner pre-computes `luld_states[]` in a single pass (Stage 5) before the main entry/exit loop. Both the main loop and `_find_natural_exit()` query this array without re-entering the stateful object.

### `_find_natural_exit()` Helper

When EXIT_D fires, `_find_natural_exit(i, N, td, luld_states, epg_states)` scans forward to find the first LULD or EPG close exit that would have occurred without EXIT_D. Stored in `natural_exit_*` fields per trade (needed for T10 sweep without re-running Hawkes).

### T10 Sweep Architecture

49 combos re-simulate EXIT_D using intensity arrays from replay caches generated by `tools/exit_d_tuning/replay.py`. The sweep uses `natural_exit_idx` as the exit bound (per `natural_exit_*` fields in per_trade.parquet). This avoids re-running Hawkes 49 times.

---

## Integration Gate — PENDING OWNER REVIEW

These results require owner review before any production changes. Current outstanding questions for owner decision:

1. **LULD threshold calibration**: 16 LULD fires at mean −5.97% dragged PF from 1.27 to below 1.10. Should `proximity_pct_threshold` be tightened (e.g. 1.0%)? Or is LULD providing genuine risk protection that isn't captured in per-trade PnL?
2. **EXIT_D pre-market gate**: Pre-market PF dropped from 1.73 to 0.90. Should EXIT_D be gated to RTH only (matching LULD), or applied with different params in pre-market?
3. **Queued entry quality**: 40 queued entries at lower quality than immediate entries. Should queued entries use a stricter gap threshold or additional entry filter?
4. **Overall PF regression**: Phase U PF (1.10) < Phase S PF (1.27). The individual EXIT_D fires are positive but the combined system regresses. Before extending to test split, multi-event sweep with different params (from T10) may identify a better calibration.

---

## Output Files

| File | Description |
|------|-------------|
| `results/phase_u/100_val_seed42/per_trade.parquet` | 385 trades with natural_exit_* fields |
| `results/phase_u/100_val_seed42/run_summary.json` | Headline metrics |
| `results/phase_u/100_val_seed42/per_event_summary.json` | Per-event aggregates |
| `results/phase_u/100_val_seed42/skipped_events.json` | 19 skipped/errored events |
| `results/phase_u/100_val_seed42/charts/chart_01-06.html` | T11 aggregate charts (6/7) |
| `results/phase_u/100_val_seed42/event_charts/{TICKER}_{DATE}.html` | T12 per-event charts (51 of 81 events) |
| `results/phase_u/replay_caches/{TICKER}_{DATE}_replay.parquet` | Hawkes intensity caches |
| `results/phase_u/sensitivity/grid_summary.json` | T10 sweep results |

---

## Related

- [[Scanner-Hawkes-OFI Impact]] — Phase U spec, EXIT_D + LULD integration
- [[Phase_S_Results]] — Baseline: PF=1.2709, 345 trades, 100% epg_window_close exits
- [[Phase_T_Results]] — Phase T: LuldProximityExit module + EXIT_D CLI sweep (ANGH single-event)

## Branch

Phase U was the immediate predecessor of the simplified [[Scanner-EPG-Momentum]] strategy
(`scanner-epg-momentum/`). The T10 best combo (theta=0.65, tau=4s, PF=1.3848) from this
phase became the default EXIT_D config in scanner-epg-momentum. The open questions from
Phase U integration gate are now tracked as independent research questions in that project.
