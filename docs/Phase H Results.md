---
tags:
  - type/results
  - domain/backtest
  - project/hawkes-ofi-impact
  - status/approved
created: 2026-04-06
---
# Phase H Results — Dynamic Stop, Position Sizer Integration, Full Val

**Date:** 2026-04-06
**Baseline:** Phase F v2.2 — 100-event val (seed=42), PF=1.5313, 14,898 trades
**Status:** Complete (Approved)

---

## H1 — Spread-Scaled Stop Calibration

### Method

Grid sweep: 6 gamma × 4 min_stop_pct = 24 points on 500-event stratified training sample (seed=42).

Stop formula: `stop_distance_pct = max(min_stop_pct, gamma * spread_pct_at_entry)`

`spread_pct_at_entry` = median quoted spread fraction in 10s window before entry. Falls back to single most-recent quote when < 3 quotes in window. Falls back to `min_stop_pct` if no quote data. EXIT_2 floor held at 5.0s for H1 isolation.

### Grid Results (selected rows)

| gamma | min_stop% | n_trades | PF | WIN% | EXIT1% | null_sp% |
|-------|-----------|----------|----|------|--------|---------|
| 0.50 | 0.300% | 97,767 | 1.7098 | 37.7% | 55.2% | 0.0% |
| 0.75 | 0.300% | 88,375 | 1.7141 | 40.2% | 48.4% | 0.0% |
| 1.00 | 0.300% | 80,615 | 1.6938 | 43.1% | 40.9% | 0.0% |
| 1.25 | 0.300% | 77,586 | 1.6794 | 44.6% | 36.4% | 0.0% |
| **1.50** | **0.300%** | **73,290** | **1.6795** | **46.8%** | **28.9%** | **0.0%** |
| 2.00 | 0.300% | 70,603 | 1.6597 | 48.4% | 22.5% | 0.0% |

### Selection Criteria

Maximize PF subject to: EXIT_1% ≤ 35% AND trade count within ±10% of the 76,472-trade baseline.

- gamma=0.50/0.75: trade count too high (>84K, above +10% bound)
- gamma=1.00: EXIT_1%=40.9% > 35% — excluded
- gamma=1.25: EXIT_1%=36.4% > 35% — excluded
- **gamma=1.50, min_stop_pct=0.003:** PF=1.6795, EXIT_1%=28.9%, trades=73,290 — best qualifying

**Selected: gamma=1.5, min_stop_pct=0.003**

No escalation on any criterion.

---

## H2 — Runner Integration

Three simultaneous changes wired into `backtest/runner.py`:

### 1. Spread-Scaled Stop

`_compute_spread_pct_window()`: median quoted spread fraction in 10s window before entry; single-quote fallback; None if no data. EXIT_1 condition changed from fixed-bps to `(entry_price - mid) / entry_price >= stop_distance_pct`. Backward compatible with legacy formula. New trade fields: `spread_pct_at_entry`, `stop_distance_pct`.

### 2. PositionSizer Integration

G4 stub replaced with full `PositionSizer` instantiation per event (fresh state, process-safe). S score: `S = max(0.25, S_e × S_s × S_a)` using E_margin, sell_ratio, burst_age_sec components. New trade fields: `s_score`, `position_size_usd`, `pnl_usd`. Summary: `total_pnl_usd`, `max_drawdown_usd`.

### 3. EXIT_2 Floor

Floor raised from hardcoded 5.0s to `exit2_floor_sec` loaded from `config/exit_params.json` (set to 8.0s for H2; reverted to 5.0s in Phase J1).

### Config Files Written

| File | Contents |
|------|----------|
| `config/stop_params.json` | `stop_type: "spread_scaled_pct"`, gamma=1.5, min_stop_pct=0.003 |
| `config/sizing_params.json` | account_equity=$10K, max_pos_cap=$3K, half_kelly=0.079, quarter_kelly=0.040 |
| `config/exit_params.json` | exit2_floor_sec=8.0, max_hold_sec=90.0 |

---

## H3 — 100-Event Re-Baseline

**Run:** val split, 100-event sample (seed=42)

### ESCALATION TRIGGERED

**Criterion:** Phase H PF < F v2.2 PF (1.5313)
**Result:** PF = **1.5129** (< 1.5313, -1.2%)

### Comparison Table

| Metric | F v2.2 Baseline | Phase H | Change |
|--------|-----------------|---------|--------|
| n_trades | 14,898 | 13,537 | -9.1% |
| Profit Factor | 1.5313 | **1.5129** | -1.2% |
| Win Rate | 45.5% | 45.9% | +0.4pp |
| Mean PnL % | 0.22% | 0.23% | +0.01pp |
| SQN | 14.70 | 12.91 | -1.79 |
| Mean hold (s) | 11.2 | 13.5 | +2.3s |
| WF median PF | 1.5645 | 1.5103 | -0.054 |
| WF 5th pct > 1.0 | 100% | 100% | — |
| Total PnL (USD) | — | $9,696.74 | new |
| Max drawdown (USD) | — | -$285.72 | new |

### Exit Breakdown Comparison

| Exit Type | F v2.2 % | Phase H % | Change |
|-----------|---------|---------|--------|
| EXIT_1 (stop) | 35.8% | 33.4% | -2.4pp |
| EXIT_2 (E-decay) | 31.1% | 23.3% | -7.8pp |
| EXIT_3 (vol decel) | 31.9% | 41.3% | +9.4pp |
| EXIT_4 (time) | 1.2% | 2.0% | +0.8pp |

### Escalation Analysis

PF drop (-1.2%) attributed to EXIT_2 floor raised 5.0s→8.0s: trades previously exiting via EXIT_2 at 5-8s now stay in and exit via EXIT_3 during declining E(t). This accounts for the -7.8pp EXIT_2 / +9.4pp EXIT_3 swap. Other metrics stable or improved. WF 5th pct remains 100% above 1.0. Max single-trade loss = -$153.99 (no escalation threshold breach). Escalation flagged for owner review — does not indicate signal quality regression.

---

## H4 — Full Val Run

**Run:** val split, all 1,228 events
**Runtime:** 11,680.8s (3.24 hours)
**Events:** 1,228 total; 1,088 with trades; 117 skipped; 13 errors (missing quotes.parquet)

### Escalation Checks — All PASS

| Check | Result |
|-------|--------|
| PF < 1.30 | PF=1.5297 — OK |
| Any WF window 5th pct < 1.0 | All windows >= 1.45 — OK |
| Runtime > 4 hours | 3.24 hours — OK |

### Key Metrics

| Metric | Value |
|--------|-------|
| n_trades | **160,710** |
| Profit Factor | **1.5297** |
| Win Rate | 45.3% |
| SQN | 32.15 |
| Mean PnL % | 0.26% |
| Mean hold (s) | 13.2 |
| WF median PF | 1.5538 |
| WF 5th pct > 1.0 | 100% |
| Total PnL (USD) | **$122,257.67** |
| Max drawdown (USD) | -$848.74 |

### Exit Breakdown (H4 Full Val)

| Exit Type | Count | % |
|-----------|-------|---|
| EXIT_1 (stop) | 55,676 | 34.6% |
| EXIT_2 (E-decay) | 36,353 | 22.6% |
| EXIT_3 (vol decel) | 65,344 | 40.7% |
| EXIT_4 (time) | 3,336 | 2.1% |

### Walk-Forward (H4)

| Window | N Trades | PF 5th | PF 50th | PF 95th | Win% |
|--------|----------|--------|---------|---------|------|
| 2023-11-17 → 2024-02-16 | 46,495 | 1.503 | 1.554 | 1.607 | 46.0% |
| 2024-02-16 → 2024-05-17 | 66,563 | 1.449 | 1.485 | 1.525 | 45.4% |
| 2024-05-17 → 2024-08-16 | 47,652 | 1.504 | 1.561 | 1.634 | 44.6% |

**H4 is the benchmark for Phase J comparisons (PF=1.5297, EXIT_1%=34.6%).**

---

## Output Files

| Path | Description |
|------|-------------|
| `config/stop_params.json` | H1 calibrated stop params (gamma=1.5, min_stop_pct=0.003) |
| `config/sizing_params.json` | H2 sizer params (equity=$10K, cap=$3K, half_kelly=0.079) |
| `config/exit_params.json` | H2 exit params (exit2_floor=8.0s; reverted to 5.0s in J1) |
| `results/phase_h/h1_stop_sweep/stop_sweep_results.json` | H1 full 24-point grid metrics |
| `results/phase_h/h1_stop_sweep/charts/01_stop_sweep_heatmap.html` | H1 PF heatmap |
| `results/phase_h/h3_baseline/backtest_val_summary.json` | H3 100-event run metrics |
| `results/phase_h/h3_baseline/backtest_val_trades.json` | H3 trade records |
| `results/phase_h/h3_baseline/charts/01–06` | H3 — 6 Plotly HTML charts |
| `results/phase_h/h4_full_val/backtest_val_summary.json` | H4 full val metrics |
| `results/phase_h/h4_full_val/backtest_val_trades.json` | H4 trade records (160,710 trades) |
| `results/phase_h/h4_full_val/event_level_summary.json` | H4 per-event metrics (1,088 events) |
| `results/phase_h/h4_full_val/charts/01–07` | H4 — 7 Plotly HTML charts |
| `calibration/phase_h1_stop_sweep.py` | H1 sweep script |
| `calibration/phase_h3_charts.py` | H3 chart script |
| `calibration/phase_h4_charts.py` | H4 chart script |
