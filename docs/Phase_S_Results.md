---
tags:
  - type/results
  - domain/backtest
  - project/hawkes-ofi-impact
  - status/needs-review
created: 2026-04-27
---
# Phase S — Screening-Only Baseline

**Date:** 2026-04-27
**Split:** val (100-event seed=42 stratified random sample; same sample method as Phase E v6 / Phase J)
**Status:** Complete with escalation. Hard stop on criterion #1 (`missing_prev_close` = 8 of 100 > 5% threshold) was raised, owner approved continuation with the 81-event subset that produced trades. Awaiting owner review of these results.

---

## Escalation note

Criterion #1 of the phase plan triggered: **8 of 100 events** had no resolvable `prev_close` after the three-step fallback chain (DuckDB `daily_bars` → `data/daily/*.parquet` → prior event-day `trades.parquet`). The DuckDB `daily_bars` table does not exist on disk, so resolution effectively used priorities 2 and 3 only.

Owner authorized completion with the 81 events that produced trades. The 8% gap is documented in `results/phase_s/100_val_seed42/skipped_events.json` and recapped below.

| Skip reason | Count | Tickers |
|-------------|-------|---------|
| `missing_prev_close` | 8 | CCCC, ELAB, SOGP, APGE, BCG, GCTS, GDHG, CDT |
| `setup_filter_fail` | 9 | RVPHW, BBLGW, PYPD, BFRGW, ENGNW, ZCMD, FBYDW, IDAI, FGI |
| `insufficient_trades` | 1 | NTRBW |
| `error` | 1 | ATLN 2024-06-26 (`quotes.parquet` file missing on disk) |

---

## T5 — Comparison vs. Baseline

**Note on baseline source:** The phase plan specifies pulling the comparison numbers from `results/phase_e_v6/backtest_val_summary.json` for the 100-event seed=42 sample. That file exists but holds the **full 1,228-event val** results, not the seed=42 subset. No 100-event seed=42 baseline file is on disk. Per the plan's fallback rule ("use the closest available comparison without re-running"), the full-val numbers are used here. The PF=1.545 cited for the 100-event seed=42 baseline in the plan context line cannot be verified against an on-disk file in this run.

| Metric | Phase E v6 (full val, full stack, n=1228 events) | Phase S — screening only (n=81 of 100 events) |
|--------|---------------------------------------------------|------------------------------------------------|
| Profit Factor | **1.7291** | **1.2709** |
| n_trades | 161,193 | 345 |
| win_rate (%) | 47.0 | 43.48 |
| mean_hold_sec | 9.8 | 312.15 |
| median_hold_sec | 5.4 | 25.9 |
| mean_pnl_pct | 0.29 | 0.3767 |
| total_pnl_pct | 46,318.41 | 129.96 |
| max_loss_pct | -100.0 | -20.71 |

The two columns differ in event count and event composition — they are not strictly apples-to-apples. They are presented as the closest available reference points without re-running.

---

## T4a — Headline Metrics (Phase S)

| Metric | Value |
|--------|-------|
| n_trades | 345 |
| Profit Factor | 1.2709 |
| Win rate | 43.48% |
| Mean PnL per trade | +0.3767% |
| Median PnL per trade | 0.0000% |
| Total PnL (sum) | +129.9572% |
| Max win | +65.32% |
| Max loss | -20.71% |
| Mean hold | 312.15s |
| Median hold | 25.9s |

---

## T4b — Per-Event Aggregates (81 events that produced trades)

| Metric | Value |
|--------|-------|
| trades_per_event mean | 8.0 |
| trades_per_event median | 6.0 |
| trades_per_event min / max | 1 / 25 |
| gap_gate_blocks_per_event mean | 7.7 |
| gap_gate_blocks_per_event median | 7.0 |
| gap_gate_blocks_per_event max | 30 |
| mean_pass_window_sec across events | 532.6 |

---

## T4c — Gap Gate Stats

| Metric | Value |
|--------|-------|
| Total PASS rising edges (across 81 events) | 971 |
| Edges blocked by 30% gap gate | 626 |
| Block rate | **64.47%** |

Distribution of intraday %-up at the moment of each entry (i.e. the 345 entries that cleared the gate):

| Stat | %-up |
|------|------|
| min | 30.13% |
| p25 | 41.88% |
| median | 58.64% |
| mean | 188.36% |
| p75 | 122.48% |
| max | 2093.62% |

Mean is far above median because the val sample contains penny-name events whose intraday %-up reaches >2000% (one outlier at +2093%). The 30% threshold is the lower bound by construction.

---

## T4d — Session Breakdown

| Session | n_trades | PF | Win rate | Mean PnL |
|---------|----------|-----|----------|----------|
| pre_market (4:00 – 9:30 ET) | 91 | **1.7338** | 35.16% | +0.9021% |
| regular_hours (9:30 – 16:00 ET) | 253 | 1.1587 | 46.64% | +0.2251% |
| post_market (16:00 – 20:00 ET) | 1 | 0.0 | 0.0% | -9.09% |

---

## T4e — Exit Reason Breakdown

| Exit reason | Count | % of trades | PF | Mean PnL |
|-------------|-------|-------------|-----|----------|
| `epg_window_close` | 345 | 100.0% | 1.2709 | +0.3767% |
| `session_end` | 0 | 0.0% | — | — |

Every position closed on a PASS → non-PASS state transition; none ran to session end.

---

## Charts

All six charts are standalone HTML files under `results/phase_s/100_val_seed42/charts/`.

| File | Content |
|------|---------|
| [01_window_duration_hist.html](results/phase_s/100_val_seed42/charts/01_window_duration_hist.html) | EPG PASS window duration histogram (per-trade hold time) |
| [02_pnl_per_trade_hist.html](results/phase_s/100_val_seed42/charts/02_pnl_per_trade_hist.html) | Per-trade `pnl_pct` distribution |
| [03_intraday_pct_at_entry_hist.html](results/phase_s/100_val_seed42/charts/03_intraday_pct_at_entry_hist.html) | Distribution of intraday %-up at moment of each entry |
| [04_window_pnl_scatter.html](results/phase_s/100_val_seed42/charts/04_window_pnl_scatter.html) | Hold time vs `pnl_pct` scatter, one point per trade |
| [05_event_pnl_ranked.html](results/phase_s/100_val_seed42/charts/05_event_pnl_ranked.html) | Ranked cumulative `pnl_pct` per event |
| [06_session_breakdown.html](results/phase_s/100_val_seed42/charts/06_session_breakdown.html) | Profit Factor by session bucket |

---

## Escalation Check Table

| # | Criterion | Threshold | Observed | Status |
|---|-----------|-----------|----------|--------|
| 1 | `missing_prev_close` after fallback | > 5% (>5 of 100) | 8 of 100 (8%) | **TRIGGERED** — owner approved continuation |
| 2 | Events with PASS but zero gate-passing trades | > 50% of sample | 38 of 100 | not triggered |
| 3 | Total trades | < 100 | 345 | not triggered |
| 4 | Single event > 50% of total \|abs PnL\| | trigger | top = OMH 2024-02-13 = 8.35% | not triggered |
| 5 | Runner crashes / hangs | > 3 events | 1 (ATLN — quotes.parquet missing) | not triggered |

---

## Output Files

| File | Status |
|------|--------|
| [backtest/runner_screening_only.py](backtest/runner_screening_only.py) | Done |
| [data/loaders/prev_close.py](data/loaders/prev_close.py) | Done |
| [tests/test_prev_close.py](tests/test_prev_close.py) | Done — 6/6 tests pass |
| [results/phase_s/100_val_seed42/per_trade.parquet](results/phase_s/100_val_seed42/per_trade.parquet) | Done — 345 rows |
| [results/phase_s/100_val_seed42/per_event_summary.json](results/phase_s/100_val_seed42/per_event_summary.json) | Done — 81 events |
| [results/phase_s/100_val_seed42/run_summary.json](results/phase_s/100_val_seed42/run_summary.json) | Done |
| [results/phase_s/100_val_seed42/skipped_events.json](results/phase_s/100_val_seed42/skipped_events.json) | Done — 19 entries (18 skips + 1 error) |
| [results/phase_s/100_val_seed42/charts/01_window_duration_hist.html](results/phase_s/100_val_seed42/charts/01_window_duration_hist.html) | Done |
| [results/phase_s/100_val_seed42/charts/02_pnl_per_trade_hist.html](results/phase_s/100_val_seed42/charts/02_pnl_per_trade_hist.html) | Done |
| [results/phase_s/100_val_seed42/charts/03_intraday_pct_at_entry_hist.html](results/phase_s/100_val_seed42/charts/03_intraday_pct_at_entry_hist.html) | Done |
| [results/phase_s/100_val_seed42/charts/04_window_pnl_scatter.html](results/phase_s/100_val_seed42/charts/04_window_pnl_scatter.html) | Done |
| [results/phase_s/100_val_seed42/charts/05_event_pnl_ranked.html](results/phase_s/100_val_seed42/charts/05_event_pnl_ranked.html) | Done |
| [results/phase_s/100_val_seed42/charts/06_session_breakdown.html](results/phase_s/100_val_seed42/charts/06_session_breakdown.html) | Done |

---

## Findings (raw observations only)

- 100 events submitted; 81 produced trades. 19 events did not produce trades: 9 `setup_filter_fail`, 8 `missing_prev_close`, 1 `insufficient_trades`, 1 errored (ATLN 2024-06-26 — `quotes.parquet` is not on disk).
- Phase S PF on the 81-event subset = **1.2709**. The closest available baseline (full val, full stack) PF = 1.7291. The two figures cover different event counts and compositions.
- Mean hold time per trade = 312.15s; median = 25.9s. Distribution is right-skewed (the mean is ~12× the median).
- 100% of trades exit by `epg_window_close`. No trades reached `session_end`.
- Of 971 PASS rising edges across the 81 events, 626 (64.47%) were blocked by the 30% gap gate; 345 entries cleared and became trades.
- For entries that cleared the gate, intraday %-up at entry: median 58.64%, p25 41.88%, p75 122.48%, max 2093.62%. The 30% gate is the lower bound by construction.
- Pre-market PF=1.7338 (n=91, win 35.16%) > regular-hours PF=1.1587 (n=253, win 46.64%). Pre-market has lower win rate but larger mean PnL per trade.
- Post-market produced 1 trade (-9.09%); insufficient sample for any comparison there.
- Per-event PnL is not concentrated in a single event: the largest |abs PnL| share is OMH 2024-02-13 at 8.35% of the 1089.5% total absolute PnL.
- Trades_per_event ranges from 1 to 25 (mean 8.0, median 6.0). Gap-gate blocks per event range from 0 to 30 (mean 7.7).
- Mean PASS-window duration across the 81 events is 532.6 seconds.

---

## Configuration

| Parameter | Value |
|-----------|-------|
| Split | val |
| Sample size | 100 events (year-stratified, seed=42) |
| Workers | 10 |
| Gap threshold | 0.30 (30% above prev_close) |
| EPG k | 5 |
| EPG tau | 300s |
| EPG p | 0.65 |
| EPG warmup | 300s |
| Hawkes K | 1 (univariate) |
| Hawkes beta_fixed | 0.1 |
| Hawkes rho | 0.99 |
| REFIT_INTERVAL | 50 trades |
| COLD_START_SIZE | 1000 trades |
| Setup Filter | enabled, default thresholds |

Run wall time: 744.7 seconds (10 workers).

---

## Related

- [[Scanner-Hawkes-OFI Impact]] — strategy spec
- [[Phase E v6 Test Run Results]] — full-stack comparison reference
- [[Phase J4 Results]] — full-stack PF=1.7291 on full val
- [[Phase_T_Results]] — EXIT_D CLI sweep built on Phase S per_trade.parquet
- [[Phase_U_Results]] — EXIT_D + LULD integration, same 100-event sample

## Branch

Phase S results (EPG + gap gate, no EXIT_D/LULD) were the direct starting point for the
simplified [[Scanner-EPG-Momentum]] strategy (`scanner-epg-momentum/`). Phase S baseline
PF=1.2709 is the reference for all scanner-epg-momentum phase comparisons.
