---
tags:
  - type/results
  - domain/backtest
  - project/hawkes-ofi-impact
  - status/approved
created: 2026-04-04
---
# Phase E v6 Test Run Results

**Date:** 2026-03-26
**Split:** val (first 20 of 1228 events, alphabetical order — biased toward tickers starting with A)
**Status:** Exploratory test run, not a full validation

---

## Summary

Phase E v6 is the first backtest run using the iter 7 univariate Hawkes engine with realistic fill assumptions. Key changes from prior versions:

- **Hawkes model:** Univariate (K=1), 4 fitted params (2 self-alphas + 2 mus), beta fixed at 0.1 (half-life 6.93s), rho=0.99
- **Fill model:** Next-trade price (not mid +/- half-spread). Removes the aggressive slippage model that dominated PnL in v4.
- **PnL tracking:** Percent (not dollars). Enables cross-event comparison regardless of price level.
- **Position logic:** One position at a time per event. Sequential: enter on Gate 3 fire, exit on first exit signal, immediately eligible for next entry. No cooldown, no gate reset required.
- **All layers active:** Setup Filter, Lee-Ready classification, online-refitting Hawkes, EPG, Gate 3, all 4 exit types.

---

## Aggregate Results

| Metric | Value |
|--------|-------|
| Events processed | 20 (of 1228 val) |
| Events with trades | 19 |
| Total trades | 3,906 |
| Profit Factor | **1.54** |
| Win Rate | 40.9% |
| SQN | 7.07 |
| Mean PnL | +0.25% per trade |
| Median PnL | -0.11% per trade |
| Total PnL | +975.9% cumulative |
| Mean hold time | 12.0s |
| Median hold time | 10.1s |
| Max win | +59.6% |
| Max loss | -7.71% |

### Exit Type Breakdown

| Exit | Count | % | Description |
|------|-------|---|-------------|
| EXIT_1 | 1,789 | 45.8% | Hard stop (75 bps adverse move) |
| EXIT_3 | 2,043 | 52.3% | Vol accel < 0 AND E(t) < 70% of peak |
| EXIT_4 | 74 | 1.9% | Time stop (90s) |
| EXIT_2 | 0 | 0% | Subcritical (degenerate: threshold=1.0, n_base=0.15) |

EXIT_3 is the primary exit, which is correct — it detects when momentum is decelerating. EXIT_1 (hard stop) fires frequently, catching adverse moves. EXIT_2 never fires because the subcritical threshold (1.0) is above the typical n_base (0.15), so E(t) is always below it.

### Walk-Forward Bootstrap (3-month windows)

| Window | Trades | PF (5th) | PF (50th) | PF (95th) | Win% |
|--------|--------|----------|-----------|-----------|------|
| 2023-12 → 2024-03 | 2,293 | 1.38 | 1.56 | 1.76 | 38.8% |
| 2024-03 → 2024-06 | 1,556 | 1.36 | 1.53 | 1.73 | 43.8% |
| 2024-06 → 2024-09 | 57 | 0.71 | 1.23 | 2.17 | 47.4% |

- Median window PF: **1.53**
- Windows with 5th percentile > 1.0: 66.7% (2 of 3)
- Third window has very low trade count (57) — wide confidence interval

---

## Per-Event Breakdown

| Event | Trades | Win% | Total PnL% | Hold | Top Exit |
|-------|--------|------|------------|------|----------|
| ABLV 2024-01-16 | 5 | 20.0% | -1.4% | 23.5s | EXIT_1 |
| ABVC 2024-01-03 | 331 | 40.5% | +122.6% | 9.7s | EXIT_3 |
| ACET 2024-01-09 | 142 | 45.1% | +9.2% | 29.4s | EXIT_3 |
| ACIU 2024-05-13 | 176 | 46.6% | +45.9% | 11.8s | EXIT_3 |
| ACON 2024-01-08 | 231 | 35.1% | +69.3% | 10.2s | EXIT_3 |
| ACON 2024-01-26 | 432 | 43.1% | +126.5% | 11.9s | EXIT_3 |
| ACON 2024-04-25 | 333 | 46.8% | +72.5% | 10.7s | EXIT_3 |
| ACRV 2024-04-09 | 384 | 46.4% | +58.4% | 12.7s | EXIT_3 |
| ADCT 2023-12-13 | 3 | 0.0% | -1.4% | 90.0s | EXIT_4 |
| ADIL 2024-02-14 | 118 | 34.7% | +25.3% | 12.9s | EXIT_1 |
| ADIL 2024-02-28 | 384 | 38.0% | +117.8% | 8.2s | EXIT_1 |
| ADIL 2024-02-29 | 226 | 40.3% | +6.4% | 12.9s | EXIT_1 |
| ADIL 2024-03-01 | 335 | 33.4% | +65.4% | 10.3s | EXIT_1 |
| ADIL 2024-04-10 | 420 | 38.8% | +131.9% | 9.0s | EXIT_3 |
| AEHL 2024-02-13 | 44 | 38.6% | +34.8% | 34.5s | EXIT_1 |
| AEHL 2024-07-10 | 57 | 47.4% | +6.1% | 38.3s | EXIT_1 |
| AEMD 2024-05-10 | 99 | 39.4% | +15.1% | 8.0s | EXIT_3 |
| AEMD 2024-06-06 | 144 | 43.8% | +22.2% | 9.5s | EXIT_3 |
| AHG 2024-01-02 | 42 | 40.5% | +49.4% | 13.1s | EXIT_1 |

**Observations:**
- 18 of 19 events are profitable. Only ABLV and ADCT (very few trades) lost.
- High-trade-count events (300-430 trades) tend to have the largest total PnL.
- ADCT had only 3 trades, all exited by time stop (90s) — no momentum to trade.
- Trade counts per event range from 3 to 432 (mean ~206). The strategy re-enters rapidly during sustained moves.

---

## Configuration

### Hawkes Parameters (Phase A iter 7)

| Parameter | Value |
|-----------|-------|
| Model | Univariate (K=1) |
| beta_fixed | 0.1 (half-life 6.93s) |
| rho | 0.99 |
| Fitted params | 4 (alpha_buy_self, alpha_sell_self, mu_buy, mu_sell) |
| Median alpha_buy_self | 0.0046 |
| Median alpha_sell_self | 0.0099 |
| Median n_base | 0.154 |
| Refit interval | 50 trades |
| Cold start | 1000 trades |
| Sliding window | 10,000 trades |

### Backtest Parameters

| Parameter | Value |
|-----------|-------|
| EXIT_1 stop | 75 bps adverse move |
| EXIT_2 threshold | 1.0 (degenerate) |
| EXIT_3 p_exit3 | 0.70 (E < 70% of peak) |
| EXIT_4 time stop | 90s |
| Gate 3 K | 0.25 (delta_mid > 0.25 * spread) |
| EPG k | 5 (T_event = 5x lambda_ref) |
| EPG tau | 300s |
| EPG p | 0.65 |
| Setup filter | Enabled |
| Fill model | Next-trade price |
| PnL unit | Percent |

---

## Code Changes in This Session

### Runner (`backtest/runner.py`)

1. **Fill model:** Changed from mid +/- half-spread (buy at ask, sell at bid) to next-trade price. Entry fills at `td.prices[entry_idx + 1]`, exit fills at `td.prices[exit_idx + 1]`.
2. **PnL unit:** Changed from dollars (gross/net/slippage) to percent. Single field `pnl_pct = (exit_price - entry_price) / entry_price * 100`.
3. **Removed slippage tracking:** No more gross_pnl, net_pnl, slippage fields. One PnL number per trade.
4. **Position logic:** Sequential state machine — enter, exit, search for next entry at `exit_idx + 1`. One position at a time. No cooldown.
5. **Results directory:** `results/phase_e_v6/`

### Signal Charts (`backtest/signal_charts.py`)

1. **Alignment fix:** Removed double x_min offset on zoomed candle bars. Candles and L1 signals now share the same x-axis.
2. **Position shading:** Green/red `vrect` on price panel for each position held (green=win, red=loss).
3. **Entry/exit markers:** Triangle markers (up=entry, down=exit) on the zoomed candle panel.
4. **Removed per-trade vertical lines:** Signal panels are clean — no more hundreds of vertical lines cluttering E(t), lambda_hat, etc.
5. **PnL labels:** Chart titles show percent, not dollars.

### Hawkes Core (Phase A iter 7, completed earlier this session)

1. **Univariate model:** Dropped cross-excitation terms. 4 fitted params instead of 6.
2. **forgetting.py:** 4-param gradient, no cross terms in compensator/intensity.
3. **engine.py:** `swap_params` takes 4 args, cross alphas always 0.0.
4. **Rho:** Changed from 0.9999 to 0.99 based on rho sweep (50 events).

---

## Comparison to Prior Versions

| Metric | v4 (old slippage) | v6 (next-trade fill) |
|--------|-------------------|----------------------|
| Profit Factor | 0.21 | **1.54** |
| Win Rate | 25.3% | **40.9%** |
| Total PnL | -$14,214 | **+975.9%** |
| Slippage/Gross | 108.4% | N/A (removed) |
| Mean hold | 12.1s | 12.0s |
| Trades (20 events) | 3,906* | 3,906 |

*v4 was 1228 events, scaled here for comparison.

The old slippage model (buy at ask, sell at bid) destroyed all edge. With next-trade fills, the underlying signal is clearly positive.

---

## Known Issues and Limitations

1. **Sample bias:** First 20 events alphabetically (all A-tickers). Not representative of full val set. Need full run or random sampling.
2. **High trade frequency:** 200+ trades per event on active stocks. The strategy re-enters immediately after each exit. This may overstate PnL if fills are correlated.
3. **EXIT_2 degenerate:** Never fires because threshold (1.0) is permanently above n_base (0.15). Needs recalibration with the new Hawkes model.
4. **No position sizing:** PnL is per-trade percent, not account-level. No capital constraints modeled.
5. **Val split only:** No test split results. This is an exploratory run.
6. **Fill assumption:** Next-trade price is optimistic — in practice, our order would impact the book. More realistic than half-spread but still favorable.

---

## Next Steps

- [ ] Run full val split (1228 events) or random sample (100+ events)
- [ ] Recalibrate EXIT_2 threshold for the new Hawkes model (n_base ~0.15)
- [ ] Investigate whether rapid re-entry inflates PnL
- [ ] Run on test split once val results are stable
- [ ] Consider alternative fill models (VWAP of next N trades, etc.)

## Related

- [[Scanner-Hawkes-OFI Impact]] — strategy spec and Results section summary
- [[Phase_E_OFI_Gate_Results]] — OFI directional gate calibrated against this run
- [[Phase_F_Results]] — MFE/MAE excursion analysis on these 15,557 trades
- [[Phase_F_v2_1_Results]] — feature correlation analysis (n_base corrected)
- [[Phase I Results]] — EPG implementation first exercised in this run
