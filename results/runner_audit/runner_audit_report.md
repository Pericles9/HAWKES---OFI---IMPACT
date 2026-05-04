---
tags:
  - type/results
  - domain/backtest
  - project/hawkes-ofi-impact
  - status/complete
created: 2026-04-04
---
# Runner Audit Report — Online Refitting Verification

**Date:** 2026-03-31
**Trigger:** Phase F v2 found `n_base_at_entry = 0.145` constant across all 15,557 trades.

---

## Audit Findings

### Finding 1: `n_base_at_entry` computed from static config, not refitted params — BUG

**Location:** `backtest/runner.py`, `_process_event()`, lines 490-491 (pre-fix)

```python
_beta = fp.get("beta", BETA_FIXED)
n_base = (fp["alpha_buy_self"] + fp["alpha_sell_self"]) / _beta if _beta > 0 else float("nan")
```

**What was wrong:** `n_base` was computed from `fp`, the initial Hawkes params dict loaded from config. For val-split events, `fp` is always `hawkes_median` from `config/hawkes_params.json` (the global median) because `per_event_params` only contains 50 training events from 2020. Result: `n_base = (0.004619 + 0.009890) / 0.1 = 0.14509` — constant for every trade in every val event.

**Root cause:** The `_hawkes_replay_with_refit()` function correctly refits params online and uses them for lambda/E computation, but the fitted params were not exposed back to the caller. The function's output was limited to `lam_buy_out`, `lam_sell_out`, `E_out`, `Edot_out` arrays. There was no mechanism to record which fitted alpha values were active at each trade.

**Impact:** `n_base_at_entry` was useless in Phase F v2 correlation analysis (constant → zero variance → excluded from rankings). Any analysis of Hawkes state feature variation was invalid.

### Finding 2: Online refitting IS executing correctly

The `_hawkes_replay_with_refit()` function was verified to:
- Perform cold-start fit on first 1,000 trades with 5 restarts
- Refit every 50 trades via `fit_online()` with 1 restart
- Use rolling 10,000-trade window for refit MLE
- Carry R_buy/R_sell state across chunks
- Use refitted params for all lambda/E output arrays

**The lambda, E, and Edot output arrays were correct.** Only `n_base` was wrong because it was computed outside the replay function from static config instead of from the active fitted params.

### Finding 3: `lambda_ref` is config-based, not per-event T-3..T-1

**Location:** `_process_event()`, line 479

```python
lambda_ref=fp["mu_buy"] + fp["mu_sell"]  # = 0.1 + 0.1 = 0.2 for all val events
```

The spec says `lambda_ref` should be computed per event from T-3 to T-1 days of trade data. Currently it uses the config-median mu values. This is consistent with how Phase A calibration was performed (Phase A also used config-based lambda_ref as init), and implementing true per-event lambda_ref would require loading 3 prior days of trade data per event — a separate infrastructure change.

**Status:** Known limitation, not fixed in this audit. Not the cause of constant n_base.

### Finding 4: Per-event Phase A params only cover 50 training events

`production_fit_results.json` contains fitted params for 50 events from 2020-01-03 to 2020-03-02 (all in training split). Val and test events fall back to `hawkes_median`. This means init_params for val events are always the global median — but the cold-start fit in `_hawkes_replay_with_refit()` refits these to event-specific values within the first 1,000 trades.

**Status:** By design. The runner's online refitting architecture is specifically built to handle this: start from median, refit to event-specific values. The fix ensures `n_base_at_entry` now reflects the refitted values, not the init values.

---

## Fix Applied

### Change 1: Added `n_base_out` array to `_hawkes_replay_with_refit()`

**File:** `backtest/runner.py`, function `_hawkes_replay_with_refit()`

- Added `n_base_out: np.ndarray` parameter
- After each refit (cold-start or warm-path), compute `chunk_n_base = (params.alpha_buy_self + params.alpha_sell_self) / params.beta`
- Write `n_base_out[i] = chunk_n_base` for every trade in that chunk
- For the fallback path (< 100 trades, no cold start), fill `n_base_out[:]` from init_params

### Change 2: Updated `_process_event()` to use refitted n_base

**File:** `backtest/runner.py`, function `_process_event()`

- Allocate `n_base_out = np.zeros(N, dtype=np.float64)` alongside other output arrays
- Pass `n_base_out` to `_hawkes_replay_with_refit()`
- Removed static n_base computation from `fp` (old lines 490-491)
- Changed trade record: `"n_base_at_entry": float(n_base_out[entry_idx])` instead of `float(n_base)`

### What was NOT changed

- No gate thresholds, exit logic, or parameter values modified
- No changes to `fit_hawkes_forgetting()`, `fit_online()`, or `hawkes_replay_fixed_beta()`
- No changes to EPG, OFI, setup filter, or any exit condition
- `lambda_ref` source unchanged (config-based, known limitation)

---

## Verification

### Single-event trace: ACET 2024-01-09 (45,806 trades)

| Metric | Before fix | After fix |
|--------|-----------|-----------|
| n_base unique values | 1 (constant 0.145) | 898 |
| n_base range | [0.145, 0.145] | [0.156, 1.736] |
| n_base mean | 0.145 | 1.408 |
| n_base std | 0.0 | 0.240 |
| Refit transitions | 0 (in output) | 897 |
| Expected refits | ~896 | ~896 |

Cold-start fit: n_base jumps from init 0.145 to 1.368 after first 1,000 trades.
Warm-path refits: n_base varies between 0.156 and 1.736 across the event.
Refit count (897) matches expected ((45806 - 1000) / 50 = 896).

Full trace output: `results/runner_audit/single_event_refit_trace.txt`

### Full val run: 100 events, 15,557 trades

| Metric | Phase F v2 (pre-fix) | Phase F v2.1 (post-fix) | Diff |
|--------|---------------------|------------------------|------|
| Trade count | 15,557 | 15,557 | 0 |
| Profit Factor | 1.6183 | 1.6183 | 0.0000 |
| EXIT_1 count | 5,712 | 5,712 | 0 |
| n_base range | [0.145, 0.145] (constant) | [0.000, 1.800] | Fixed |
| n_base unique values | 1 | 13,601 | Fixed |
| n_base vs pnl_pct (Spearman) | NaN (excluded) | +0.063 (p=5e-15) | New signal |

Trade-level outcomes are identical (trade count, PF, exit breakdown) because the fix only changed n_base capture, not gate/exit logic. All other Hawkes feature correlations (E, Edot, lambda) are identical between v2 and v2.1.

### Tests

134/134 tests pass (excluding pre-existing `test_hawkes_crossval.py` failure unrelated to this change).

## Related

- [[Phase_F_v2_Results]] — invalidated run that exposed this bug
- [[Phase_F_v2_1_Results]] — corrected run using the fixed runner
- [[Scanner-Hawkes-OFI Impact]] — design decisions log entry on mandatory online refitting
