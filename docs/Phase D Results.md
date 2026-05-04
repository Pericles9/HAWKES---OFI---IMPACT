---
tags:
  - type/results
  - domain/signal
  - project/hawkes-ofi-impact
  - status/approved
created: 2026-04-04
---
# Phase D Results — Volume Acceleration

**Status:** COMPLETE (Approved)
**Date:** 2026-03-22
**Phase:** D — Volume acceleration module and EXIT 3 calibration

---

## Summary

Phase D built the volume acceleration module for EXIT 3 (still-in-play confirmation) and calibrated its interaction with E(t). The module computes shares/sec acceleration by comparing current 5s window rate against a 10s baseline.

| Metric | Value |
|--------|-------|
| Events processed | 5,209 |
| Successful | 5,113 |
| Skipped | 67 |
| Errors | 29 |
| Processing time | 3.0 min |

---

## Module Built

### `core/features/volume_acceleration.py`

```
V_ddot(t) = VolRate(t, W) - VolRate(t - W, 2W)
```

Where W = window_sec (default 5s):
- Current window: shares in (t-W, t] / W
- Baseline window: shares in (t-3W, t-W] / 2W
- Returns NaN if fewer than min_trades (10) in current window — NaN is no-signal, not a veto

Public interface:
- `compute_vol_accel(timestamps, sizes, window_sec=5, min_trades=10) -> float`
- `compute_vol_accel_series(timestamps, sizes, window_sec=5, min_trades=10) -> np.ndarray`

Both functions are Numba JIT-compiled for performance.

---

## Calibration Results

### Volume Acceleration at Burst

| Tier | Events | VA Positive | VA NaN | VA Median (shares/s) |
|------|--------|-------------|--------|---------------------|
| Tight | 1,446 | 20.1% | 59.7% | -16.8 |
| Medium | 2,606 | 15.2% | 71.1% | 98.3 |
| Wide | 1,061 | 5.8% | 92.2% | 447.6 |

- High NaN rate (72.3% overall) is expected — many events have sparse trades in the 5s window
- NaN propagates as no-signal (EXIT 3 skipped), not a veto
- Wide-tier has 92% NaN rate due to low trade frequency

### EXIT 3 Threshold Calibration

EXIT 3 fires when: `vol_accel < 0 AND E(t) < p_exit3 * E_peak_entry`

All tested p_exit3 values (0.5, 0.6, 0.7, 0.8) produced identical results:

| Metric | Value |
|--------|-------|
| EXIT 3 fire rate | 48.5% (2,480 events) |
| EXIT 4 fire rate | 50.0% (2,556 events) |
| Median EXIT 3 time | 5.2s |
| Mean PnL at exit | $41.55 |
| Mean PnL at 60s | $119.52 |

**E(t) condition is degenerate with K=1 beta=1352 (iter 5):** At the time of Phase D calibration, the Hawkes model had beta=1352 (0.5ms half-life). E(t) decays to baseline in microseconds, making `E(t) < p * E_peak` trivially true at any p value after the first millisecond. The p_exit3 threshold only becomes meaningful with iter 7's beta=0.1 (6.93s half-life).

### Forward Returns After EXIT 3

| Horizon | Mean Return | Median Return | % Positive |
|---------|-------------|---------------|-----------|
| 5s | $0.033 | $0.010 | 60.4% |
| 10s | $0.085 | $0.010 | 58.1% |
| 30s | $0.200 | $0.020 | 58.1% |
| 60s | $80.97 | $0.035 | 58.4% |

Forward returns are positive on average — EXIT 3 leaves some money on the table but exits before most reversals.

### Excursion Analysis

- MFE (Maximum Favorable Excursion): median $0.165, mean $81.97
- MAE (Maximum Adverse Excursion): median -$0.073, mean -$0.627
- MFE dominates in 57.5% of exits — exits are generally well-timed

---

## Visual Deliverables

All in `results/phase_d/`:

| Chart | File |
|-------|------|
| Volume acceleration trace | `vol_accel_trace.png` |
| EXIT 3 threshold calibration | `exit3_threshold_calibration.png` |
| EXIT 3 timing analysis | `exit3_timing_analysis.png` |

---

## Test Coverage

- `tests/test_volume_acceleration.py`: 31 test functions across 5 classes (math correctness, boundary conditions, series computation, NaN contract, custom windows)
- All tests passing

---

## Output Files

| File | Description |
|------|-------------|
| `results/phase_d/phase_d_summary.json` | Aggregate calibration metrics |
| `results/phase_d/phase_d_full_results.json` | Per-event detailed results (7.4 MB) |
| `results/phase_d/exit3_forward_returns.json` | Forward return analysis |

---

## Known Issues

1. **E(t) condition was degenerate during Phase D calibration** — With iter 5 beta=1352, E(t) decays in microseconds. The p_exit3 threshold only became meaningful after iter 7 (beta=0.1). Phase E v6 results confirm EXIT 3 now works correctly with the slower Hawkes kernel.
2. **Wide-tier 92% NaN rate** — Volume acceleration rarely computable for wide-spread (illiquid) events. EXIT 3 effectively disabled for these events; EXIT 1 (stop) and EXIT 2 (exhaustion) handle exits instead.

## Related

- [[Scanner-Hawkes-OFI Impact]] — strategy spec (EXIT 3 vol accel reversal logic)
- [[Phase C Results]] — burst magnitude gate calibrated before Phase D
- [[Phase R Results]] — EPG research that followed Phase D
- [[Project_Directory]] — volume_acceleration.py interface spec
