---
tags:
  - type/results
  - domain/backtest
  - project/hawkes-ofi-impact
  - status/needs-review
created: 2026-05-01
---
# Phase T — Halt Proximity Exit + EXIT_D Tuning

**Date:** 2026-05-01
**Status:** Complete. Awaiting owner review of EXIT_D sweep results before production integration.

---

## Overview

Phase T was split into two independent deliverables:

- **Part A — `LuldProximityExit` module:** Streaming halt-proximity detector using Tier 2 LULD bands. Standalone module, 9 unit tests, no production runner integration yet.
- **Part B — EXIT_D CLI tuning sweep:** Static HTML parameter sweep tool over a (theta × tau_min) grid for one event, producing 20 Plotly charts + sortable `index.html`. Disk-cached replay reused from Phase S replay infrastructure.

---

## Part A — LULD Proximity Exit

### Module: `core/exits/luld_proximity.py`

Standalone RTH-only streaming detector. Uses Tier 2 LULD bands:

| RTH window | band_pct |
|-----------|---------|
| Open double (09:30–09:45 ET) | 20% |
| Normal RTH (09:45–15:35 ET) | 10% |
| Close double (15:35–16:00 ET) | 20% |

Reference price: trailing 5-minute trade mean (rolling deque, max 100k entries). Exit fires when `(price - lower_band) / price * 100 < 5.0` (i.e., price within 5% of lower band).

```python
state:       ProximityState.EXIT_HALT | SAFE | INACTIVE
lower_band:  ref_price * (1 - band_pct)
upper_band:  ref_price * (1 + band_pct)
proximity_pct: (price - lower_band) / price * 100
```

Module is inactive outside RTH (pre-market and post-market calls return `INACTIVE`). No warmup period outside the first 5 minutes — `reference_price` is `None` and state is `INACTIVE` until the buffer holds at least one non-stale entry.

### Tests: `tests/test_luld_proximity.py` — 9/9 PASS

| Test | Description |
|------|-------------|
| `test_inactive_outside_rth` | Returns INACTIVE for pre-market timestamps |
| `test_inactive_during_warmup` | Returns INACTIVE before buffer fills (< 1 entry) |
| `test_safe_state_in_rth` | Returns SAFE when price well above lower band |
| `test_proximity_exit_fires` | Fires EXIT_HALT when price within 5% of lower band |
| `test_normal_band_rth` | band_pct=0.10 for 10:00 ET |
| `test_doubled_band_opening` | band_pct=0.20 for 09:35 ET |
| `test_doubled_band_closing` | band_pct=0.20 for 15:45 ET |
| `test_stale_entries_expire` | Buffer drops entries older than 5 minutes |
| `test_band_pct_none_outside_rth` | band_pct reported correctly outside RTH |

**Key implementation notes:**
- `update()` appends the new tick to the buffer **before** computing the reference mean, so the current tick is included in `reference_price`.
- Closing doubled-band warmup must start within 5 min of the probe time (15:40 for a probe at 15:45); entries older than the 5-min window age out.
- `zoneinfo.ZoneInfo("America/New_York")` used for ET time-of-day calculation.

---

## Part B — EXIT_D CLI Tuning Sweep

### Architecture: `tools/exit_d_tuning/`

| Module | Purpose |
|--------|---------|
| `replay.py` | Tick-level replay with online Hawkes refit; disk-cached (parquet + JSON sidecar) |
| `simulate.py` | Pure-function EXIT_D simulator: per-trade walk-forward, timer logic |
| `chart.py` | Single (theta, tau_min) Plotly 4-panel chart builder |
| `index.py` | Sortable plain-HTML index with vanilla JS column sorting |
| `tune_exit_d.py` | CLI entry point; glob-resolves event folder, iterates grid |

### EXIT_D Logic (simulate.py)

Per trade (non-overlapping by Phase S design):
1. If `I(entry) > theta`: disable EXIT_D for this trade (`"disabled_high_i_at_entry"`).
2. Walk forward from `entry_idx`: start timer when `I(t) > theta`, reset when `I(t) <= theta`.
3. When timer reaches `tau_min_sec`, fire at the **next** tick (`fill_idx = fire_idx + 1`).
4. Exit reason: `"exit_d_fired"` | `"original_exit_first"` | `"disabled_high_i_at_entry"`.

`I(t) = lambda_sell / (lambda_buy + lambda_sell)` — intensity imbalance ratio.

Recovery parameters (theta_low, tau_recovery) are deferred to a later integration phase.

### Disk Cache

Cache key: `{TICKER}_{DATE}`. Two files per event:
- `{TICKER}_{DATE}_replay.parquet` — per-tick arrays (timestamp_ns, price, side, lambda_buy, lambda_sell, intensity_ratio, epg_state)
- `{TICKER}_{DATE}_replay.json` — sidecar: pass_window_open_ts, pass_window_close_ts, t_event_ns, schema_version=1

Cache is invalidated when `schema_version` does not match. Use `--force-recompute` to bypass.

### TB7 Sweep Results — ANGH 2023-11-21

**Grid:** theta ∈ {0.65, 0.70, 0.75, 0.80, 0.85} × tau_min ∈ {2, 4, 6, 8} → 20 combinations

**Event stats:** 17 Phase S trades on ANGH 2023-11-21; 242,000+ ticks in replay.

**Stage timings (cold run):**

| Stage | Time |
|-------|------|
| Replay (cold, includes Hawkes refit) | 114.3s |
| All 20 simulations | 0.66s (33ms/combo) |
| All 20 charts | 337s (16.8s/chart) |
| Index | <0.1s |
| **Total (cold)** | **~452s** |

**Cache-hit re-run (TB8):** replay = 0.02s, total = 338s (confirms cache working).

**TB3b linear-time check:** `simulate_exit_d` median = 29ms on 242k-tick, 17-trade replay. Well under 1s threshold.

**Top 10 combinations by sum_delta_pnl_pct:**

| theta | tau_min (s) | n_exit_d_fired | n_trades | sum_delta_pnl_pct | n_improved | n_worsened |
|-------|------------|---------------|----------|-------------------|------------|------------|
| 0.75 | 8.0 | 5 | 17 | +17.923% | 5 | 0 |
| 0.75 | 4.0 | 5 | 17 | +12.624% | 5 | 0 |
| 0.75 | 6.0 | 5 | 17 | +12.131% | 5 | 0 |
| 0.70 | 2.0 | 6 | 17 | +11.596% | 5 | 1 |
| 0.85 | 2.0 | 4 | 17 | +11.567% | 4 | 0 |
| 0.85 | 4.0 | 4 | 17 | +11.562% | 4 | 0 |
| 0.70 | 4.0 | 6 | 17 | +11.383% | 5 | 1 |
| 0.85 | 6.0 | 4 | 17 | +11.220% | 4 | 0 |
| 0.85 | 8.0 | 4 | 17 | +11.220% | 4 | 0 |
| 0.70 | 6.0 | 6 | 17 | +11.002% | 5 | 1 |

**Observation:** theta=0.75 consistently produces the largest delta with zero worsened trades for this event. Higher tau_min (8s) slightly outperforms lower values at theta=0.75. theta=0.70 fires more often but introduces one worsened trade at each tau_min tested. theta=0.65 and theta=0.80 not shown in top 10.

**Important caveat:** These results are from a single event (ANGH 2023-11-21). They are exploratory only. Multi-event sweeps with aggregated delta statistics are needed before any parameter selection.

---

## Escalation Checks

| # | Criterion | Result |
|---|-----------|--------|
| TB2b | Cache round-trip: all 10 array checks pass (np.allclose) | PASS |
| TB3b | simulate_exit_d linear time (< 1s on 242k ticks) | PASS — 29ms median |
| TB4 | index.html renders correctly in browser | PASS — verified by owner |
| TB8 | Cache re-run uses disk cache (replay < 1s) | PASS — 0.02s |

---

## Output Files

| File | Status |
|------|--------|
| [core/exits/__init__.py](core/exits/__init__.py) | Done |
| [core/exits/luld_proximity.py](core/exits/luld_proximity.py) | Done |
| [tests/test_luld_proximity.py](tests/test_luld_proximity.py) | Done — 9/9 pass |
| [tools/exit_d_tuning/__init__.py](tools/exit_d_tuning/__init__.py) | Done |
| [tools/exit_d_tuning/replay.py](tools/exit_d_tuning/replay.py) | Done |
| [tools/exit_d_tuning/simulate.py](tools/exit_d_tuning/simulate.py) | Done |
| [tools/exit_d_tuning/chart.py](tools/exit_d_tuning/chart.py) | Done |
| [tools/exit_d_tuning/index.py](tools/exit_d_tuning/index.py) | Done |
| [tools/exit_d_tuning/tune_exit_d.py](tools/exit_d_tuning/tune_exit_d.py) | Done |
| [results/phase_t/replay_cache/ANGH_2023-11-21_replay.parquet](results/phase_t/replay_cache/ANGH_2023-11-21_replay.parquet) | Done |
| [results/phase_t/replay_cache/ANGH_2023-11-21_replay.json](results/phase_t/replay_cache/ANGH_2023-11-21_replay.json) | Done |
| [results/phase_t/tuning/angh_2023-11-21/chart_theta*.html](results/phase_t/tuning/angh_2023-11-21/) | Done — 20 files |
| [results/phase_t/tuning/angh_2023-11-21/index.html](results/phase_t/tuning/angh_2023-11-21/index.html) | Done |

---

## Integration Gate — NOT YET STARTED

Per spec, the following actions require explicit owner approval before proceeding:

- Integrating `LuldProximityExit` into the production runner (`backtest/runner.py`)
- Committing any tuned EXIT_D parameter values to config
- Running any backtest with either exit enabled
- Extending the tuning sweep to multiple events

These remain blocked pending approval of Phase T.

---

## Related

- [[Scanner-Hawkes-OFI Impact]] — strategy spec, Phase T section
- [[Phase_S_Results]] — Phase S per_trade.parquet is the source of trades used in EXIT_D simulation
- [[Phase_U_Results]] — Phase U integrated LuldProximityExit and EXIT_D into the runner
- [[Phase J4 Results]] — full-stack baseline for comparison once integration is complete

## Branch

The `LuldProximityExit` module and EXIT_D simulation infrastructure built in Phase T were
carried directly into the simplified [[Scanner-EPG-Momentum]] strategy (`scanner-epg-momentum/`).
`core/exits/luld_proximity.py` and `tools/exit_d_tuning/` in that project are derived from
Phase T deliverables.
