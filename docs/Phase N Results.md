---
tags:
  - type/results
  - domain/microstructure
  - project/hawkes-ofi-impact
  - status/revisit
created: 2026-04-22
---
# Phase N — Oracle Burst Labeler Results

**Date:** 2026-04-22
**Status:** Flagged for revisit — implementation is functional end-to-end but reveals a flaw in the labeling premise. **Not approved.** Do not use these labels for downstream work without first resolving the issues documented below.

---

## Summary

Phase N built a modular burst-labeling package (`burst_detection/`) and an interactive notebook (`notebooks/burst_detection_sandbox.ipynb`). The workflow is: load one event → reconstruct time bars at multiple window lengths L → compute global (oracle) z-scores → flag bars where price-z and tape-z both exceed a threshold AND price moved up → deduplicate overlapping bursts across L → render an interactive chart.

The T8 single-event run on `ACON 2024-01-26` completed cleanly. No hard-stop escalation criteria triggered: 88 bursts post-dedup, Lee-Ready coverage 100%, z-score stats clean (mean ~0, std ~1, no degenerate stdev).

**However**, Cooper flagged the results as indicative of a flaw. Investigation confirmed several problems that mean these labels are not yet usable. The package is left in place for future iteration; the issues are documented below so the next pass can address them.

---

## What Was Built

### Package layout

```
burst_detection/
    DESIGN.md              # Design plan (approved before code)
    __init__.py             # Re-exports public API
    data.py                 # load_trades, load_quotes (glob-based path resolution)
    bars.py                 # build_time_bars + Lee-Ready signed volume
    zscore.py               # compute_global_zscores (intentional look-ahead)
    detect.py               # BurstRecord, detect_bursts_at_L, scan_all_L, deduplicate_bursts
    viz.py                  # plot_event_with_bursts (single-panel plotly + LTTB downsampling)
    output/
        ACON_2024-01-26_bursts.html

notebooks/
    burst_detection_sandbox.ipynb   # 6-cell interactive sandbox
```

### Public API

| Module | Function | Purpose |
|--------|----------|---------|
| `data.py` | `load_trades(ticker, date)` | Glob `filtered/{TICKER}_{DATE}_*` → DataFrame[timestamp, price, size] |
| `data.py` | `load_quotes(ticker, date)` | Same glob → DataFrame[timestamp, bid_price, ask_price, bid_size, ask_size] |
| `bars.py` | `build_time_bars(trades, quotes, L_seconds)` | Fixed-width bars with as-of merged Lee-Ready signed volume; empty bars preserved |
| `zscore.py` | `compute_global_zscores(bars, metrics)` | Full-distribution z-scores (oracle); raises on degenerate stdev |
| `detect.py` | `detect_bursts_at_L(bars_z, ...)` | Flag bars where price_z AND tape_z exceed thresh AND close > open |
| `detect.py` | `scan_all_L(...)` | Run detection at every L in `L_set` |
| `detect.py` | `deduplicate_bursts(records)` | Earliest T_onset wins; merge L_set |
| `viz.py` | `plot_event_with_bursts(...)` | Single-panel plotly: price line + colored vrect bands per L |

### Notebook structure

6 cells: imports → event selection → data load → params → detect+plot → records table.
Tuning loop: edit cell 4, rerun cells 5-6. Cells 1-3 only rerun when switching events.

---

## T8 Run — ACON 2024-01-26

### Default params

```python
{
    "L_set": [5, 10, 30, 60],
    "z_thresh": 1.5,
    "price_metric_col": "price_move",      # bar % change (close-open)/open*100
    "tape_metric_col": "signed_volume",     # net signed volume per bar
}
```

### Counts

| L | Pre-dedup bursts |
|---|------------------|
| 5s | 81 |
| 10s | 55 |
| 30s | 34 |
| 60s | 23 |
| **Raw total** | **193** |
| **Post-dedup** | **88** |

### Z-score summary

| L | Metric | mean | std | min | max | n_active_bars |
|---|--------|------|-----|-----|-----|---------------|
| 5s | price_move | -0.0000 | 1.0000 | -24.44 | 30.37 | 15,410 |
| 5s | signed_volume | -0.0000 | 1.0000 | -26.74 | 21.80 | 15,410 |
| 10s | price_move | -0.0000 | 1.0000 | -19.54 | 25.88 | 10,517 |
| 10s | signed_volume | 0.0000 | 1.0000 | -21.25 | 31.29 | 10,517 |
| 30s | price_move | 0.0000 | 1.0000 | -8.57 | 21.34 | 5,529 |
| 30s | signed_volume | 0.0000 | 1.0000 | -16.37 | 21.14 | 5,529 |
| 60s | price_move | -0.0000 | 1.0000 | -7.94 | 9.82 | 3,524 |
| 60s | signed_volume | -0.0000 | 1.0000 | -16.69 | 16.01 | 3,524 |

### Lee-Ready coverage

- 247,049 / 247,055 trades matched to a quote (100.0%)
- 90.7% signed (price ≠ mid), 9.3% unsigned (price == mid)

---

## Why The Results Indicate A Flaw

### 1. Loaders return the full 7-trading-day window, not just event day

The filtered catalog stores `filtered/{TICKER}_{DATE}_{MOM}/trades.parquet` covering a **7-trading-day window centered on the event date** (T-3 ... T+3). This is documented in `docs/Schema.md`. Phase N's `data.py` loaders return the entire parquet file. The observed ACON 2024-01-26 load:

```
Trades: 247,055
Time span: 2024-01-23 09:10 UTC → 2024-02-01 00:40 UTC   (8.65 calendar days)
```

The actual event happens on **2024-01-26**, but bars, z-scores, and the chart all span all seven sessions.

**Concrete consequences:**

| Layer | Effect of multi-day scope |
|-------|---------------------------|
| `build_time_bars` | At L=5s, 8.65 days × 86,400s = 149,472 nominal bar slots. Only ~15,410 are "active" (have trades). The rest are off-hours / weekend / pre/post-market with no quotes either. |
| `compute_global_zscores` | The z-score denominator is the std across all active bars in the 7-day window. The event-day bars (the ones we actually want to label) get diluted into a much wider distribution. |
| Burst detection | Triggers anywhere in the 7-day window where bars happen to qualify, not just on event day. (In this run, all 10 displayed bursts happen to be on event day, but that's because event-day moves are extreme even by 7-day standards — the contamination is invisible in the output but still distorts the threshold.) |
| `plot_event_with_bursts` | The chart x-axis spans 8.65 days. The event-day price action is compressed into a small slice; the rest is a flat or near-flat line. Visually unusable for inspecting the event itself. |

### 2. Heavy-tailed z-distribution defeats the threshold

Max z-scores in the table are 25-30 standard deviations. A gaussian with these parameters would predict effectively zero observations beyond z=6. The actual distribution has **extreme heavy tails**, driven by:

- Event-day burst bars, which are the things we want to label
- Off-hours bars with single trades (low base activity but the active-bar distribution still includes them)

Setting `z_thresh=1.5` against this distribution is not a meaningful threshold — it captures both the genuine event-day bursts (z = 8-30) and a lot of moderate-activity bars that happen to deviate by 1.5σ in a heavy-tailed sense. Pre-dedup count of 81 bursts at L=5s for a single event reflects this looseness.

### 3. Single-bar bursts dominate

Most bursts in the post-dedup list have `bar_count=1`. At L=5s and L=10s, this means a 5-10 second window where one bar happened to qualify. The original spec (`docs/Scanner-Hawkes-OFI Impact.md` Phase R) defines a burst as a continuous EPG PASS run **≥5s**. That's a soft minimum. Phase N currently treats any qualifying bar as a candidate burst, with no minimum-duration floor. The dedup step collapses overlapping multi-L bursts into one, but does not enforce a minimum span.

### 4. "Price moved up" check is per-bar, not per-burst

`detect_bursts_at_L` requires `close > open` for every bar in the run. A multi-bar burst with one mean-reverting bar in the middle gets split into two bursts. This is stricter than checking the burst-level move. It also means single mean-reverting bars within an otherwise-rising window never get joined into the surrounding burst.

### 5. Chart UTC vs. ET handling

Burst records are stored as UTC timestamps. The chart converts to ET for display. The JSON output (printed in T8 report) shows UTC times without timezone, which can be misread as ET. Cosmetic, but worth fixing on revisit.

---

## What This Means for the Labeling Premise

The package implements *exactly* what was specified — global z-scores across the loaded data, multi-L scan, dedup, single-panel chart. The flaw is in the **input domain**:

> "Compute global z-scores across the full event window" assumed the loaded data **was** the event window. The loaded data is 7 trading days surrounding the event window. The two are not the same.

Until this is reconciled, the labels Phase N produces are not faithful to the oracle definition Cooper described. The most likely fix is to add an event-day session filter to the loaders (4 AM – 8 PM ET on the event date only), but other approaches are possible (e.g., per-session windowing across the 7 days, or letting the caller pass an explicit time window). That decision belongs to a future revision, not this run.

---

## Files

| Path | Description |
|------|-------------|
| `burst_detection/DESIGN.md` | Approved design plan |
| `burst_detection/__init__.py` | Public API |
| `burst_detection/data.py` | Loaders **(returns 7-day window — see flaw #1)** |
| `burst_detection/bars.py` | Time-bar reconstruction with Lee-Ready signed volume |
| `burst_detection/zscore.py` | Global z-score with intentional-lookahead docstring |
| `burst_detection/detect.py` | BurstRecord + detection + dedup |
| `burst_detection/viz.py` | Plotly chart with LTTB downsampling |
| `burst_detection/output/ACON_2024-01-26_bursts.html` | T8 chart (299 KB) |
| `notebooks/burst_detection_sandbox.ipynb` | Interactive notebook |

---

## Open Issues to Address on Revisit

1. **[Critical] Scope the loaders or detection to the event-day session.** The 7-day parquet returns more data than the oracle z-score is meant to operate on. Decide whether the loaders should filter (cleanest), or whether `scan_all_L` should accept a time-window argument and clip internally, or whether the notebook should pass an explicit window. Add an event-day session filter helper analogous to `data/loaders/trades.py::_session_ns_bounds`.
2. **[High] Establish an empirically grounded `z_thresh`.** With a heavy-tailed distribution, 1.5 fires too loosely. Investigate the empirical CDF on a clean event-day window first; the threshold may be 3-5 rather than 1.5.
3. **[Medium] Add a minimum-duration floor for bursts.** Single-bar bursts at L=5s are 5-second events. Phase R's working definition requires ≥5s but really ≥1 bar at L=5s satisfies that. A higher floor (e.g. ≥10s, or ≥2 bars) would reduce noise.
4. **[Medium] Reconsider per-bar `close > open` as the directional check.** Use a burst-level move (close[end] > open[start]) instead, allowing single mean-reverting interior bars without splitting the burst.
5. **[Low] Display burst timestamps in ET in the records output.** The chart already does this; the JSON/DataFrame output should match.
6. **[Low] Document the bucket-boundary behavior at L=60s.** Bar starts are floored to multiples of L from epoch, not from the first trade. This means the first bar may be partial. Acceptable for sandbox, but should be flagged or corrected if used downstream.

---

## Next Steps

Phase N is **not approved**. The package and notebook remain in the repo for the next iteration. Before any further work on burst labeling:

- Decide on the loader scoping fix (issue #1)
- Re-run T8 with the fix and re-evaluate `z_thresh` empirically
- Then decide whether the multi-bar / direction / minimum-duration tweaks are worth applying

Multi-event runs and signal-discovery work remain blocked until the labeling baseline is trustworthy.

---

## Related

- [[Scanner-Hawkes-OFI Impact]] — strategy spec; Phase R defines the EPG-based burst window in production
- [[Phase M Results]] — burst-trajectory research; uses the production EPG burst definition, not oracle labels
- `docs/Schema.md` — confirms `filtered/{TICKER}_{DATE}_*/` is a 7-trading-day window
