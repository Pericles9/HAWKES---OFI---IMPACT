---
tags:
  - type/results
  - domain/ofi
  - project/hawkes-ofi-impact
  - status/approved
created: 2026-04-04
---
# Phase B Results — OFI Features

**Status:** COMPLETE (Approved)
**Date:** 2026-03-20
**Phase:** B — OFI feature calibration

---

## Summary

Phase B built and calibrated the OFI (Order Flow Imbalance) feature pipeline: trade-side classification via two-step Lee-Ready, spread-normalized OFI, and quote-based confirming signals (microprice, quote imbalance with persistence filter).

| Metric | Value |
|--------|-------|
| Events processed | 2,162 |
| Successful | 2,160 (99.9%) |
| Skipped | 2 |
| Errors | 0 |
| Processing time | 285.6s |

---

## Modules Built

### `core/ofi/trade_ofi.py`

Two-step microprice classifier with spread-normalized OFI:

- **Step 1:** Standard Lee-Ready tick test vs. mid with 10% ambiguity band
- **Step 2:** For ambiguous prints, compare vs. size-weighted microprice with half-spread margin
- **OFI_norm:** `OFI / (spread * Q_bar)` with >=50-trade guard and 95th-pct Winsorize
- **Fallback:** Per-tier median Q_bar from training catalog when trade count < 50

Public interface: `compute_trade_ofi()` returns `OFIResult` dataclass with sides, ofi_gate, ofi_norm, q_bar, ambiguity_rate, step2_activation, n_trades.

### `core/ofi/quote_ofi.py`

Quote-based confirming signals (vectorized, no state):

- `compute_microprice()` / `compute_microprice_array()` — size-weighted mid
- `compute_quote_imbalance()` / `compute_quote_imbalance_array()` — QI in [-1, 1]
- `apply_persistence_filter()` — causal filter zeroing QI until min_consecutive same-sign updates

---

## Calibration Results

### Q_bar Tiers

| Tier | Events | Median Q_bar | P95 (Winsorize cap) | Min | Max |
|------|--------|-------------|---------------------|-----|-----|
| Tight | 874 | 241.5 | 742.1 | 21.0 | 2,554.8 |
| Medium | 1,060 | 284.6 | 867.4 | 35.9 | 2,964.6 |
| Wide | 226 | 193.4 | 529.0 | 3.7 | 1,085.2 |

Stored in `config/q_bar_tiers.json`. Used as fallback denominators for OFI_norm when trade count < 50.

### Two-Step Classifier Performance

| Session | Events | Amb Rate (median) | Amb Rate (P85) | Step 2 Rate (median) | Window Amb P85 |
|---------|--------|-------------------|----------------|---------------------|----------------|
| Pre-market | 2,086 | 9.4% | 13.6% | 7.7% | 18.0% |
| Regular hours | 74 | 9.5% | 14.1% | 7.0% | 18.2% |

- Ambiguity rate ~9.4% median across sessions — stable
- Step 2 activation rate ~7.7% — catches meaningful fraction of ambiguous prints
- Session-hour differences are negligible; same thresholds used for all sessions

### Lee-Ready Thresholds

Stored in `config/lee_ready_thresholds.json`:

| Parameter | Value | All Sessions |
|-----------|-------|-------------|
| Step 1 ambiguity band | 10% of spread | Same |
| Step 2 margin | 0.5 * half-spread | Same |
| Veto rate | 50% | Same |

### Data Quality

- Zero sanity flags across all 2,160 events
- All OFI_norm values finite (no inf/NaN)
- Zero errors

---

## Visual Deliverables

All in `results/phase_b/`:

| Chart | File |
|-------|------|
| OFI vs. price trace | `ofi_vs_price_trace.png` |
| OFI_norm distribution by tier | `ofi_norm_distribution.png` |
| Microprice vs. mid divergence | `microprice_divergence.png` |
| QI persistence filter | `qi_persistence_filter.png` |
| Classifier comparison (Step 1 vs Step 2) | `classifier_comparison.png` |
| Q_bar distribution by tier | `q_bar_distribution.png` |

---

## Test Coverage

- `tests/test_trade_ofi.py`: 18 test functions across 5 classes (classification, OFI gate, normalization, Q_bar guard, integration)
- `tests/test_quote_ofi.py`: 16 test functions across 6 classes (microprice, quote imbalance, persistence filter, vectorized variants)
- **Total: 34 tests**, all passing

---

## Output Files

| File | Description |
|------|-------------|
| `results/phase_b/phase_b_summary.json` | Aggregate calibration metrics |
| `results/phase_b/phase_b_full_results.json` | Per-event detailed results |
| `config/q_bar_tiers.json` | Q_bar fallback and Winsorize caps per tier |
| `config/lee_ready_thresholds.json` | Two-step classifier thresholds per session |

---

## Known Issues

None. Phase B completed cleanly with no anomalies or open items.

## Related

- [[Scanner-Hawkes-OFI Impact]] — strategy spec (OFI directional gate, two-step classifier)
- [[Phase A Results]] — Hawkes calibration that precedes Phase B
- [[Phase C Results]] — price impact bridge built on top of Phase B OFI signals
- [[Project_Directory]] — trade_ofi.py and quote_ofi.py interface specs
