---
tags:
  - type/results
  - domain/price-impact
  - project/hawkes-ofi-impact
  - status/approved
created: 2026-04-04
---
# Phase C Results — Burst Magnitude Gate and Persistence Bridge

**Status:** COMPLETE (Approved)
**Date:** 2026-03-21
**Phase:** C — Price impact bridge calibration (iteration 2)

---

## Summary

Phase C calibrated Gate 3 (burst magnitude + activity qualifier) and the persistence bridge (perm_frac). The original OFI-predicted impact model was abandoned after R^2 < 0.001 across all tiers — these are catalyst-driven events where flow follows price, not the reverse. Gate 3 was reformulated as a burst magnitude check.

| Metric | Value |
|--------|-------|
| Events processed | 5,209 |
| Successful | 5,113 (98.2%) |
| Skipped | 67 |
| Errors | 29 |
| Sanity flags | 47 |

---

## Key Results

### Gate 3 — Burst Magnitude Check

Reformulated from OFI impact prediction to: `|delta_mid_5s| > K * spread AND dollar_vol > V_min`.

| Tier | K | V_min | Pass Rate | Same-Dir Rate | Amplification Rate |
|------|---|-------|-----------|---------------|-------------------|
| Tight | 0.25 | 0.0 | 76.7% | 72.7% | 50.7% |
| Medium | 0.25 | 0.0 | 61.4% | 76.4% | 48.2% |
| Wide | 0.25 | 0.0 | 38.5% | 83.0% | 38.9% |

- K=0.25 selected across all tiers (simplicity; per-tier sweep showed minimal differentiation)
- V_min=0 (activity qualifier disabled — dollar volume was not discriminating after K filter)
- Wide-tier pass rate is lower (38.5%) but same-direction rate is highest (83.0%)

### Gate 3 Validation (Train vs Val Split)

| Tier | Train Pass Rate | Val Pass Rate | Train Same-Dir | Val Same-Dir |
|------|----------------|---------------|----------------|--------------|
| Tight | 76.7% | 76.6% | 72.7% | 72.7% |
| Medium | 61.4% | 65.2% | 76.4% | 76.4% |
| Wide | 38.5% | 36.8% | 83.0% | 83.0% |

Stable across splits — no significant overfitting.

### Permanent Fraction (perm_frac) — Exit Timing Signal

`perm_frac = Cov(delta_mid_60s, delta_mid_5s) / Var(delta_mid_5s)` per tier.

| Tier | Slope | R^2 | Events |
|------|-------|-----|--------|
| Tight | 0.522 | 0.019 | 1,186 |
| Medium | 2.474 | 0.602 | 1,903 |
| Wide | 0.669 | 0.080 | 752 |

- Medium tier has strong R^2 (0.60) — 60s continuation is predictable from 5s move
- Tight and wide tiers have weak R^2 — perm_frac is less reliable for these tiers

### OFI Directional Agreement

OFI sign agreement with price direction at burst: 56-60% across all tiers. OFI confirms direction slightly better than chance but is not a strong predictor. Demoted to directional confirmation role (not used in Gate 3).

### EXIT_2 Subcritical Threshold — Stage 1

Phase C calibrated EXIT_2 using burst exhaustion dynamics (25th percentile of E(t) at exhaustion). Result: threshold=1.0 — degenerate because E(t) >= 1.0 always in a Hawkes process with non-negative kernel.

**Recalibrated 2026-03-26** to threshold=1.2 based on Hawkes equilibrium analysis. See `config/exit2_subcritical_threshold.json` for full rationale.

---

## Visual Deliverables

All in `results/phase_c/`:

| Chart | File |
|-------|------|
| Gate 3 threshold sweep | `gate3_threshold_sweep.png` |
| Activity qualifier analysis | `activity_qualifier_analysis.png` |
| Perm_frac distributions by tier | `perm_frac_distributions.png` |

---

## Design Decisions

1. **OFI impact model abandoned:** R^2 < 0.001 for `beta * |OFI|^gamma * sign(OFI)` across all tiers. These events are catalyst-driven — institutional flow responds to the catalyst, not the reverse. OFI cannot predict impact magnitude.

2. **Gate 3 reformulated:** Pure burst magnitude check (`|delta_mid_5s| > K * spread`). This directly measures whether the 5-second mid-price move exceeds the spread, indicating a genuine burst rather than noise.

3. **Uniform K=0.25:** Per-tier K sweep showed minimal benefit from tier-specific thresholds. K=0.25 is simple and performs consistently across all tiers.

4. **Wide-tier bimodality:** Wide-spread events are a mixture of illiquid (low activity, 30% amplification) and volatile (high activity, 46% amplification = similar to medium). The activity qualifier V_min was intended to separate these populations but was set to 0 because dollar volume was not discriminating after the K filter.

---

## Output Files

| File | Description |
|------|-------------|
| `results/phase_c/phase_c_iter2_summary.json` | Iteration 2 aggregate metrics |
| `results/phase_c/phase_c_full_results.json` | Per-event detailed results (4.8 MB) |
| `config/price_impact_bridge_params.json` | Gate 3 thresholds, perm_frac, EXIT_2 threshold |
| `config/exit2_subcritical_threshold.json` | EXIT_2 calibration details |

---

## Test Coverage

- `tests/test_price_impact.py`: 34 test functions across 7 classes (Gate 3 logic, perm_frac retrieval, spread derivative, clean event detection, OLS, calibration, integration)
- All tests passing

---

## Known Issues

1. **EXIT_2 was degenerate at threshold=1.0** — recalibrated to 1.2 on 2026-03-26 (see Phase E v6 results)
2. **Tight-tier R^2=0.019** — perm_frac unreliable for tight spreads; exit timing should rely on EXIT_3 (vol accel) for these events
3. **Multi-burst fraction 90.87%** — most events have multiple bursts, complicating the "single burst exhaustion" model for EXIT_2

## Related

- [[Scanner-Hawkes-OFI Impact]] — strategy spec (Gate 3 definition, EXIT 2 logic)
- [[Phase B Results]] — OFI calibration that feeds into Phase C direction confirmation
- [[Phase D Results]] — volume acceleration module built next
- [[Phase R Results]] — EPG research that gates on burst participation
