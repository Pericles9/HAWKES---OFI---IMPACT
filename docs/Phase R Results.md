---
tags:
  - type/results
  - domain/hawkes
  - project/hawkes-ofi-impact
  - status/approved
created: 2026-04-04
---
# Phase R Results — EPG Research

**Status:** COMPLETE (Approved)
**Date:** 2026-03-22
**Phase:** R — Event Participation Gate research and parameter selection

---

> **POST-MORTEM NOTE (Phase R2, 2026-04-05):** The original Phase R calibration used
> `lambda_ref = mu_buy + mu_sell = 0.2` (global config) as the EventAnchor reference.
> This is correct in principle (Hawkes background scale) but used a fixed global value
> rather than the per-event fitted mu. Phase F v2.2 incorrectly replaced this with the
> empirical T-3..T-1 trades/sec rate, causing EPG to break (T_event never fired for
> high-liquidity events; Phase R2 sweep showed no k value produced sensible behavior).
> An intermediate attempt using `(mu_buy + mu_sell) / (1 - n_base)` (equilibrium rate)
> was also incorrect: for high-n_base events (e.g. CGC n_base=0.847) the denominator
> amplifies the value back near the empirical rate. The final fix (Phase R2 correction)
> uses `mu_buy + mu_sell` from the cold-start fit — per-event and on the correct Hawkes
> background scale. k=5 and all other Phase R parameters (tau=300s, p=0.65,
> warmup=300s) remain valid.

---

## Summary

Phase R researched the Event Participation Gate (EPG) — a two-stage filter that detects genuine participation events (T_event via lambda_hat crossing) and gates trading on sustained dollar volume intensity. Five research questions (R1-R5) were investigated across 3,911 training events to select parameters.

**Final EPG Parameters:**

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| k (crossing multiplier) | 5 | Median crossing at 30.3s — precedes scanner trigger at 30% momentum |
| tau (half-life) | 300s (5 min) | 11% pass fraction at p=0.65 — selective but usable |
| p (peak threshold) | 0.65 | First fail median 1001s (17 min) — meaningful participation window |
| warmup | 300s (5 min) | Gate inactive during initial price discovery |

---

## Research Questions

### R1: Lambda_hat Crossing Distribution

When does lambda_hat first exceed k * lambda_ref?

| k | Crossing Rate | Median Time (s) | P25 | P75 |
|---|---------------|-----------------|-----|-----|
| 3 | 100% | 11.6 | 0.0 | 1,891.5 |
| **5** | **100%** | **30.3** | **0.0** | **2,317.0** |
| 10 | 100% | 53.2 | 0.0 | 2,634.0 |
| 20 | 100% | 74.0 | 0.0 | 2,822.8 |

k=5 selected: 100% crossing rate with median 30.3s — early enough to capture the event, late enough to avoid noise.

### R2: Dollar Volume Intensity Decay

How long does dollar volume stay above p * running_peak?

**Median time to first fail (seconds):**

| Half-life | p=0.80 | p=0.65 | p=0.50 |
|-----------|--------|--------|--------|
| 120s (2m) | 324.9 | 473.4 | 662.0 |
| **300s (5m)** | **668.7** | **1,001.1** | **1,383.6** |
| 600s (10m) | 1,180.7 | 1,811.6 | 2,596.5 |

**Median pass fraction (% of session in PASS state):**

| Half-life | p=0.80 | p=0.65 | p=0.50 |
|-----------|--------|--------|--------|
| 120s (2m) | 4% | 6% | 9% |
| **300s (5m)** | **7%** | **11%** | **16%** |
| 600s (10m) | 12% | 18% | 24% |

tau=300s, p=0.65 selected: first fail at 1001s (17 min), 11% pass fraction.

### R3: Correlation Analysis

Pooled correlation between lambda_V and |delta_mid|:

| Metric | Value |
|--------|-------|
| Pooled correlation | **0.0117** |
| Per-event median correlation | 0.3189 |
| Events with correlation < 0.3 | 44.0% |
| Total events | 3,911 |

**Escalation flag:** Pooled correlation is below the 0.3 threshold. The gate is a reasonable activity filter but a weak price movement predictor. This is acceptable — EPG gates on participation intensity, not price prediction.

### R4: Continuation Events

| k | Continuation Pairs | Within-60s Rate |
|---|-------------------|-----------------|
| 3 | 415 | 70.6% |
| 5 | 415 | 68.0% |
| 10 | 415 | 67.0% |
| 20 | 415 | 64.8% |

415 continuation pairs found. High within-60s rates across all k values — continuation events fire T_event quickly.

### R5: Pre-Market Viability

| Session | Events | Median First Fail (tau=300s, p=0.65) |
|---------|--------|--------------------------------------|
| Pre-market | 3,498 | 1,020.8s |
| Regular hours | 413 | 829.3s |

Pre-market and regular hours show similar decay dynamics. Same parameters used for both — no separate parameterization needed.

---

## Retroactive Audit

Post-calibration audit verified EPG behavior at burst onset:

| Metric | EPG FAIL | EPG PASS |
|--------|----------|----------|
| Events | 70.3% | 29.7% |
| PnL 60s positive | 49.0% | 60.1% |
| OFI_norm median | 0.0 | 0.80 |

EPG PASS events show better forward PnL and higher OFI_norm — the gate selects for events with genuine participation.

---

## Visual Deliverables

All in `results/epg/`:

- 20 participation window charts showing lambda_V decay, running peak, and gate state for individual events
- `research_summary.md` — full R1-R5 analysis tables
- `retroactive_audit.md` — audit documentation

---

## Output Files

| File | Description |
|------|-------------|
| `results/epg/r1_crossing_distribution.json` | Lambda_hat crossing analysis |
| `results/epg/r2_decay_curves.json` | Dollar volume intensity decay |
| `results/epg/r3_correlation_analysis.json` | Correlation analysis |
| `results/epg/r4_continuation_events.json` | Continuation event analysis |
| `results/epg/r5_premarket_viability.json` | Pre-market viability |
| `results/epg/retroactive_audit_data.json` | Audit data |
| `config/epg_params.json` | Final EPG parameters |

## Related

- [[Scanner-Hawkes-OFI Impact]] — strategy spec (EPG gate design rationale)
- [[Phase I Results]] — implementation of EventAnchor and ParticipationGate from this research
- [[Phase D Results]] — volume acceleration phase that preceded EPG research
- [[research_summary]] — full R1-R5 analysis tables (results/epg/)
- [[retroactive_audit]] — EPG audit at burst onset (results/epg/)
