---
tags:
  - type/results
  - domain/hawkes
  - project/hawkes-ofi-impact
  - status/approved
created: 2026-04-04
---
# Phase R -- Event Participation Gate Research Summary

Generated: 2026-03-22 19:29:55

## R1: lambda_hat Crossing Distribution

| k | Crossing Rate | Median Time (s) | P25 | P75 | P95 | Median Gap (%) |
|---|--------------|-----------------|-----|-----|-----|----------------|
| 3 | 100.0% | 11.6457 | 0.0 | 1891.4765 | 10719.0317 | 0.0 |
| 5 | 100.0% | 30.3029 | 0.0 | 2316.952 | 10810.3351 | 0.0 |
| 10 | 100.0% | 53.2388 | 0.0001 | 2634.0004 | 10939.2098 | 0.0 |
| 20 | 100.0% | 74.0149 | 0.0001 | 2822.7877 | 11061.6706 | 0.0 |

## R2: Dollar Volume Intensity Decay (Running Peak)

### Median time to first fail (seconds from T_event, all events)

| Half-life | 80% peak | 65% peak | 50% peak |
|-----------|----------|----------|----------|
| 120s (2m) | 324.9 | 473.41 | 661.98 |
| 300s (5m) | 668.71 | 1001.06 | 1383.63 |
| 600s (10m) | 1180.69 | 1811.6 | 2596.5 |

### Median pass fraction (% of session in PASS state, all events)

| Half-life | 80% peak | 65% peak | 50% peak |
|-----------|----------|----------|----------|
| 120s (2m) | 4.0% | 6.0% | 9.0% |
| 300s (5m) | 7.0% | 11.0% | 16.0% |
| 600s (10m) | 12.0% | 18.0% | 24.0% |

### Events that never fail (% of events, all events)

| Half-life | 80% peak | 65% peak | 50% peak |
|-----------|----------|----------|----------|
| 120s (2m) | 0.0% | 0.0% | 0.0% |
| 300s (5m) | 0.0% | 0.0% | 0.0% |
| 600s (10m) | 0.0% | 0.0% | 0.0% |

### Pre-market vs Regular (65% threshold, first fail)

| Half-life | Pre-market median (s) | Regular median (s) |
|-----------|----------------------|-------------------|
| 120s (2m) | 475.8 | 435.0 |
| 300s (5m) | 1020.8 | 829.3 |
| 600s (10m) | 1844.4 | 1600.1 |

## R3: Correlation Analysis (lambda_V vs |delta_mid|)

- Overall pooled correlation: **0.0117**
- Per-event median correlation: **0.3189**
- Events with correlation < 0.3: **44.0%**
- Events analyzed: 3911

## R4: Continuation Events

- Continuation pairs found: **415**

| k | Crossing Rate | Within 60s |
|---|--------------|------------|
| 3 | 100.0% | 70.6% |
| 5 | 100.0% | 68.0% |
| 10 | 100.0% | 67.0% |
| 20 | 100.0% | 64.8% |

## R5: Pre-Market Viability

- Pre-market events: 3498
- Regular hours events: 413

| k | Pre-market Rate | Regular Rate |
|---|----------------|--------------|
| 3 | 100.0% | 100.0% |
| 5 | 100.0% | 100.0% |
| 10 | 100.0% | 100.0% |
| 20 | 100.0% | 100.0% |

## Escalation Flags

- **R3 ESCALATION**: Pooled correlation = 0.0117 < 0.3. Gate may have limited discriminating power.

## Recommendations

Based on the data above, recommended parameter values:

- **k (crossing multiplier)**: _[to be determined from R1 results]_
- **half-life tau**: _[to be determined from R2 results]_
- **peak threshold p**: _[to be determined from R2 results]_
- **Pre-market different params**: _[to be determined from R5 results]_
- **Continuation handling**: _[to be determined from R4 results]_

---

**Owner must approve this summary before Phase I implementation begins.**

## Related

- [[Phase R Results]] — curated summary of R1-R5 findings and final parameter selection
- [[retroactive_audit]] — EPG audit at burst onset (same results/ directory)
- [[Scanner-Hawkes-OFI Impact]] — strategy spec