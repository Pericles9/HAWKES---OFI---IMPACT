---
tags:
  - type/results
  - domain/ofi
  - project/hawkes-ofi-impact
  - status/complete
created: 2026-04-04
---
# OFI_norm Directional Gate — Finding and Rationale

**Date:** 2026-03-27
**Context:** Phase E 100-event stratified val run (PF 1.54, SQN 15.78)

---

## 1. Root Cause Analysis

The Hawkes intensity model detects clustering of trade arrivals. It has no directional information — it fires identically on buyer-driven and seller-driven bursts. Gate 3 uses `|delta_mid_5s| > K * spread`, an unsigned burst confirmation that passes both upward and downward price moves.

For a long-only strategy, this means entries fire on seller-driven bursts where the immediate move is adverse. The evidence:

- EXIT_1 (75 bps hard stop) accounts for **39.1%** of all exits (8,245 / 21,076)
- EXIT_1 win rate is **7.2%** — nearly all stops are immediate adverse moves
- EXIT_1 fires at median 5.2s hold time — entries are wrong from the start, not late reversals

The direction filter at line 510 (`delta_mid_5s > 0`) only checks that the trailing 5s mid move is positive. This is necessary but not sufficient — a small positive delta_mid can occur in a seller-dominated environment where a brief uptick triggers entry just before continued selling.

---

## 2. Tier Collapse Finding

Phase B calibrated three spread tiers on the full 2,162-event training catalog:
- Tight (874 events): Q_bar median 242
- Medium (1,060 events): Q_bar median 285
- Wide (226 events): Q_bar median 193

After EPG filtering, **all 21,076 val trades land in the wide tier** (confirmed in `backtest_val_summary.json` — metrics_by_tier shows only "wide").

Explanation: EPG selects active participation windows during high-volatility gap events (>50% momentum). By construction, these windows have wide spreads. The static three-tier classification from Phase B is a no-op in the EPG-filtered population.

Decision: Drop per-tier OFI_norm lookup. Calibrate a single threshold on the EPG PASS training subset.

---

## 3. OFI_norm as Directional Gate

`OFI_norm(t) = OFI_gate(t) / (avg_spread_window * Q_bar)` over the trailing 10-second window.

- **Positive OFI_norm** = net buy-side pressure, normalized for stock size and activity level
- **Negative OFI_norm** = net sell-side pressure
- **Near-zero OFI_norm** = balanced flow, no directional conviction

The sign disambiguates whether Hawkes clustering is buyer- or seller-driven. Supporting evidence from Phase R retroactive audit:

| Metric | EPG FAIL | EPG PASS |
|--------|----------|----------|
| OFI_norm median | 0.0 | 0.80 |
| PnL 60s positive | 49.0% | 60.1% |

EPG PASS events already have higher OFI_norm. Adding an explicit threshold gates out the PASS events where flow is balanced or sell-dominated despite high intensity.

---

## 4. OFI_norm Magnitude as Impact Permanence Proxy

- **Near-zero OFI_norm during a burst** = two-sided chop; price impact likely transient; EXIT_1 risk high
- **High positive OFI_norm** = committed buy-side flow absorbing supply; price impact more likely permanent

This is complementary to perm_frac (which is an offline per-tier regression estimate). OFI_norm provides real-time confirmation at entry.

Note: Phase C showed OFI has no predictive power for *magnitude* of price impact (R^2 < 0.001). This is consistent — OFI_norm here is used for direction and permanence probability, not impact size prediction.

---

## 5. Proposed Fix

Add `OFI_norm > ofi_norm_threshold` as a pre-entry condition in `backtest/runner.py`.

## Related

- [[Phase_E_OFI_Gate_Results]] — full comparison table and output files
- [[Scanner-Hawkes-OFI Impact]] — strategy spec (OFI gate position in entry logic)
- [[Phase B Results]] — OFI calibration that established OFI_norm definition

- Threshold derived from EPG PASS subset of training data (calibration script)
- Single threshold (no per-tier values) due to tier collapse finding above
- Expected effect: reduce EXIT_1 frequency; may reduce trade count; net effect on PF to be measured in re-run
- Entry conditions after fix (all must be true):
  1. EPG state is PASS
  2. Gate 3 fires (`|delta_mid_5s| > 0.25 * spread`)
  3. Direction positive (`delta_mid_5s > 0`)
  4. **`OFI_norm > threshold`** (new)
