---
tags:
  - type/results
  - domain/hawkes
  - project/hawkes-ofi-impact
  - status/approved
created: 2026-04-04
---
# Phase D (EPG) � Retroactive Audit

Generated: 2026-03-22 19:52:37

## EPG State at Burst Time

| State | Count | % |
|-------|-------|---|
| PASS | 1162 | 29.7% |
| WARMUP | 883 | 22.6% |
| BEFORE_T_EVENT | 847 | 21.7% |
| FAIL | 1019 | 26.1% |
| NO_CROSSING | 0 | 0.0% |
| NO_DATA | 0 | 0.0% |
| **Total** | **3911** | |

**EPG pass rate at burst:** 29.7% (1162/3911)

## perm_frac per Tier (Phase C)

| Tier | All: slope | All: R� | All: n | EPG: slope | EPG: R� | EPG: n | Change |
|------|-----------|---------|--------|-----------|---------|--------|--------|
| tight | 1.5918 | 0.8962 | 86 | N/A | N/A | 8 | N/A |
| medium | 1.0048 | 0.5432 | 167 | 0.8323 | 0.5059 | 11 | -17.2% **FLAG** |
| wide | 1.5170 | 0.5583 | 104 | 2.7959 | 0.3288 | 13 | +84.3% **FLAG** |

## Ambiguity Rate (Phase B)

- All events: median=0.0908, n=3911
- EPG pass: median=0.0902, n=1162
- Change: -0.7%

## EXIT 2 Exhaustion E Distribution (Phase C)

| Subset | Median | P25 | P75 | n |
|--------|--------|-----|-----|---|
| all | 1.0000 | 1.0000 | 1.0000 | 3849 |
| epg_pass | 1.0000 | 1.0000 | 1.0000 | 1158 |

## EXIT 3 (Phase D)

- All: fire_rate=0.4822, n_fires=1886/3911, median_pnl=0.0162
- EPG pass: fire_rate=0.7883, n_fires=916/1162, median_pnl=0.0078

## Volume Acceleration at Burst (Phase D)

- All: positive_rate=0.5441, n=568/1044
- EPG pass: positive_rate=0.5093, n=330/648

## PnL at 60s (Phase D)

- All: median=$0.0000, mean=$104.5751, %pos=49.0%, n=3875
- EPG pass: median=$0.0550, mean=$174.1410, %pos=60.1%, n=1160

## OFI_norm at Burst (Phase B)

- All: median=0.0000, n=3911
- EPG pass: median=0.7968, n=1162

## Threshold Change Flags (>10% relative)

- **perm_frac (medium): 17.2% change**
- **perm_frac (wide): 84.3% change**

---

**Owner must review this audit before Phase E begins.**

## Related

- [[Phase R Results]] — curated summary including these audit findings
- [[research_summary]] — full R1-R5 analysis tables (same results/epg/ directory)
- [[Scanner-Hawkes-OFI Impact]] — strategy spec