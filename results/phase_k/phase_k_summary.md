<!-- fullWidth: false tocVisible: false tableWrap: true -->
## Phase K — ESCALATION: K4a triggered

**Criterion:** Mean cost-adjusted return at t+10s ≤ 0 **Observed:** -0.000389 **Action required:** Await instruction before proceeding.

---

### Horizon summary (partial — K4a fired after t+10s)

| horizon | n_entries | mean_raw  | mean_cost_adj | pct_positive | p25      | p75     |
| ------- | --------- | --------- | ------------- | ------------ | -------- | ------- |
| t+5s    | 156,752   | \-0.000814 | \-0.000889    | 51.9%        | \-0.00460 | 0.00651 |
| t+10s   | 156,468   | \-0.000314 | **-0.000389** | 52.0%        | \-0.00661 | 0.00904 |

t+30s, t+60s, t+90s not computed (hard stop after t+10s).

---

### Escalation check

| Criterion                      | Observed  | Status |
| ------------------------------ | --------- | ------ |
| Entry count ≥ 150,000          | 161,193   | PASS   |
| spread_pct null rate ≤ 5%      | 0.00%     | PASS   |
| t+10s null rate ≤ 10%          | 2.93%     | PASS   |
| Mean cost-adj return t+10s > 0 | **-0.000389** | **FAIL** |

---

### Notable context

- **Median** cost-adjusted return at t+10s is **+0.000823** (positive) — the mean is dragged negative by large adverse outliers in the left tail (p5 = -0.029)
- 52.0% of entries have positive cost-adjusted return at t+10s — majority direction is correct
- The p25/p75 range (-0.0066 / +0.0090) is asymmetric toward positive, consistent with the positive median
- The negative mean is entirely consistent with the known fat left tail in momentum microstructure: a small fraction of entries catch large adverse moves before exits fire