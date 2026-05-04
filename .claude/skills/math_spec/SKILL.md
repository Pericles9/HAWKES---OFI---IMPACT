---
name: math_spec
description: Non-obvious mathematical conventions for the hawkes-ofi-impact strategy. Every formula here has a plausible wrong alternative that would pass basic tests but produce subtly incorrect results. Load when writing or modifying any module in core/.
globs: ["core/**/*.py"]
---

# Math Spec Skill — hawkes-ofi-impact

Every formula in this skill has a simpler alternative that is wrong. The wrong alternatives are often what a reasonable developer would reach for first. This skill exists to prevent that. All specifications here are derived from `Scanner-Hawkes-OFI_Impact.md` and `Tradeable_Setup_Filter.md` — those documents are authoritative. This skill is a reference card for the non-obvious choices.

---

## 1. OFI — Signed Power, Not Raw Power

**The formula:**
```
delta_mid(t) = beta_tier * |OFI_gate(t)|^gamma * sign(OFI_gate(t))
```

**Why not `OFI_gate(t)^gamma` directly:**
When `gamma` is non-integer (e.g. 0.5), raising a negative number to a fractional power is undefined in the reals. `(-5.0)^0.5` is `nan` in numpy. The signed-power form `|OFI|^gamma * sign(OFI)` handles negative OFI correctly, preserves the concavity of impact in both directions, and is the standard extension for this type of model.

```python
# WRONG — undefined for negative OFI when gamma is non-integer:
delta_mid = beta * (ofi ** gamma)

# CORRECT:
delta_mid = beta * (np.abs(ofi) ** gamma) * np.sign(ofi)
```

This applies everywhere OFI appears with a power transform: the impact bridge prediction, any regression where gamma != 1, and any diagnostic plotting.

---

## 2. perm_frac — OLS Slope, Not E[ratio]

**The formula:**
```
perm_frac = Cov(delta_mid_60s, delta_mid_5s) / Var(delta_mid_5s)
```

**Why not `mean(delta_mid_60s / delta_mid_5s)`:**
When `delta_mid_5s` is near zero, the ratio blows up. A single event with a tiny 5-second move and any 60-second move produces an enormous ratio that dominates the mean. The OLS slope form `Cov(Y, X) / Var(X)` is robust to near-zero denominators — it uses the full distribution of X and Y, handles negative impacts correctly, and produces an R² as a quality diagnostic.

```python
# WRONG — dominated by near-zero denominator events:
perm_frac = np.mean(delta_mid_60s / delta_mid_5s)

# CORRECT:
x = delta_mid_5s - delta_mid_5s.mean()
y = delta_mid_60s - delta_mid_60s.mean()
perm_frac = np.dot(x, y) / np.dot(x, x)
r2 = (np.dot(x, y) ** 2) / (np.dot(x, x) * np.dot(y, y))
```

VWAP-based alternative uses `delta_vwap_60s` and `delta_vwap_5s` with the same formula. Use VWAP version if its standard deviation across events is ≥20% lower than the mid-based version, per tier.

---

## 3. Branching Ratio — Spectral Radius, Not Average Row Sum

**The formula (exact 2×2 spectral radius):**
```
M = sum_k (1 / beta_k_base) * [[alpha_buy_self_k,  alpha_buy_cross_k ],
                                 [alpha_sell_cross_k, alpha_sell_self_k]]

n_base = spectral_radius(M)
       = ((M11 + M22) + sqrt((M11 - M22)^2 + 4 * M12 * M21)) / 2
```

**Why not average row sum:**
Average row sum equals spectral radius only when the matrix is symmetric — i.e., when buy and sell excitation are identical. During directional bursts, `alpha_buy_self >> alpha_sell_self` is expected and common. In that regime, average row sum underestimates the true spectral radius, causing the SUPERCRITICAL gate to lag precisely during highest-conviction events — backwards from what is needed.

```python
# WRONG — only correct when buy == sell (symmetric):
n_base = (sum(alpha_self) + sum(alpha_cross)) / sum(beta_base)

# CORRECT — always correct:
def branching_ratio_2x2(
    alpha_self_buy: np.ndarray,    # shape (K,)
    alpha_cross_buy: np.ndarray,   # shape (K,)
    alpha_self_sell: np.ndarray,   # shape (K,)
    alpha_cross_sell: np.ndarray,  # shape (K,)
    beta_base: np.ndarray,         # shape (K,)
) -> float:
    # Build the 2x2 branching matrix
    inv_beta = 1.0 / beta_base
    M11 = np.dot(inv_beta, alpha_self_buy)
    M12 = np.dot(inv_beta, alpha_cross_buy)
    M21 = np.dot(inv_beta, alpha_cross_sell)
    M22 = np.dot(inv_beta, alpha_self_sell)

    # Exact spectral radius of 2x2 matrix:
    trace = M11 + M22
    discriminant = (M11 - M22) ** 2 + 4 * M12 * M21
    return (trace + np.sqrt(discriminant)) / 2.0
```

**n_base uses beta_base. n_eff uses beta_eff.** Only n_base is used for the SUPERCRITICAL regime gate. n_eff is a diagnostic — adaptive beta makes it shrink during bursts, which is backwards for detection purposes. Never use n_eff as the regime gate input.

---

## 4. Excitation Ratio E(t) — Total Intensity, Not Directional

**The formula:**
```
E(t) = (lambda_buy(t) + lambda_sell(t)) / (mu_buy + mu_sell)
```

**Why not `lambda_buy / mu_buy` alone:**
A directional burst in buy-side flow raises `lambda_buy` substantially and may raise `lambda_sell` through cross-excitation. Using only the buy component makes E(t) classification-dependent — it would read differently depending on how many trades were classified buy vs sell, even if the total burst intensity is identical. Using total intensity in both numerator and denominator makes E(t) classification-agnostic and stationary across different flow compositions.

**E(t) = 1 means background. E(t) >> 1 is a burst.**

The bivariate intensities `lambda_buy` and `lambda_sell` are still tracked separately for OFI directional confirmation. They are summed only to compute E(t).

```python
def compute_excitation_ratio(
    lambda_buy: float,
    lambda_sell: float,
    mu_buy: float,
    mu_sell: float,
) -> float:
    return (lambda_buy + lambda_sell) / (mu_buy + mu_sell)
```

---

## 5. Ė(t) — EMA of Per-Event ΔE/Δt with Denominator Cap

**The formula:**
```
Edot_ema(t_i) = rho_E * Edot_ema(t_{i-1}) + (1 - rho_E) * (E(t_i) - E(t_{i-1})) / min(dt, 1.0)
```

**Why cap the denominator at 1.0 second:**
Raw `ΔE/Δt` has variance proportional to `1/Δt²`. At 500 TPS during a burst, `dt ≈ 2ms`, making `1/dt² = 250,000`. A single event can produce a massive slope estimate that overwhelms the EMA and produces a false gate fire. Capping `dt` at 1.0 second prevents a single slow inter-arrival from producing a near-zero slope, and prevents the variance blowup at high TPS.

**Why not raw finite difference:**
Even with the cap, raw `ΔE/Δt` is noisy. The EMA smoothing with `rho_E ≈ 0.98` gives approximately a 500ms effective window at 100 TPS, which shortens naturally to ~100ms at 500 TPS during bursts.

```python
@nb.njit(cache=True)
def update_edot_ema(
    edot_prev: float,
    e_new: float,
    e_prev: float,
    dt: float,
    rho_E: float = 0.98,
) -> float:
    dt_capped = min(dt, 1.0)           # cap at 1 second
    raw_slope = (e_new - e_prev) / dt_capped
    return rho_E * edot_prev + (1.0 - rho_E) * raw_slope
```

**Freeze `Edot_ema` during LULD halt windows.** Do not compute ΔE/Δt across a halt gap — the dt would be minutes, producing a near-zero slope that masks any burst signal post-halt.

---

## 6. Adaptive Beta — Runtime Only, Fixed Beta During MLE

**The runtime formula (replay/live only):**
```
beta_eff[k] = beta_base[k] * (lambda_hat / lambda_ref)
```

**Applied before the decay of R, not after:**

```python
# CORRECT order of operations (RUNTIME REPLAY ONLY):
dt = t_current - t_prev
beta_eff = beta_base * (lambda_hat / lambda_ref)   # compute adaptive beta
decay = np.exp(-beta_eff * dt)                      # decay with adaptive beta
R_buy  *= decay                                     # apply decay
R_sell *= decay
# ... then add new event contribution
```

**CRITICAL: During MLE calibration, use fixed beta_base — no adaptive scaling.**

Adaptive beta creates a circular optimization exploit during MLE: the optimizer controls alpha and mu, which influence lambda_hat via the intensity filter, which changes beta_eff, which changes compensator cost. The fastest kernel (beta_0=100) can cover all timescales because its effective decay adapts. This causes all excitation to concentrate on a single kernel with degenerate identical parameters regardless of rho.

Parameters must be estimated at the reference intensity using fixed beta_base. Adaptive scaling applies only during live replay where lambda_hat reflects true observed intensity, not optimizer-controlled intensity.

```python
# WRONG — in MLE log-likelihood:
beta_eff = beta_base * (lambda_hat / lambda_ref)
decay = np.exp(-beta_eff * dt)

# CORRECT — in MLE log-likelihood:
decay = np.exp(-beta_base * dt)    # fixed beta, no lambda_hat scaling
```

**Why adaptive beta scales up at high TPS (runtime):**
At 500 TPS with fixed beta, `dt ≈ 2ms`, so `exp(-beta * dt) ≈ 1` for small beta values, and R accumulates unconditionally regardless of clustering structure. Scaling beta proportionally to `lambda_hat / lambda_ref` keeps the effective decay window constant in seconds — the kernel continues measuring "did this trade cause the next one to arrive sooner?" rather than simply counting arrivals.

**lambda_hat comes from the Snyder filter.** Not from a raw rate estimate, not from EMA of inter-arrival times. The Snyder filter is initialized at lambda_ref with a high prior uncertainty and converges from event 1.

**lambda_ref is per-symbol per-session.** Computed from T-3 to T-1 days in the 7-day event window. Never use a global lambda_ref across all symbols.

---

## 7. OFI Normalization — Time-Averaged Spread, Not Instantaneous

**The formula:**
```
OFI_norm(t) = OFI_gate(t) / (s_bar(t-10s, t) * Q_bar(t))
```

where `s_bar(t-10s, t)` is the quote-update-weighted average spread over the same 10-second OFI window, and `Q_bar(t)` is the rolling mean trade size since 4:00 AM ET.

**Why not instantaneous spread:**
Spread can change 50–200% within a 10-second burst window. OFI_gate accumulates flow at whatever spreads existed over the past 10 seconds. Normalizing by the instantaneous spread at time t introduces a scale mismatch — the normalizer doesn't match the scale of the numerator. The time-averaged spread over the same window is the correct normalizer.

```python
def compute_ofi_norm(
    ofi_gate: float,
    spread_series: np.ndarray,      # spreads at each quote update in [t-10s, t]
    spread_weights: np.ndarray,     # time weights for each quote update
    q_bar: float,                   # rolling mean trade size since 4:00 AM
) -> float:
    s_bar = np.average(spread_series, weights=spread_weights)
    if s_bar <= 0 or q_bar <= 0:
        return np.nan
    return ofi_gate / (s_bar * q_bar)
```

**Q_bar guard:** Require ≥50 trades since 4:00 AM before using OFI_norm. If fewer than 50, fall back to the per-tier median Q_bar from the training catalog. Winsorize Q_bar at the 95th percentile of historical per-tier values.

---

## 8. Setup Filter Composite — Geometric Mean, Not Arithmetic

**The formula:**
```
Q(t) = (RangeScore(t) * VolScore(t) * ThinScore(t) * BodyScore(t))^(1/4)
```

**Why geometric mean:**
One failing signal should collapse the composite. Arithmetic mean would let three healthy signals at 1.0 mask a failing fourth at 0.0 — the composite would be 0.75, which is above the 0.65 threshold. With geometric mean, any single signal at 0.0 drives the composite to 0.0 regardless of the others.

```python
# WRONG — one failing signal masked by others:
Q = (range_score + vol_score + thin_score + body_score) / 4

# CORRECT — one failing signal collapses the composite:
Q = (range_score * vol_score * thin_score * body_score) ** 0.25
```

After computing Q, apply the fast EMA:
```
Q_tilde(t) = rho_fast * Q_tilde(t-) + (1 - rho_fast) * Q(t)
```
with `rho_fast = 0.90`. The smoothed `Q_tilde` is what's compared against the 0.65 threshold, not the raw Q.

---

## 9. Thinness — Dollar Volume, Not Share Volume

**The formula:**
```
tau_t = (high_t - low_t) * P_t / dv_t
```

where `dv_t = sum(price * size)` over all trades in the bar — dollar volume, not share volume.

**Why dollar volume:**
Share-volume thinness is sensitive to lot size. A single 1-share trade moving price 1% produces a thinness reading 100× higher than a 100-share trade producing the same 1% move. Dollar volume is fully scale-invariant: the same price impact per dollar traded produces the same thinness reading regardless of share price or lot size.

**When dollar volume is zero:** Set `tau_t = mu_tau(t-)` — use the running background estimate. This prevents division by zero on bars with no trades while keeping the EMA continuous.

**P_t in the formula is the bar's midpoint price** (or close price if midpoint is unavailable). The dollar volume is `dv_t = volume_shares * vwap` if not stored directly.

---

## 10. EXIT 3 — E_peak_since_entry, Not Session Peak

**The condition:**
```
EXIT 3: vol_accel < 0 AND E(t) < p_exit3 * E_peak_since_entry
```

**Why not session peak:**
E(t) is below the session peak for approximately 95% of any hold duration — the session peak typically occurs during the initial burst before entry. Using session peak makes EXIT 3 trivially satisfied from the moment of entry, converting it from a momentum-reversal detector into background noise.

`E_peak_since_entry` is the maximum E(t) observed since the current trade entry was opened. It resets on each new entry. It is tracked in `RegimeStateMachine` via the `on_entry()` method and updated on every subsequent event.

```python
# In RegimeStateMachine:
def on_entry(self, lambda_hat: float, E: float) -> None:
    """Call at trade entry. Resets tracking for EXIT 3."""
    self.e_peak_entry = E             # reset to current E at entry
    self.lambda_hat_peak_entry = lambda_hat

def update_peak(self, E: float, lambda_hat: float) -> None:
    """Call on every event while position is held."""
    self.e_peak_entry = max(self.e_peak_entry, E)
    self.lambda_hat_peak_entry = max(self.lambda_hat_peak_entry, lambda_hat)
```

---

## 11. Forgetting Rate Indexed by Event Count, Not Timestamp

**The formula for event-weighted log-likelihood:**
```
weight_i = rho^(N - 1 - i)    (event i, total N events, most recent = weight 1.0)
```

**Why event count, not timestamp:**
Timestamp-based forgetting `rho^(t_N - t_i)` conflates arrival rate with memory. During a burst at 500 TPS, two events 2ms apart receive almost identical weights. During a quiet period, events 30 seconds apart are discounted heavily. The resulting MLE over-represents burst behavior and under-represents baseline behavior. Event-count indexing gives consistent memory depth regardless of arrival rate.

```python
def compute_event_weights(N: int, rho: float) -> np.ndarray:
    """
    Weight for event i = rho^(N-1-i).
    Most recent event (i=N-1) has weight 1.0.
    Oldest event (i=0) has weight rho^(N-1).
    """
    exponents = np.arange(N - 1, -1, -1, dtype=np.float64)   # N-1, N-2, ..., 0
    return rho ** exponents
```

---

## 12. Impact Regression — Apply Setup Filter Mask First

Before running any regression in the price impact bridge (Phase C), the setup filter mask must be applied. Including unfiltered events in the regression corrupts `beta_tier` and `perm_frac` with data structurally unlike the actual trading universe.

```python
# WRONG — regression over all events:
slope, r2 = compute_perm_frac_gpu(all_delta_mid_5s, all_delta_mid_60s)

# CORRECT — apply setup filter mask and train/val split first:
mask = setup_filter_mask & train_mask    # both must be applied
slope, r2 = compute_perm_frac_gpu(
    delta_mid_5s[mask],
    delta_mid_60s[mask]
)
```

Additionally, only **clean events** are used for perm_frac computation. A clean event has no secondary burst in the [t+5s, t+60s] measurement window — E(t) drops below `E_min` after the primary burst and does not recover before t+60s. Report the fraction of events filtered by this check.

---

## 13. Lee-Ready Two-Step Classifier — Step 2 Uses Microprice, Not Mid

**Step 1:** Compare trade price to mid. Above mid = buy. Below mid = sell. Within threshold = ambiguous.

**Step 2 (for Step-1 ambiguous prints only):** Compare price to **microprice**, not mid.

```
microprice = (P_ask * Q_bid + P_bid * Q_ask) / (Q_bid + Q_ask)
```

A trade printing at mid that is below microprice is classified as a sell. A trade printing at mid that is above microprice is classified as a buy. The margin is `0.5 * half-spread`.

**Why microprice for Step 2:**
If the bid is heavy and ask is thin, microprice sits above mid. A trade printing at mid is then below microprice — classified as a sell. A genuine buy in a thin-ask book would have lifted the ask, not printed at mid. Microprice captures the book pressure that mid ignores.

```python
def microprice(bid: float, ask: float, bid_sz: float, ask_sz: float) -> float:
    total = bid_sz + ask_sz
    if total <= 0:
        return (bid + ask) / 2.0   # fallback to mid if no size
    return (ask * bid_sz + bid * ask_sz) / total

def classify_trade_two_step(
    price: float,
    bid: float,
    ask: float,
    bid_sz: float,
    ask_sz: float,
    ambiguity_thresh: float,
) -> int:   # +1 buy, -1 sell, 0 ambiguous
    mid = (bid + ask) / 2.0
    spread = ask - bid

    # Step 1: vs mid
    if price > mid + ambiguity_thresh * spread:
        return 1
    if price < mid - ambiguity_thresh * spread:
        return -1

    # Step 2: ambiguous — vs microprice
    mp = microprice(bid, ask, bid_sz, ask_sz)
    half_spread = spread / 2.0

    if price > mp + 0.5 * half_spread:
        return 1
    if price < mp - 0.5 * half_spread:
        return -1

    return 0   # truly ambiguous — exclude
```
