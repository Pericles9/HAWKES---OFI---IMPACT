---
status: COMPLETE — Iteration 7
created: 2026-03-08
tags:
  - type/results
  - domain/hawkes
  - project/hawkes-ofi-impact
  - status/approved
---

# Phase A — Hawkes Engine Calibration Results

OPERATIONAL NOTE (added 2026-03-31): Phase A confirmed online refitting produces n_base ranging [1e-7, 0.791] across events. Phase F v2 discovered that the backtest runner was not exposing refitted params for n_base computation, producing a constant n_base=0.145 across all 15,557 trades in the val run. This was a runner implementation defect (n_base computed from static config dict instead of the active refitted HawkesParams), not a signal deficiency. The lambda/E/Edot output arrays were correct — only n_base was wrong. See Phase F v2 post-mortem and the Runner Audit report (results/runner_audit/) for the full diagnosis and fix. Any n_base analysis from Phase F v2 is invalid. Phase F v2.1 supersedes it.

## Summary

Phase A built the Hawkes engine from scratch and ran production calibration on the training set. All four core modules were created, kernel count was validated, EKF vs. Snyder benchmark completed, and the final architecture was calibrated across seven iterations.

| Decision | Value | Rationale |
|----------|-------|-----------|
| **Kernel count** | K=1 | Iteration 2 empirical evidence: only kernel 0 (beta=100) active; kernels 1–5 at lower bound (1e-8). K>1 architecture collapses to K≈1. |
| **Model** | Univariate (self-excitation only) | Iteration 6 showed cross-alpha collapsed to 1e-8 across all 2,162 events. At beta=0.1 (7s memory), Lee-Ready noise corrupts buy/sell direction — cross-excitation not identifiable. |
| **Beta** | Fixed design constant, 0.1 (half-life 6.93s) | MLE-optimal beta ~1352 (half-life 0.5ms) maximizes next-arrival prediction but makes E(t) degenerate for regime detection. Fixed at regime timescale. |
| **Intensity filter** | Snyder | EKF diverges (MAE 1.1M vs 56); Snyder is faster (0.63 us/event) |
| **Forgetting rate** | rho=0.99 | Monotonically best LL across sweep. With slow beta, stale events retain meaningful R — aggressive forgetting needed. |
| **Calibration mode** | Constant online refitting every 50 trades | Cold start on first 1,000 trades (5 restarts), then warm-start refit every 50 trades (1 restart), W=10K window. Median refit: 27ms. |
| **Parameter count** | 4 (alpha_self_buy, alpha_self_sell, mu_buy, mu_sell) | Down from 7 (iter 5) → 6 (iter 6) → 4 (iter 7) |

### Final Production Results (Iteration 7, 50 events, rho=0.99)

| Metric | Value |
|--------|-------|
| Events fitted | 50 / 50 (100%) |
| n_base median (mean +/- std) | 0.154 (0.192 +/- 0.190) |
| n_base range | [1e-7, 0.791] — 100% subcritical |
| Beta | 0.1 (fixed, half-life 6.93s) |
| Alpha saturation | 0 / 50 (0.0%), upper bound = 0.09 |
| Mu buy / sell (median) | 0.100 / 0.100 |
| Alpha buy_self (median) | 0.005 |
| Alpha sell_self (median) | 0.010 |
| Cross-excitation | Dropped (always 0.0) |
| Median refit time | 27ms |
| Median refits per event | 1,170 |
| Median total time per event | 48.4s |

### Rho Sweep — Iteration 7 (50 events x 5 values, univariate, beta=0.1)

| rho | Median LL | Mean LL | Median n_base |
|-----|-----------|---------|---------------|
| **0.99** | **-1,085** | **-1,325** | **0.154** |
| 0.995 | -1,848 | -1,932 | 0.229 |
| 0.999 | -3,888 | -4,109 | 0.601 |
| 0.9995 | -5,196 | -5,487 | 0.693 |
| 0.9999 | -8,666 | -9,162 | 0.815 |

rho=0.99 dominates on LL (least negative). The pattern is monotonically inverse to iterations 1–5 — explained by the slow beta. With beta=0.1, old events retain meaningful R contributions at refit time. High rho keeps stale excitation at near-full weight, polluting the likelihood. Lower rho discards them faster.

### Superseded: Iteration 5 Production Results

| Metric | Value |
|--------|-------|
| Events fitted | 2,162 / 2,162 (100%) |
| n_base median (mean +/- std) | 0.552 (0.546 +/- 0.085) |
| n_base range | [0.09, 0.84] — 100% subcritical |
| Beta median (mean +/- std) | 1,352 (2,438 +/- 2,713) |
| Beta at upper bound (10000) | 157 / 2,162 (7.3%) |
| Alpha saturation | 0 / 2,162 (0.0%) |
| Mu buy / sell (median) | 0.126 / 0.120 |
| Alpha buy_self / buy_cross (median) | 645.1 / 46.1 |
| Alpha sell_self / sell_cross (median) | 719.2 / 44.5 |
| Median refit time | 7ms |
| Total calibration time | 2h 58min (10,692s) |

### Superseded: Rho Sweep — Iteration 5 (50 events x 4 values, bivariate, free beta)

| rho | Median LL | Median n_base | Median Beta | Median Time |
|-----|-----------|---------------|-------------|-------------|
| 0.995 | -1,509 | 0.387 | 1,428 | 70s |
| 0.999 | -1,428 | 0.498 | 1,086 | 24s |
| 0.9995 | -209 | 0.549 | 962 | 16s |
| **0.9999** | **+7,468** | **0.604** | **765** | **11s** |

Note: rho=0.9999 dominated with free beta (fast decay meant minimal stale R). This relationship inverted with fixed beta=0.1.

---

## Iteration History

### Iteration 1 — Self-Inclusion Bug (INVALID)

**Date:** 2026-03-08 to 2026-03-15

**Critical correctness failure.** The conditional intensity lambda(t_i) was computed incorrectly. The sum over past events included event i itself, violating the left-limit lambda(t_i^-) requirement of the Hawkes log-likelihood. Specifically, event i was added to the R state vectors *before* computing the intensity used in the log-sum term.

**Impact:**
- Self-excited contribution dominated regardless of forgetting rate — log(lambda) was inflated by alpha_self at every event (68% log-sum overestimate on a 3-event analytical test)
- Rho sweep showed only 0.17% spread across rho values (should have been ~28%)
- All excitation concentrated on the fastest kernel (beta=100, ~7ms half-life)
- mu was suppressed to floor values
- All kernel count comparison results and parameter estimates from iteration 1 are invalid

**Bug was present in:** `engine.py` (hawkes_log_likelihood, hawkes_replay, _hawkes_update_event), `forgetting.py` (_weighted_log_likelihood), and the test reference implementation.

**Resolution:** Fixed by swapping the order of operations — compute intensity BEFORE adding event to R in all 6 affected functions. Validated with 3 analytical test cases (hand-computed to 1e-6) and 8 O(N^2) brute-force cross-validation tests (matching to 1e-10).

### Iteration 2 — Saturated Bounds and Single Active Kernel (INVALID)

**Date:** 2026-03-15 to 2026-03-16

After the self-inclusion fix, rho sweep on 100 training events produced a 28% spread across rho values (correct behavior). Selected rho=0.9999 (val LL=46,119, n_base=0.784). However three problems emerged:

**Problem 1: Alpha parameter saturation.** Alpha parameters saturated at the upper bound (50.0) for ALL events. Mu pinned at the lower floor (0.1). The optimizer was hitting constraints rather than finding natural parameter levels. Implied branching ratio with all alphas at 50 and beta_base=[100..0.3] was ~267 — unrealistically high.

**Problem 2: Single active kernel.** With K=7, only kernel 0 (beta=100, ~7ms half-life) carried meaningful weight. Kernels 1–5 were at the lower bound (1e-8). Kernel 6 had trace weight (0.018). The 7-kernel architecture effectively collapsed to K≈1, making the kernel count comparison from iteration 1 meaningless even if the self-inclusion bug had been fixed.

**Problem 3: Fixed beta bank as unjustified prior.** Beta was fixed at beta_base=[100, 40, 15, 6, 2, 0.8, 0.3]. With only one kernel active, the effective model was K=1 with a pre-specified beta=100, which is a strong and unjustified assumption about the decay timescale.

**Weight structure artifact:** The positive train LL at rho=0.9999 (+10,264) compared to negative values at lower rho is partly an artifact. At rho=0.9999, the effective window is 10,000 events but only 100 training events existed, so forgetting weights spanned 0.990 to 1.0 — nearly unweighted MLE. The val LL improvement was real but the win may be partially explained by this weight structure collapse rather than genuine model improvement.

**Resolution:** These findings led to the architectural decision for iteration 4: K=1 with free beta in MLE, online refitting every 50–100 events.

### Iteration 3 — Rho Sweep and Validation (SUPERSEDED)

**Date:** 2026-03-16

Rho sweep completed with self-inclusion fix and two-layer n_base penalty. 19 tests pass (11 original + 8 brute-force O(N^2) cross-validation). Results:

- rho=0.9999 selected (val LL=46,119, n_base=0.784)
- mu_buy pinned at floor (0.1) for ALL rho values
- Only kernel 0 active; kernels 1–5 at lower bound
- Positive val LL is valid but unusual

Iteration 3 confirmed the findings from iteration 2 and is superseded by the iteration 4 architectural redesign.

### Iteration 4 — K=1 Free Beta, Online Refitting, Beta Bound Fix (SUPERSEDED by Iteration 5)

**Date:** 2026-03-16 to 2026-03-18

Major architectural rewrite: K=1 with free beta, constant online refitting (cold start + refit every 50 trades), analytical gradient (13-14x speedup), atomic swap_params.

**Beta saturation debugging (2026-03-17):** All events hit beta upper bound of 500. Systematic diagnostic revealed natural beta scale (1/median_dt = 665–986) exceeded the bound. Widened to (1, 2000). All 3 smoke-test events found interior solutions.

**Production run (2026-03-18):** 2,162/2,162 events succeeded. n_base median 0.555, beta median 1,354. However, **666 events (30.8%) still at upper bound of 2000**. Analysis showed the bound was still too tight for the fastest-trading events.

**Superseded by iteration 5** which widened the beta bound to 10,000 based on systematic inter-arrival time analysis across all training events.

### Iteration 5 — Data-Derived Beta Bound (SUPERSEDED by Iteration 6)

**Date:** 2026-03-18

**Single change from iteration 4:** Beta upper bound widened from 2,000 to 10,000, derived from inter-arrival time analysis across all 2,162 training events.

**Beta bound derivation:**
- Computed 1/median_dt for all 2,162 training events
- P99(1/median_dt) = 6,273 — 99% of events need beta <= 6,273
- Max(1/median_dt) = 31,225 — driven by China ADR cluster (MOMO, GDS, IQ, VNET, PDD on 2022-03-16)
- Bound set to ceil(P99 * 1.5 / 500) * 500 = **10,000**
- Analysis chart: `results/phase_a/beta_bound_analysis.png`

**Result:** Beta saturation dropped from 666/2,162 (30.8%) to 157/2,162 (7.3%). The remaining 157 events are extreme-liquidity outliers beyond P99 — all still subcritical with well-behaved n_base.

| Metric | Iter 4 (bound=2000) | Iter 5 (bound=10000) |
|--------|---------------------|----------------------|
| Beta at upper bound | 666 (30.8%) | 157 (7.3%) |
| Sanity OK | 69.2% | 92.7% |
| n_base median | 0.555 | 0.552 |
| Beta median | 1,354 | 1,352 |
| Alpha saturation | 0% | 0% |
| Median refit time | 7ms | 7ms |

The median parameters are stable across iterations (bound change only affects the tail).

### Iteration 6 — Fixed Beta at Regime Timescale (SUPERSEDED by Iteration 7)

**Date:** 2026-03-25

**Pivot:** Remove beta from MLE. Beta is now a fixed design constant set to match the regime timescale (seconds, not milliseconds).

**Motivation:** MLE-optimal beta ~1352 (half-life 0.5ms) maximizes next-arrival prediction but makes E(t) degenerate for regime detection. E(t) returns to ~1.0 between every trade at sub-ms decay, so the SUPERCRITICAL gate, EXIT 2, and EXIT 3 all become no-ops. The strategy needs E(t) to detect bursts lasting seconds. Fixing beta at a regime-relevant timescale restores E(t) as a useful signal.

**Beta selection:** Compared beta = {0.5, 0.2, 0.1, 0.05} via full-session interactive charts with online-refitting replay. beta=0.1 (half-life 6.93s) selected — showed clear burst buildup in E(t) without excessive smoothing.

**Results (2,162 events, rho=0.9999):**
- n_base median 0.754, 100% subcritical
- Alpha saturation: 0%
- Cross-alpha collapsed to 1e-8 across ALL 2,162 events — bivariate structure contributing nothing

**Key finding:** Cross-excitation is not identifiable at this timescale. This led directly to iteration 7.

### Iteration 7 — Univariate Pivot + Rho Fix (CURRENT)

**Date:** 2026-03-25 to 2026-03-26

**Two changes from iteration 6:**

1. **Drop to true univariate model (4 params).** Cross-alpha collapsed to floor (1e-8) across all 2,162 events in iter 6. At beta=0.1 (7s memory), a single trade's buy/sell label influences intensity for seconds. Lee-Ready classification noise (~9% ambiguity rate from Phase B) corrupts the directional signal at this timescale — cross-excitation is not reliably identifiable from noisy trade labels.

2. **Fix rho to 0.99.** The iter 6 rho sweep was misinterpreted: rho=0.995 (LL=-1,836) actually dominated rho=0.9999 (LL=-8,666). With slow beta, old events retain meaningful R contributions at refit time. High rho keeps stale excitation at near-full weight, polluting the likelihood. Lower rho discards them faster. The iter 7 sweep confirmed rho=0.99 (LL=-1,085) is best — monotonically better than all higher rho values.

**Parameter vector evolution:**
- Iter 5: 7 params (4 alphas + 2 mus + beta)
- Iter 6: 6 params (4 alphas + 2 mus, beta fixed)
- Iter 7: 4 params (2 self-alphas + 2 mus, beta fixed, cross dropped)

**Results (50 events, rho=0.99):**
- n_base median 0.154, mean 0.192, 100% subcritical
- Alpha saturation: 0/50 (0.0%), upper bound = 0.09
- Median refit time: 27ms
- All 18 unit tests pass

---

## Modules Built

| Module | Path | Purpose |
|--------|------|---------|
| `engine.py` | `core/hawkes/engine.py` | Univariate clock-time Hawkes with K=1 fixed beta, swap_params |
| `ekf.py` | `core/hawkes/ekf.py` | KalmanIntensityEstimator (log-state EKF) + SnyderFilter |
| `regime.py` | `core/hawkes/regime.py` | 4-state regime machine (BASELINE/BUILDING/SUPERCRITICAL/COLLAPSE) |
| `forgetting.py` | `core/hawkes/forgetting.py` | Univariate exponential forgetting MLE with analytical gradient (4-param), fit_online warm start |
| `jax_ll.py` | `core/hawkes/jax_ll.py` | JAX reference implementation (validated to 1e-12 vs Numba; kept for future GPU) |

### Engine (`engine.py`)
- Univariate Hawkes with `_hawkes_update_event()`, `_compute_edot()`, `_branching_ratio_2x2_scalar()` — all Numba JIT
- K=1 with scalar R_buy/R_sell state; `swap_params()` with threading.Lock for atomic 4-param update (cross alphas always 0.0)
- `hawkes_replay()`: full vectorized replay over event sequence
- `hawkes_log_likelihood()`: LL computation
- Edot EMA: `rho_E=0.98`, denominator capped at 1.0s

### EKF / Snyder (`ekf.py`)
- Log-state EKF with x-clamp `[-20, 20]` to prevent divergence
- Snyder filter: ODE relaxation between events + Bayesian update at events
- Both have `replay()` batch functions and Python wrapper classes
- EKF diverges on real data despite clamp — log-space formulation is numerically unstable for highly variable inter-arrival times typical of momentum events

### Regime (`regime.py`)
- States: BASELINE -> BUILDING -> SUPERCRITICAL -> COLLAPSE
- EXIT 4: 90s hard time stop, checked unconditionally first
- Post-collapse lockout: >=50 events before BASELINE->BUILDING re-fires
- Halt-during-SUPERCRITICAL: emits EXIT_AT_LIFT

### Forgetting MLE (`forgetting.py`)
- Weight event i by `rho^(N-1-i)` (most recent = weight 1.0)
- 4-parameter univariate MLE: [alpha_self_buy, alpha_self_sell, mu_buy, mu_sell]. Beta fixed at 0.1.
- Analytical gradient via `_weighted_ll_and_grad()` (4-element gradient)
- L-BFGS-B optimizer with bounds; alpha_upper = 0.90 * beta_fixed
- `fit_online()`: warm-start single-restart refit from previous params
- Two-layer branching-ratio penalty: soft at 0.85 (5000x), hard wall at 0.90 (50000x)
- n_base = max(alpha_self_buy, alpha_self_sell) / beta_fixed (univariate simplification)

---

## Kernel Count Comparison

Fitted K=3, 4, 5, 7 on 2,162 training events (symmetric alpha, rho=0.999). Evaluated median LL on 720 validation events.

| K | Train Median LL | Val Median LL | dLL vs prev | dLL/kernel |
|---|-----------------|---------------|-------------|------------|
| 3 | 6,002 | 140,653 | — | — |
| 4 | 6,237 | 148,478 | +7,825 | 7,825 |
| 5 | 6,421 | 154,539 | +6,061 | 6,061 |
| 7 | 6,736 | 163,583 | +9,044 | 4,522 |

All dLL/kernel exceed the 2.0 threshold. K=7 selected per spec. Subsequently reduced to K=1 when iteration 2 showed only kernel 0 active.

Chart: `results/phase_a/kernel_comparison.png`

---

## EKF vs. Snyder Benchmark

Benchmarked on 30 training events (events with >=100 trades, duration >= 1s).

| Filter | MAE vs. rolling rate | Time per event |
|--------|---------------------|----------------|
| EKF | 1,118,385 | 9.54 us |
| Snyder | 56.25 | 0.63 us |

EKF improvement: -100% (EKF is worse). **Decision: SNYDER.**

The EKF's log-space formulation is numerically unstable for the extreme inter-arrival time variability in momentum events (microsecond bursts followed by multi-second gaps). The Snyder filter's ODE-based relaxation handles this naturally.

Chart: `results/phase_a/ekf_vs_snyder.png`

---

## Known Issues / Open Items

### 1. Alpha Parameter Saturation (RESOLVED — iteration 4)

Median fitted alpha values hit the upper bound (50.0) for all kernel indices in iterations 1–3. **Resolution:** K=1 with free beta eliminates the multi-kernel parameter explosion. Alpha bounds scale with beta_max. Two-layer branching-ratio penalty constrains n_base. Zero alpha saturation in production (iterations 4–5).

### 2. EKF Numerical Instability (RESOLVED — iteration 1)

The log-state EKF diverges on real momentum data. **Resolution:** Snyder filter selected as production intensity estimator. EKF retained in code but not used in the hot path.

### 3. Beta Saturation (RESOLVED — iterations 4–5)

Beta hit upper bound of 500 (100% of events in iter 4 smoke test), then 2000 (31% in iter 4 production). **Resolution:** Systematic inter-arrival time analysis derived bound of 10,000 from P99(1/median_dt). Saturation reduced to 7.3% (extreme-liquidity tail beyond P99).

### 4. 157 Events at Beta=10,000 (RESOLVED — iteration 6)

7.3% of events hit the upper bound in iteration 5. Became moot when beta was fixed at 0.1 in iteration 6.

### 5. Beta Timescale Mismatch (RESOLVED — iteration 6)

MLE-optimal beta ~1352 (half-life 0.5ms) maximized next-arrival prediction but made E(t) degenerate. E(t) returned to ~1.0 between every trade, making SUPERCRITICAL gate, EXIT 2, and EXIT 3 all no-ops. **Resolution:** Beta fixed at 0.1 (half-life 6.93s) as a design constant — chosen for regime detection, not prediction accuracy.

### 6. Cross-Excitation Collapse (RESOLVED — iteration 7)

Cross-alpha collapsed to 1e-8 (floor) across all 2,162 events in iteration 6. At beta=0.1 (7s memory), Lee-Ready classification noise corrupts buy/sell directionality at this timescale. **Resolution:** Dropped to univariate model. Cross-alpha fields retained at 0.0 in HawkesParams for downstream compatibility.

### 7. Rho Interpretation Reversal (RESOLVED — iteration 7)

With free beta (iterations 1–5), rho=0.9999 dominated on LL. With fixed beta=0.1 (iteration 6+), rho=0.99 dominates. The relationship inverted because slow beta means old events retain meaningful R contributions — high rho keeps stale excitation at near-full weight, polluting the likelihood. **Resolution:** rho=0.99 selected for iteration 7.

### 8. Spec Items Not Yet Completed

- [ ] Classification robustness test (3 classifier variants) — deferred to Phase B/C
- [x] EKF quiet-window validation — moot (Snyder selected)
- [x] EKF burst-window 3-model comparison — moot (Snyder selected)
- [x] Forgetting rate calibration — rho=0.99 confirmed (iteration 7)
- [ ] Threshold calibration histograms (Edot distribution) — deferred to Phase B/C
- [ ] Halt freeze validation on known halt-resume events — deferred to Phase B/C

---

## Output Files

| File | Content |
|------|---------|
| `config/hawkes_params.json` | Median parameters (K=1, univariate, fixed beta=0.1, rho=0.99, iteration 7) |
| `config/hawkes_params_phase_a_iter5.json` | Pre-iteration 5 backup |
| `config/hawkes_params_phase_a_iter7.json` | Pre-iteration 7 backup |
| `results/phase_a/production_fit_results.json` | All 2,162 event fit results (slim, no snapshots) |
| `results/phase_a/param_snapshots.json` | Parameter convergence trajectories |
| `results/phase_a/aggregate_stats.json` | Aggregate statistics |
| `results/phase_a/rho_sweep.json` | Rho sweep comparison (4 values x 50 events) |
| `results/phase_a/phase_a_summary.json` | Phase summary with all metrics |
| `results/phase_a/beta_distribution.png` | Histogram of fitted beta across events |
| `results/phase_a/convergence.png` | Refit timing + parameter trajectory |
| `results/phase_a/hawkes_traces.png` | E(t), lambda(t) for 3 high-activity events |
| `results/phase_a/rho_validation.png` | LL, n_base, beta by rho |
| `results/phase_a/beta_bound_analysis.png` | Inter-arrival time analysis for beta bound derivation |
| `results/phase_a/kernel_comparison.png` | Kernel count chart (iterations 1–2) |
| `results/phase_a/ekf_vs_snyder.png` | EKF vs Snyder scatter |

---

## Calibration Script

`calibration/phase_a_hawkes.py` — full Phase A calibration pipeline.

```
Usage:
  python -m calibration.phase_a_hawkes              # full run (2,162 events)
  python -m calibration.phase_a_hawkes --max-events N # smoke test with N events
  python -m calibration.phase_a_hawkes --resume      # resume from checkpoints
  python -m calibration.phase_a_hawkes --rho 0.99    # different forgetting rate
  python -m calibration.phase_a_hawkes --skip-rho-sweep  # skip rho validation
  python -m calibration.phase_a_hawkes --refit-interval 100  # refit every 100 trades
  python -m calibration.phase_a_hawkes --window-size 5000    # smaller MLE window
```

Parallelized with `ProcessPoolExecutor(10)`. Total runtime: ~3 hours on Ryzen 5 3600 (6c/12t, 32GB RAM).

---

## Beta Saturation Debugging Record — 2026-03-17

Initial 3-event smoke test showed all events with beta pinned at the upper bound (500.0). Systematic diagnostic protocol applied.

### Stage 1 — Inter-arrival time distribution

| Event | N trades | median dt (s) | 1/median_dt | frac dt < 2ms |
|-------|---------|---------------|-------------|---------------|
| SAVA 2020-01-03 | 131,049 | 0.001503 | 665 | 52.7% |
| VSTM 2020-01-08 | 38,700 | 0.001048 | 954 | 54.4% |
| TRIL 2020-01-09 | 161,154 | 0.001014 | 986 | 56.5% |

**Conclusion:** The natural beta scale (1/median_dt) is 665–986, above the original bound of 500. The data has rich sub-2ms structure (53–57% of pairs) — beta IS identifiable at these scales.

### Stage 2 — LL surface (1D sweep, alpha/mu held at beta=500 fitted values)

| Event | LL peak beta (conditional) | dLL/dbeta at 500 | LL gain from unconstrained |
|-------|--------------------------|------------------|---------------------------|
| VSTM | 688 | +4.57 (climbing) | +347 |
| SAVA | 507 | +0.14 (near flat) | +0.2 |
| TRIL | 576 | +2.32 (climbing) | +81 |

**Conclusion:** The LL has a genuine interior peak at beta ~507–688. The surface has clear curvature — not a flat ridge. Beta=500 constrains VSTM and TRIL.

### Stage 3 — Sanity flag check

The sanity flag at `beta_at_upper_bound` correctly detects the bound constraint. The flag logic is valid. The problem is the bound value (500), not the check.

### Stage 4 — Identification band

Peak identification fraction occurs at beta ~1100–1260 (near 1/median_dt). At beta=500, 26–34% of pairs carry identification information. Beta is identified across a wide range due to the bimodal dt distribution (tight bursts + long gaps).

### Stage 5 — Fix progression

**Root cause:** Beta upper bound set arbitrarily. The data requires beta ~640–31,225 depending on inter-arrival structure.

| Bound | Result | Saturation |
|-------|--------|------------|
| 500 | All 3 smoke-test events at bound | 100% |
| 2,000 | 3/3 interior; 666/2,162 at bound in production | 30.8% |
| 10,000 | P99-based; 157/2,162 at bound | 7.3% |

Final bound of 10,000 derived from P99(1/median_dt) = 6,273 with 1.5x margin, rounded to nearest 500.

### Stage 6 — Validation

Post-fix (bound=2000) results on smoke-test events:

| Event | Beta (old) | Beta (new) | n_base | LL improvement | At bound? |
|-------|-----------|-----------|--------|---------------|-----------|
| VSTM | 500.0 | 1666.4 | 0.676 | +1022 | No |
| SAVA | 500.0 | 638.3 | 0.601 | +49 | No |
| TRIL | 500.0 | 825.1 | 0.667 | +197 | No |

Post-fix (bound=10000) production results: 2,005/2,162 events interior (92.7%).

**Half-lives at fitted beta:** VSTM: 0.42ms, SAVA: 1.09ms, TRIL: 0.84ms. These correspond to the sub-millisecond burst structure visible in the data.

## Related

- [[Scanner-Hawkes-OFI Impact]] — strategy spec (Hawkes math, adaptive β, excitation ratio)
- [[HPC_Data_Processing]] — Numba JIT patterns for the Hawkes hot path
- [[Phase B Results]] — OFI calibration that builds on Phase A Hawkes output
- [[Project_Directory]] — HawkesEngine, SnyderFilter, RegimeStateMachine interface specs
- [[runner_audit_report]] — diagnosis of n_base capture bug discovered after Phase F v2
