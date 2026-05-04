---
name: testing
description: Testing requirements and patterns for the hawkes-ofi-impact project. Defines what constitutes a complete, passing test for each module type. Load when writing or modifying any file in tests/ or when implementing a new module in core/.
globs: ["tests/**/*.py", "core/**/*.py"]
---

# Testing Skill — hawkes-ofi-impact

A module is not done when it runs without errors. A module is done when it produces correct outputs across normal inputs, boundary conditions, and edge cases that are specific to this domain. This skill defines what that bar looks like for each module type.

Test each function as it is written. Do not build an entire calibration pipeline and test it end-to-end — you will lose the ability to isolate where a problem is.

---

## Test File Structure

```
tests/
  unit/
    test_hawkes_engine.py
    test_snyder_filter.py
    test_regime.py
    test_setup_filter.py
    test_trade_ofi.py
    test_quote_ofi.py
    test_price_impact_bridge.py
    test_volume_acceleration.py
    test_halt_detection.py
    test_slippage.py
  integration/
    test_replay_pipeline.py      # full event replay from trades.parquet
    test_calibration_smoke.py    # smoke test: 20 events through Phase A
  conftest.py                    # shared fixtures
```

---

## Testing Numba-Compiled Functions

Numba functions must be called once before testing — the first call triggers JIT compilation. Always include a module-level warm-up in test files that test compiled functions.

```python
# tests/unit/test_hawkes_engine.py
import numpy as np
import pytest
from core.hawkes.engine import hawkes_update   # imports the compiled function

# Warm up at module level — runs once when pytest loads the file:
def _warmup():
    dummy_R = np.zeros(7, dtype=np.float64)
    hawkes_update(
        t=0.001, t_prev=0.0, side=1,
        R_buy=dummy_R.copy(), R_sell=dummy_R.copy(),
        alpha_self=np.ones(7)*0.1, alpha_cross=np.ones(7)*0.05,
        mu_buy=0.5, mu_sell=0.5,
        beta_base=np.array([100,40,15,6,2,0.8,0.3], dtype=np.float64),
        lambda_hat=100.0, lambda_ref=100.0,
    )

_warmup()
```

When testing a Numba function, test the Python wrapper class if one exists — not the raw Numba function directly. The wrapper handles initialization, state, and type conversion. The Numba function is an implementation detail.

---

## Mathematical Correctness Tests — Known Inputs, Known Outputs

For every mathematical formula, construct a test case where you can compute the expected output by hand or from first principles.

### Hawkes Engine

```python
def test_excitation_ratio_at_baseline():
    """E(t) should equal 1.0 when lambda equals mu."""
    from core.hawkes.engine import compute_excitation_ratio

    # When lambda == mu, E(t) == 1.0 by definition:
    E = compute_excitation_ratio(
        lambda_buy=50.0,
        lambda_sell=50.0,
        mu_buy=50.0,
        mu_sell=50.0,
    )
    assert abs(E - 1.0) < 1e-10, f"Expected E=1.0, got {E}"


def test_excitation_ratio_scales_correctly():
    """E(t) should double when total lambda doubles."""
    from core.hawkes.engine import compute_excitation_ratio

    E_base = compute_excitation_ratio(100.0, 100.0, 50.0, 50.0)
    E_double = compute_excitation_ratio(200.0, 200.0, 50.0, 50.0)
    assert abs(E_double / E_base - 2.0) < 1e-10


def test_r_decay_with_no_events():
    """R should decay to zero over long inter-event gaps."""
    import numpy as np
    from core.hawkes.engine import hawkes_update

    K = 3
    beta_base = np.array([40.0, 2.0, 0.3], dtype=np.float64)
    R_buy = np.ones(K, dtype=np.float64)    # start with R=1
    R_sell = np.zeros(K, dtype=np.float64)
    alpha_self = np.ones(K, dtype=np.float64) * 0.1
    alpha_cross = np.ones(K, dtype=np.float64) * 0.05

    # After a 100-second gap, R should be near zero for fast kernels:
    R_buy_new, R_sell_new, lam_buy, lam_sell = hawkes_update(
        t=100.0, t_prev=0.0, side=1,
        R_buy=R_buy.copy(), R_sell=R_sell.copy(),
        alpha_self=alpha_self, alpha_cross=alpha_cross,
        mu_buy=0.5, mu_sell=0.5,
        beta_base=beta_base,
        lambda_hat=100.0, lambda_ref=100.0,
    )
    # beta=40 kernel: exp(-40*100) ≈ 0; R should be essentially 0 + 1 new event
    assert R_buy_new[0] < 1.01   # 1 from new event, near 0 decay
    assert R_buy_new[0] > 0.99


def test_branching_ratio_symmetric_case():
    """
    For symmetric alpha (buy==sell), spectral radius should equal average row sum.
    This tests the formula is correct in the tractable case.
    """
    import numpy as np
    from core.hawkes.engine import branching_ratio_2x2

    K = 3
    alpha = np.array([0.5, 0.3, 0.2], dtype=np.float64)
    beta  = np.array([40.0, 2.0, 0.3], dtype=np.float64)

    n_base = branching_ratio_2x2(
        alpha_self_buy=alpha, alpha_cross_buy=alpha,
        alpha_self_sell=alpha, alpha_cross_sell=alpha,
        beta_base=beta,
    )
    # Expected: sum(alpha / beta) * 2 / 2 = sum(alpha / beta) per row
    expected = np.sum(alpha / beta) * 2   # total of both rows divided by... no
    # For symmetric: n_base = sum_k (alpha_self_k + alpha_cross_k) / beta_k
    expected = np.sum((alpha + alpha) / beta)   # both self and cross
    assert abs(n_base - expected) < 1e-8, f"Expected {expected}, got {n_base}"


def test_branching_ratio_asymmetric_exceeds_row_sum():
    """
    For asymmetric alpha (buy >> sell), spectral radius > average row sum.
    This is the case where average row sum is wrong.
    """
    import numpy as np
    from core.hawkes.engine import branching_ratio_2x2

    K = 1
    beta = np.array([1.0])

    # Buy side very active, sell side quiet:
    n_base = branching_ratio_2x2(
        alpha_self_buy=np.array([10.0]),
        alpha_cross_buy=np.array([0.1]),
        alpha_self_sell=np.array([0.1]),
        alpha_cross_sell=np.array([0.1]),
        beta_base=beta,
    )
    # Average row sum = (10 + 0.1 + 0.1 + 0.1) / 2 = 5.15
    avg_row_sum = (10.0 + 0.1 + 0.1 + 0.1) / 2
    assert n_base > avg_row_sum, (
        f"Spectral radius {n_base:.4f} should exceed average row sum {avg_row_sum:.4f} "
        f"in directional burst case"
    )
```

### OFI — Signed Power

```python
def test_ofi_signed_power_negative():
    """Signed power must handle negative OFI correctly."""
    import numpy as np
    from core.ofi.trade_ofi import apply_power_transform

    ofi = -100.0
    gamma = 0.5

    result = apply_power_transform(ofi, gamma)

    # Should be -(100^0.5) = -10.0, not nan
    assert not np.isnan(result), "Signed power returned nan for negative OFI"
    assert result < 0, "Signed power should preserve sign"
    assert abs(result - (-10.0)) < 1e-10


def test_ofi_signed_power_positive():
    """Signed power should match direct power for positive OFI."""
    import numpy as np
    from core.ofi.trade_ofi import apply_power_transform

    ofi = 100.0
    gamma = 0.5
    result = apply_power_transform(ofi, gamma)
    assert abs(result - 10.0) < 1e-10
```

### Setup Filter — Geometric Mean

```python
def test_composite_collapses_when_one_signal_fails():
    """Geometric mean: one signal at 0 drives composite to 0."""
    from core.filters.setup_filter import compute_composite

    # All signals healthy except vol_score:
    Q = compute_composite(
        range_score=1.0,
        vol_score=0.0,    # failing
        thin_score=1.0,
        body_score=1.0,
    )
    assert Q == 0.0, f"Composite should be 0 when any signal is 0, got {Q}"


def test_composite_arithmetic_mean_would_pass():
    """
    Confirm that arithmetic mean would NOT catch a failing signal — this
    validates why geometric mean is required.
    """
    arithmetic = (1.0 + 0.0 + 1.0 + 1.0) / 4   # = 0.75, above 0.65 threshold
    assert arithmetic > 0.65   # arithmetic mean incorrectly passes
```

### Microprice

```python
def test_microprice_toward_pressure_side():
    """Microprice should be above mid when bid is heavier than ask."""
    from core.ofi.quote_ofi import compute_microprice

    bid, ask = 10.0, 11.0
    mid = (bid + ask) / 2   # = 10.5

    # Heavy bid: 1000 vs 100 ask — pressure is on bid side (buyers)
    mp = compute_microprice(bid, ask, bid_sz=1000.0, ask_sz=100.0)

    # Microprice should be above mid (bid pressure → price expected higher):
    assert mp > mid, f"Expected microprice > mid when bid is heavy, got {mp:.4f} vs mid {mid}"
    assert bid < mp < ask, f"Microprice must be inside spread"
```

---

## Boundary Condition Tests

These are the edge cases most likely to cause silent failures in production.

### Warm-Up / Cold Start

```python
def test_no_signal_before_warmup():
    """E(t), Ė(t), and n_base must not be exposed before 30 baseline events."""
    from core.hawkes.engine import HawkesEngine

    engine = HawkesEngine(...)
    for i in range(29):
        engine.update(t=float(i) * 0.01, side=1)

    state = engine.get_state()
    assert not state.is_gate_eligible, (
        "Engine must not be gate-eligible before 30 baseline events"
    )


def test_signal_available_after_warmup():
    """Gate-eligible after exactly 30 events."""
    from core.hawkes.engine import HawkesEngine

    engine = HawkesEngine(...)
    for i in range(30):
        engine.update(t=float(i) * 0.01, side=1)

    state = engine.get_state()
    assert state.is_gate_eligible


def test_setup_filter_provisional_before_65_bars():
    """Setup filter uses 0.75 provisional threshold before 65 bars."""
    from core.filters.setup_filter import SetupFilter

    f = SetupFilter()
    for i in range(64):
        f.update(make_healthy_bar(i))

    assert not f.is_warmed_up
    assert f.provisional_threshold == 0.75
```

### LULD Halt Handling

```python
def test_hawkes_r_frozen_during_halt():
    """R[k] must not decay during a LULD halt."""
    import numpy as np
    from core.hawkes.engine import HawkesEngine

    engine = HawkesEngine(...)
    engine.update(t=1.0, side=1)
    R_before_halt = engine.get_state().R_buy.copy()

    engine.freeze()

    # Simulate 60 seconds passing:
    engine.resume(halt_duration_sec=60.0)

    R_after_halt = engine.get_state().R_buy

    np.testing.assert_array_equal(
        R_before_halt, R_after_halt,
        err_msg="R should not decay during halt — freeze/resume violated"
    )


def test_setup_filter_frozen_during_halt():
    """Setup filter state must not update during halt."""
    from core.filters.setup_filter import SetupFilter

    f = SetupFilter()
    # Warm up:
    for i in range(70):
        f.update(make_healthy_bar(i))

    q_before = f.smoothed_q
    f.freeze()
    f.update(make_bad_bar(70))   # bad bar during halt should be ignored
    f.resume()

    assert f.smoothed_q == q_before, "Smoothed Q should not change during halt"


def test_exit_at_lift_on_long_halt_in_supercritical():
    """If halt > 30s while in SUPERCRITICAL with position, emit EXIT_AT_LIFT."""
    from core.hawkes.regime import RegimeStateMachine, RegimeState, ExitSignal

    regime = RegimeStateMachine(...)
    # Force into SUPERCRITICAL:
    regime._state = RegimeState.SUPERCRITICAL
    regime.freeze()

    signal = regime.resume(halt_duration_sec=31.0)
    assert signal.exit_signal == ExitSignal.EXIT_AT_LIFT
```

### Q_bar Guard

```python
def test_ofi_norm_falls_back_below_50_trades():
    """OFI_norm must fall back to per-tier median Q_bar when < 50 trades."""
    from core.ofi.trade_ofi import compute_trade_ofi

    result = compute_trade_ofi(
        timestamps=np.zeros(10, dtype=np.int64),   # only 10 trades
        prices=np.ones(10, dtype=np.float64),
        # ... other args
    )
    assert result.q_bar_source == 'tier_median', (
        "Should use tier median Q_bar when fewer than 50 trades"
    )
```

### Zero Dollar Volume in Thinness

```python
def test_thinness_zero_dollar_volume():
    """Thinness must fall back to background estimate when dv_t = 0."""
    from core.filters.setup_filter import compute_thin_score

    mu_tau = 0.5   # running background
    thin_score = compute_thin_score(
        high=10.1, low=10.0, close=10.05,
        dollar_volume=0.0,   # zero volume bar
        mu_tau=mu_tau,
    )
    # Should not produce nan or inf:
    assert not np.isnan(thin_score)
    assert not np.isinf(thin_score)
```

### EXIT 4 — Checked First

```python
def test_exit_4_overrides_all_other_exits():
    """EXIT 4 must fire and override EXIT 2 and EXIT 3."""
    from core.hawkes.regime import RegimeStateMachine, ExitSignal

    regime = RegimeStateMachine(...)
    regime._state = RegimeState.BUILDING
    regime.on_entry(lambda_hat=100.0, E=2.0)

    # Simulate 91 seconds:
    signal = regime.update(
        E=3.0,
        n_base=0.8,
        lambda_hat=100.0,
        vol_accel=1.0,             # positive — would not trigger EXIT 3
        time_since_entry_sec=91.0  # exceeds 90s — must trigger EXIT 4
    )

    assert signal.exit_signal == ExitSignal.EXIT_4, (
        f"Expected EXIT_4, got {signal.exit_signal}"
    )
```

---

## Smoke Tests Against Real Data

Before a module is declared done, run it against at least 5 real events from the training split. Check these things — not P&L, just structural correctness:

```python
def smoke_test_hawkes_on_real_data():
    """
    Run Hawkes engine on a real event. Check structural properties only —
    not that specific numbers are 'right', since we don't have ground truth.
    """
    import numpy as np
    from data.loaders.trades import load_trades
    from core.hawkes.engine import HawkesEngine
    from core.hawkes.ekf import SnyderFilter

    trades = load_trades(ticker="AAPL", date="2025-06-15")
    engine = HawkesEngine(K=7, ...)
    snyder = SnyderFilter(lambda_ref=100.0)

    E_values = []
    for i in range(min(1000, len(trades.timestamps))):
        dt = (trades.timestamps[i] - trades.timestamps[i-1]) / 1e9 if i > 0 else 0.01
        lambda_hat = snyder.update(dt)
        state = engine.update(t=trades.timestamps[i] / 1e9, side=trades.sides[i])
        E_values.append(state.E)

    E_arr = np.array(E_values)

    # Structural assertions:
    assert np.all(E_arr >= 0), "E(t) must be non-negative"
    assert np.all(np.isfinite(E_arr)), "E(t) must be finite — no inf or nan"
    assert E_arr.max() > 1.0, "E(t) should exceed 1.0 at some point during real trading"
    assert E_arr[:30].mean() < E_arr[30:].max(), "E builds over time — not stuck at baseline"

    print(f"Smoke test passed: E range [{E_arr.min():.2f}, {E_arr.max():.2f}]")
```

Run smoke tests for: HawkesEngine, SnyderFilter, RegimeStateMachine, SetupFilter, compute_trade_ofi, compute_microprice.

---

## Calibration Output Validation

After a calibration run completes, validate the aggregate results before treating the phase as done:

```python
def validate_phase_a_results(results: dict) -> list[str]:
    """
    Check Phase A calibration results for known failure modes.
    Returns list of warning strings. Empty list = clean.
    """
    warnings = []
    n_events = len(results)

    # Check alpha saturation rate:
    n_saturated = sum(
        1 for r in results.values()
        if r.get('alpha_at_bound', False)
    )
    saturation_rate = n_saturated / n_events
    if saturation_rate > 0.05:
        warnings.append(
            f"Alpha saturation in {saturation_rate:.1%} of events "
            f"({n_saturated}/{n_events}). Bounds may be too tight."
        )

    # Check branching ratio distribution:
    n_bases = [r['n_base'] for r in results.values() if 'n_base' in r]
    if n_bases:
        median_n = np.median(n_bases)
        if median_n > 5.0:
            warnings.append(
                f"Median n_base = {median_n:.2f} > 5.0. "
                f"Likely parameter saturation."
            )
        if median_n < 0.1:
            warnings.append(
                f"Median n_base = {median_n:.4f} < 0.1. "
                f"Unusually subcritical — check data quality."
            )

    # Check error rate:
    n_errors = sum(1 for r in results.values() if r.get('status') == 'error')
    error_rate = n_errors / n_events
    if error_rate > 0.01:
        warnings.append(
            f"Error rate {error_rate:.1%} ({n_errors}/{n_events}). "
            f"Investigate failed events before treating phase as complete."
        )

    return warnings
```

Run this validation and include results in the phase completion summary.

---

## What "Done" Means for Each Module

A module is done when all of the following are true:

| Module | Unit tests pass | Boundary conditions pass | Smoke test on real data | Sanity check bounds met |
|--------|----------------|--------------------------|-------------------------|------------------------|
| `engine.py` | ✓ | R decay, warm-up, halt freeze | ✓ (5+ events) | E(t) in [0, ∞), finite |
| `ekf.py` (Snyder) | ✓ | Zero dt, halt resume | ✓ (5+ events) | MAE < 1000 |
| `regime.py` | ✓ | EXIT 4 override, lockout, halt-in-SUPERCRITICAL | ✓ (5+ events) | All state transitions reachable |
| `setup_filter.py` | ✓ | Zero dollar volume, halt freeze, provisional threshold | ✓ (5+ events) | Q̃ in [0, 1], finite |
| `trade_ofi.py` | ✓ | Negative OFI, < 50 trades guard, zero spread | ✓ (5+ events) | OFI_norm finite |
| `quote_ofi.py` | ✓ | Zero size on one side, equal bid/ask | ✓ | Microprice inside spread |
| `price_impact_bridge.py` | ✓ | Zero OFI, negative OFI, perm_frac in [0,1] | ✓ | R² > 0.05 per tier |
| `volume_acceleration.py` | ✓ | < 10 trades returns NaN | ✓ | NaN when insufficient data |

Do not check a module as done until all columns are satisfied. Partial implementation is not done — it is in-progress.
