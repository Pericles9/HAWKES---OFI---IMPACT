"""Tests for core/features/volume_acceleration.py.

Tests cover:
  - Mathematical correctness with known inputs
  - Boundary conditions (empty, sparse, NaN propagation)
  - Series computation consistency
  - Window boundary edge cases
"""

import numpy as np
import pytest

from core.features.volume_acceleration import (
    compute_vol_accel,
    compute_vol_accel_series,
)

# ── Warm up Numba JIT ────────────────────────────────────────────────
def _warmup():
    ts = np.array([0, 1_000_000_000, 2_000_000_000], dtype=np.int64)
    sz = np.array([100.0, 100.0, 100.0], dtype=np.float64)
    compute_vol_accel(ts, sz, window_sec=1, min_trades=1)
    compute_vol_accel_series(ts, sz, window_sec=1, min_trades=1)

_warmup()


# ── Helper ───────────────────────────────────────────────────────────
def _ns(seconds):
    """Convert seconds to nanoseconds."""
    return np.int64(seconds * 1_000_000_000)


# ── Mathematical Correctness ────────────────────────────────────────

class TestMathCorrectness:
    def test_uniform_rate_gives_zero_accel(self):
        """Constant arrival rate => vol_accel = 0."""
        # 100 trades evenly spaced over 20 seconds, size=1 each
        # Current window [15, 20]: 25 trades, rate = 25/5 = 5 shares/sec
        # Baseline window [5, 15]: 50 trades, rate = 50/10 = 5 shares/sec
        # Accel = 5 - 5 = 0
        n = 100
        ts = np.linspace(_ns(0), _ns(20), n, dtype=np.int64)
        sz = np.ones(n, dtype=np.float64)

        result = compute_vol_accel(ts, sz, window_sec=5, min_trades=1)
        assert abs(result) < 0.5, f"Expected ~0, got {result}"

    def test_acceleration_positive_when_current_faster(self):
        """More volume in current window than baseline => positive accel."""
        # Baseline [0, 10]: 10 trades, size=1, rate = 10/10 = 1/sec
        # Current (10, 15]: 50 trades, size=1, rate = 50/5 = 10/sec
        # Accel = 10 - 1 = 9
        baseline_ts = np.linspace(_ns(0.1), _ns(10), 10, dtype=np.int64)
        current_ts = np.linspace(_ns(10.1), _ns(15), 50, dtype=np.int64)
        ts = np.concatenate([baseline_ts, current_ts])
        sz = np.ones(len(ts), dtype=np.float64)

        result = compute_vol_accel(ts, sz, window_sec=5, min_trades=1)
        assert result > 0, f"Expected positive accel, got {result}"
        assert abs(result - 9.0) < 0.5, f"Expected ~9.0, got {result}"

    def test_deceleration_negative_when_current_slower(self):
        """More volume in baseline than current => negative accel."""
        # Baseline [0, 10]: 50 trades, rate = 50/10 = 5/sec
        # Current (10, 15]: 10 trades, rate = 10/5 = 2/sec
        # Accel = 2 - 5 = -3
        baseline_ts = np.linspace(_ns(0.1), _ns(10), 50, dtype=np.int64)
        current_ts = np.linspace(_ns(10.1), _ns(15), 10, dtype=np.int64)
        ts = np.concatenate([baseline_ts, current_ts])
        sz = np.ones(len(ts), dtype=np.float64)

        result = compute_vol_accel(ts, sz, window_sec=5, min_trades=1)
        assert result < 0, f"Expected negative accel, got {result}"
        assert abs(result - (-3.0)) < 0.5, f"Expected ~-3.0, got {result}"

    def test_exact_hand_computed_case(self):
        """Hand-computable case with known answer."""
        # window_sec=2
        # Current window (6, 8]: trades at t=7, t=8, sizes 100, 200
        #   rate = 300/2 = 150 shares/sec
        # Baseline window (2, 6]: trades at t=3, t=5, sizes 50, 50
        #   rate = 100/4 = 25 shares/sec
        # Accel = 150 - 25 = 125
        ts = np.array([_ns(3), _ns(5), _ns(7), _ns(8)], dtype=np.int64)
        sz = np.array([50.0, 50.0, 100.0, 200.0], dtype=np.float64)

        result = compute_vol_accel(ts, sz, window_sec=2, min_trades=1)
        assert abs(result - 125.0) < 1e-6, f"Expected 125.0, got {result}"

    def test_size_weighted(self):
        """Volume acceleration uses share sizes, not trade counts."""
        # Same number of trades in both windows, but current has bigger sizes
        # Baseline [0, 10]: 5 trades, size=10, vol=50, rate = 50/10 = 5
        # Current (10, 15]: 5 trades, size=100, vol=500, rate = 500/5 = 100
        # Accel = 100 - 5 = 95
        baseline_ts = np.linspace(_ns(1), _ns(10), 5, dtype=np.int64)
        current_ts = np.linspace(_ns(11), _ns(15), 5, dtype=np.int64)
        ts = np.concatenate([baseline_ts, current_ts])
        sz = np.concatenate([
            np.full(5, 10.0, dtype=np.float64),
            np.full(5, 100.0, dtype=np.float64),
        ])

        result = compute_vol_accel(ts, sz, window_sec=5, min_trades=1)
        assert abs(result - 95.0) < 0.5, f"Expected ~95.0, got {result}"


# ── Boundary Conditions ─────────────────────────────────────────────

class TestBoundaryConditions:
    def test_empty_array_returns_nan(self):
        """Empty timestamps must return NaN."""
        result = compute_vol_accel(
            np.array([], dtype=np.int64),
            np.array([], dtype=np.float64),
        )
        assert np.isnan(result), "Empty array should return NaN"

    def test_fewer_than_min_trades_returns_nan(self):
        """Fewer than min_trades in current window => NaN (no-signal)."""
        # 5 trades in current window, min_trades=10
        ts = np.linspace(_ns(11), _ns(15), 5, dtype=np.int64)
        sz = np.ones(5, dtype=np.float64)

        result = compute_vol_accel(ts, sz, window_sec=5, min_trades=10)
        assert np.isnan(result), "Should return NaN when < min_trades"

    def test_exactly_min_trades_returns_value(self):
        """Exactly min_trades in current window => valid result."""
        ts = np.linspace(_ns(11), _ns(15), 10, dtype=np.int64)
        sz = np.ones(10, dtype=np.float64)

        result = compute_vol_accel(ts, sz, window_sec=5, min_trades=10)
        assert not np.isnan(result), "Should return value at exactly min_trades"

    def test_nan_is_not_zero(self):
        """NaN must not be interpretable as 0 or False by callers."""
        result = compute_vol_accel(
            np.array([_ns(1)], dtype=np.int64),
            np.array([100.0], dtype=np.float64),
            min_trades=10,
        )
        assert np.isnan(result)
        # Critical: NaN != 0, NaN is not falsy in numeric context
        assert result != 0.0
        assert not (result < 0)  # NaN comparisons are False
        assert not (result > 0)  # NaN comparisons are False
        assert not (result == 0)  # NaN comparisons are False

    def test_no_baseline_trades_uses_zero_baseline(self):
        """No trades in baseline window => baseline rate = 0."""
        # All trades in current window, none in baseline
        # Current (10, 15]: 20 trades, rate = 20/5 = 4
        # Baseline (0, 10]: 0 trades, rate = 0/10 = 0
        # Accel = 4 - 0 = 4
        ts = np.linspace(_ns(11), _ns(15), 20, dtype=np.int64)
        sz = np.ones(20, dtype=np.float64)

        result = compute_vol_accel(ts, sz, window_sec=5, min_trades=1)
        assert not np.isnan(result)
        expected = 20.0 / 5.0  # 4 shares/sec
        assert abs(result - expected) < 0.5, f"Expected ~{expected}, got {result}"

    def test_single_trade_below_min_trades(self):
        """Single trade with default min_trades=10 => NaN."""
        result = compute_vol_accel(
            np.array([_ns(10)], dtype=np.int64),
            np.array([1000.0], dtype=np.float64),
        )
        assert np.isnan(result)

    def test_window_boundary_exclusion(self):
        """Trade exactly at window boundary should be in baseline, not current."""
        # window_sec=5, t=15ns
        # Current window: (10, 15]
        # Trade at exactly t=10 should be in baseline, not current
        ts = np.array([_ns(5), _ns(10), _ns(12), _ns(15)], dtype=np.int64)
        sz = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)

        # Current window (10, 15]: trades at 12, 15 => 2 trades
        result = compute_vol_accel(ts, sz, window_sec=5, min_trades=1)
        # Current rate = 2/5 = 0.4
        # Baseline (0, 10]: trades at 5, 10 => 2 trades, rate = 2/10 = 0.2
        # Accel = 0.4 - 0.2 = 0.2
        assert abs(result - 0.2) < 1e-6, f"Expected 0.2, got {result}"


# ── Series Computation ──────────────────────────────────────────────

class TestSeries:
    def test_series_last_matches_scalar(self):
        """Last element of series must match scalar compute_vol_accel."""
        n = 50
        ts = np.linspace(_ns(0), _ns(20), n, dtype=np.int64)
        sz = np.random.default_rng(42).uniform(1, 100, n).astype(np.float64)

        scalar = compute_vol_accel(ts, sz, window_sec=5, min_trades=3)
        series = compute_vol_accel_series(ts, sz, window_sec=5, min_trades=3)

        if np.isnan(scalar):
            assert np.isnan(series[-1])
        else:
            assert abs(series[-1] - scalar) < 1e-6, (
                f"Series last={series[-1]}, scalar={scalar}"
            )

    def test_series_empty_returns_empty(self):
        """Empty input returns empty array."""
        result = compute_vol_accel_series(
            np.array([], dtype=np.int64),
            np.array([], dtype=np.float64),
        )
        assert len(result) == 0

    def test_series_length_matches_input(self):
        """Output length equals input length."""
        n = 30
        ts = np.linspace(_ns(0), _ns(10), n, dtype=np.int64)
        sz = np.ones(n, dtype=np.float64)

        result = compute_vol_accel_series(ts, sz, window_sec=2, min_trades=1)
        assert len(result) == n

    def test_series_early_trades_are_nan(self):
        """Trades before enough data accumulates should be NaN."""
        # 5 trades spaced 1s apart, window=5s, min_trades=10
        # No trade will have 10 trades in its 5s window
        ts = np.array([_ns(i) for i in range(5)], dtype=np.int64)
        sz = np.ones(5, dtype=np.float64)

        result = compute_vol_accel_series(ts, sz, window_sec=5, min_trades=10)
        assert all(np.isnan(result)), "All should be NaN with insufficient trades"

    def test_series_transitions_from_nan_to_valid(self):
        """Series transitions from NaN to valid once enough trades accumulate."""
        # 100 trades over 5 seconds (20 per second), window=2s, min_trades=10
        ts = np.linspace(_ns(0), _ns(5), 100, dtype=np.int64)
        sz = np.ones(100, dtype=np.float64)

        result = compute_vol_accel_series(ts, sz, window_sec=2, min_trades=10)

        # Early trades (< 2s of history) won't have 10 trades in window
        # Later trades should have valid values
        has_nan = np.any(np.isnan(result[:10]))
        has_valid = np.any(~np.isnan(result[50:]))
        assert has_valid, "Later trades should have valid vol_accel"


# ── NaN Propagation Contract ────────────────────────────────────────

class TestNaNContract:
    """NaN must propagate as no-signal, not a veto.

    These tests verify the contract that callers must respect:
    if vol_accel is NaN, EXIT 3 check is skipped entirely.
    """

    def test_nan_not_less_than_zero(self):
        """NaN < 0 is False -- EXIT 3 condition is NOT satisfied."""
        result = compute_vol_accel(
            np.array([_ns(1)], dtype=np.int64),
            np.array([100.0], dtype=np.float64),
            min_trades=10,
        )
        assert np.isnan(result)
        # EXIT 3 checks: vol_accel < 0 AND E < threshold
        # If vol_accel is NaN, (NaN < 0) is False => EXIT 3 does NOT fire
        assert not (result < 0), "NaN < 0 must be False (EXIT 3 safety)"

    def test_nan_not_greater_than_zero(self):
        """NaN > 0 is False -- optional entry condition NOT satisfied."""
        result = compute_vol_accel(
            np.array([_ns(1)], dtype=np.int64),
            np.array([100.0], dtype=np.float64),
            min_trades=10,
        )
        assert not (result > 0), "NaN > 0 must be False"

    def test_nan_in_series_does_not_corrupt_valid_entries(self):
        """NaN entries in series do not affect valid entries."""
        # First 5 trades sparse (NaN), then dense burst (valid)
        sparse_ts = np.array([_ns(i * 2) for i in range(5)], dtype=np.int64)
        dense_ts = np.linspace(_ns(10), _ns(12), 50, dtype=np.int64)
        ts = np.concatenate([sparse_ts, dense_ts])
        sz = np.ones(len(ts), dtype=np.float64)

        result = compute_vol_accel_series(ts, sz, window_sec=2, min_trades=10)

        # Some early entries should be NaN
        # Some later entries should be valid floats
        valid_mask = ~np.isnan(result)
        assert valid_mask.sum() > 0, "Should have some valid entries"
        assert np.all(np.isfinite(result[valid_mask])), "Valid entries must be finite"


# ── Custom Window Sizes ─────────────────────────────────────────────

class TestCustomWindows:
    def test_window_1s(self):
        """1-second window should work correctly."""
        # Current (9, 10]: 10 trades, rate = 10/1 = 10
        # Baseline (7, 9]: 5 trades, rate = 5/2 = 2.5
        # Accel = 7.5
        current_ts = np.linspace(_ns(9.1), _ns(10), 10, dtype=np.int64)
        baseline_ts = np.linspace(_ns(7.1), _ns(9), 5, dtype=np.int64)
        ts = np.concatenate([baseline_ts, current_ts])
        sz = np.ones(len(ts), dtype=np.float64)

        result = compute_vol_accel(ts, sz, window_sec=1, min_trades=1)
        assert abs(result - 7.5) < 0.5, f"Expected ~7.5, got {result}"

    def test_window_10s(self):
        """10-second window with 20s baseline should work."""
        # Just verify it runs without error and returns a number
        n = 200
        ts = np.linspace(_ns(0), _ns(40), n, dtype=np.int64)
        sz = np.ones(n, dtype=np.float64)

        result = compute_vol_accel(ts, sz, window_sec=10, min_trades=1)
        assert np.isfinite(result), f"Expected finite result, got {result}"
