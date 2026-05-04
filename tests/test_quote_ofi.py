"""
Tests for core/ofi/quote_ofi.py — microprice, quote imbalance, persistence filter.

Tests cover:
  - Mathematical correctness with hand-computed values
  - Boundary conditions: zero sizes, equal sizes, single-sided book
  - Persistence filter causal behavior
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.ofi.quote_ofi import (
    compute_microprice,
    compute_quote_imbalance,
    compute_microprice_array,
    compute_quote_imbalance_array,
    apply_persistence_filter,
)


# -- Warm up Numba-compiled functions --------------------------------------

def _warmup():
    compute_microprice(10.0, 11.0, 100.0, 100.0)
    compute_quote_imbalance(100.0, 100.0)

_warmup()


# ==========================================================================
# Microprice
# ==========================================================================


class TestMicroprice:
    def test_symmetric_equals_mid(self):
        """When bid_sz == ask_sz, microprice == mid."""
        mp = compute_microprice(10.0, 11.0, 100.0, 100.0)
        mid = (10.0 + 11.0) / 2.0
        assert abs(mp - mid) < 1e-10

    def test_toward_pressure_side(self):
        """Microprice above mid when bid is heavier than ask."""
        bid, ask = 10.0, 11.0
        mid = (bid + ask) / 2.0
        mp = compute_microprice(bid, ask, bid_sz=1000.0, ask_sz=100.0)
        assert mp > mid, f"Expected microprice > mid when bid is heavy, got {mp:.4f}"
        assert bid < mp < ask, "Microprice must be inside spread"

    def test_toward_ask_when_ask_heavy(self):
        """Microprice below mid when ask is heavier."""
        bid, ask = 10.0, 11.0
        mid = (bid + ask) / 2.0
        mp = compute_microprice(bid, ask, bid_sz=100.0, ask_sz=1000.0)
        assert mp < mid

    def test_zero_both_sizes_fallback(self):
        """Falls back to simple mid when both sizes are zero."""
        mp = compute_microprice(10.0, 11.0, 0.0, 0.0)
        assert abs(mp - 10.5) < 1e-10

    def test_zero_one_side(self):
        """Zero bid size: microprice = bid (all weight on ask side)."""
        mp = compute_microprice(10.0, 11.0, bid_sz=0.0, ask_sz=100.0)
        assert abs(mp - 10.0) < 1e-10

    def test_hand_computed(self):
        """Verify against hand computation."""
        # mp = (11 * 300 + 10 * 200) / (300 + 200) = (3300 + 2000) / 500 = 10.6
        mp = compute_microprice(10.0, 11.0, bid_sz=300.0, ask_sz=200.0)
        assert abs(mp - 10.6) < 1e-10


class TestMicropriceArray:
    def test_matches_scalar(self):
        """Vectorized version matches scalar calls."""
        bid_px = np.array([10.0, 20.0, 30.0])
        ask_px = np.array([11.0, 21.0, 31.0])
        bid_sz = np.array([100, 200, 0], dtype=np.int64)
        ask_sz = np.array([100, 100, 0], dtype=np.int64)

        mp_arr = compute_microprice_array(bid_px, ask_px, bid_sz, ask_sz)

        for i in range(3):
            mp_scalar = compute_microprice(
                bid_px[i], ask_px[i], float(bid_sz[i]), float(ask_sz[i])
            )
            assert abs(mp_arr[i] - mp_scalar) < 1e-10, f"Mismatch at index {i}"


# ==========================================================================
# Quote Imbalance
# ==========================================================================


class TestQuoteImbalance:
    def test_symmetric_zero(self):
        """Equal sizes -> QI = 0."""
        qi = compute_quote_imbalance(100.0, 100.0)
        assert abs(qi) < 1e-10

    def test_all_bid(self):
        """Only bid size -> QI = +1."""
        qi = compute_quote_imbalance(100.0, 0.0)
        assert abs(qi - 1.0) < 1e-10

    def test_all_ask(self):
        """Only ask size -> QI = -1."""
        qi = compute_quote_imbalance(0.0, 100.0)
        assert abs(qi - (-1.0)) < 1e-10

    def test_zero_both(self):
        """Both zero -> QI = 0."""
        qi = compute_quote_imbalance(0.0, 0.0)
        assert abs(qi) < 1e-10

    def test_hand_computed(self):
        """QI = (300 - 100) / (300 + 100) = 0.5."""
        qi = compute_quote_imbalance(300.0, 100.0)
        assert abs(qi - 0.5) < 1e-10

    def test_range(self):
        """QI is always in [-1, 1]."""
        for b, a in [(1, 999), (999, 1), (50, 50), (1, 1), (0, 100), (100, 0)]:
            qi = compute_quote_imbalance(float(b), float(a))
            assert -1.0 <= qi <= 1.0, f"QI={qi} out of range for bid={b}, ask={a}"


class TestQuoteImbalanceArray:
    def test_matches_scalar(self):
        bid = np.array([100, 0, 300], dtype=np.int64)
        ask = np.array([100, 100, 100], dtype=np.int64)
        qi_arr = compute_quote_imbalance_array(bid, ask)
        for i in range(3):
            qi_scalar = compute_quote_imbalance(float(bid[i]), float(ask[i]))
            assert abs(qi_arr[i] - qi_scalar) < 1e-10


# ==========================================================================
# Persistence Filter
# ==========================================================================


class TestPersistenceFilter:
    def test_passes_after_min_consecutive(self):
        """Signal appears only after 3 consecutive same-sign updates."""
        qi = np.array([0.5, 0.6, 0.7, 0.8, 0.9], dtype=np.float64)
        result = apply_persistence_filter(qi, min_consecutive=3, threshold=0.0)
        # First two values: run_count = 1, 2 -> zeroed
        # Third and beyond: run_count = 3, 4, 5 -> passed
        assert result[0] == 0.0
        assert result[1] == 0.0
        assert abs(result[2] - 0.7) < 1e-10
        assert abs(result[3] - 0.8) < 1e-10
        assert abs(result[4] - 0.9) < 1e-10

    def test_resets_on_sign_change(self):
        """Run counter resets when sign changes."""
        qi = np.array([0.5, 0.6, 0.7, -0.3, -0.4, -0.5, -0.6], dtype=np.float64)
        result = apply_persistence_filter(qi, min_consecutive=3, threshold=0.0)
        # Positive run: indices 0-2, passes at index 2
        assert abs(result[2] - 0.7) < 1e-10
        # Sign change at index 3: new negative run starts
        assert result[3] == 0.0
        assert result[4] == 0.0
        assert abs(result[5] - (-0.5)) < 1e-10

    def test_zero_values_break_run(self):
        """Zero QI values break the run."""
        qi = np.array([0.5, 0.6, 0.0, 0.5, 0.6, 0.7], dtype=np.float64)
        result = apply_persistence_filter(qi, min_consecutive=3, threshold=0.0)
        # First run: 0.5, 0.6 (count=2, zeroed)
        # Zero at index 2: breaks run
        # New run starts at 3: 0.5, 0.6, 0.7 (count=3 at index 5)
        assert result[0] == 0.0
        assert result[1] == 0.0
        assert result[2] == 0.0
        assert result[3] == 0.0
        assert result[4] == 0.0
        assert abs(result[5] - 0.7) < 1e-10

    def test_threshold_filters_small_values(self):
        """Values below threshold don't count toward the run."""
        qi = np.array([0.1, 0.1, 0.1, 0.5, 0.6, 0.7], dtype=np.float64)
        result = apply_persistence_filter(qi, min_consecutive=3, threshold=0.2)
        # First 3 values below threshold -> don't start a run
        assert result[0] == 0.0
        assert result[1] == 0.0
        assert result[2] == 0.0
        # Run starts at index 3: 0.5, 0.6, 0.7 -> passes at index 5
        assert result[3] == 0.0
        assert result[4] == 0.0
        assert abs(result[5] - 0.7) < 1e-10

    def test_empty_input(self):
        """Empty array returns empty array."""
        result = apply_persistence_filter(np.array([], dtype=np.float64))
        assert len(result) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
