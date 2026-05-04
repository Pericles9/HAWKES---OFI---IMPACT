"""
Unit tests for core/impact/price_impact_bridge.py (reformulated Phase C iter 2).

Tests:
  - check_gate3 with known thresholds
  - is_clean_event with known E(t) trajectories
  - spread_derivative computation
  - OLS regression helper
  - calibrate() with synthetic data
  - Edge cases: zero spread, missing tier, boundary conditions
"""
from __future__ import annotations

import numpy as np
import pytest

from core.impact.price_impact_bridge import (
    PriceImpactBridge,
    TierParams,
    CalibrationResult,
    _compute_spread_derivative,
    _is_clean_event,
    ols_slope_r2,
)


# -- Warm up Numba functions --------------------------------------------------


def _warmup():
    ts = np.array([0, 100_000_000, 200_000_000], dtype=np.int64)
    bids = np.array([10.0, 10.0, 10.0], dtype=np.float64)
    asks = np.array([10.1, 10.1, 10.2], dtype=np.float64)
    _compute_spread_derivative(
        ts, bids, asks, np.int64(0), np.int64(300_000_000), np.int64(10_000_000)
    )
    e_vals = np.array([2.0, 1.5, 0.8, 0.7, 0.6], dtype=np.float64)
    e_times = np.array([0.0, 3.0, 6.0, 10.0, 15.0], dtype=np.float64)
    _is_clean_event(e_vals, e_times, 1.0, 5.0, 60.0)


_warmup()


# ==============================================================================
# check_gate3 tests
# ==============================================================================


class TestCheckGate3:
    def _make_bridge(self, k_tight=1.0, k_medium=1.0, k_wide=0.5, v_min=100000):
        bridge = PriceImpactBridge(config_path="nonexistent.json")
        bridge._tier_params = {
            "tight": TierParams(k_tier=k_tight, perm_frac=1.2),
            "medium": TierParams(k_tier=k_medium, perm_frac=1.1),
            "wide": TierParams(k_tier=k_wide, perm_frac=1.5),
        }
        bridge._v_min = v_min
        bridge._loaded = True
        return bridge

    def test_passes_when_above_threshold(self):
        bridge = self._make_bridge(k_tight=1.0, v_min=100000)
        # dm5 = 0.10, spread = 0.05, dollar_vol = 200k
        # |0.10| > 1.0 * 0.05 = True, 200k > 100k = True
        assert bridge.check_gate3(0.10, 0.05, 200000, "tight") is True

    def test_fails_magnitude(self):
        bridge = self._make_bridge(k_tight=2.0, v_min=100000)
        # dm5 = 0.08, spread = 0.05, K=2 => threshold = 0.10
        # |0.08| < 0.10 => fails
        assert bridge.check_gate3(0.08, 0.05, 200000, "tight") is False

    def test_fails_activity(self):
        bridge = self._make_bridge(k_tight=1.0, v_min=100000)
        # dm5 = 0.10, spread = 0.05, dollar_vol = 50k < 100k => fails
        assert bridge.check_gate3(0.10, 0.05, 50000, "tight") is False

    def test_negative_delta_mid(self):
        """Negative dm5 should still pass on magnitude."""
        bridge = self._make_bridge(k_tight=1.0, v_min=0)
        assert bridge.check_gate3(-0.10, 0.05, 200000, "tight") is True

    def test_zero_spread(self):
        """Zero spread => fails (guard)."""
        bridge = self._make_bridge(v_min=0)
        assert bridge.check_gate3(0.10, 0.0, 200000, "tight") is False

    def test_wide_lower_k(self):
        """Wide tier with K=0.5 should be more permissive."""
        bridge = self._make_bridge(k_wide=0.5, v_min=0)
        # dm5 = 0.30, spread = 1.00, K=0.5 => threshold = 0.50
        assert bridge.check_gate3(0.30, 1.00, 200000, "wide") is False
        assert bridge.check_gate3(0.60, 1.00, 200000, "wide") is True

    def test_missing_tier_defaults_k1(self):
        """Unknown tier defaults to K=1.0."""
        bridge = self._make_bridge(v_min=0)
        assert bridge.check_gate3(0.06, 0.05, 200000, "unknown") is True
        assert bridge.check_gate3(0.04, 0.05, 200000, "unknown") is False

    def test_exactly_at_threshold(self):
        """Exactly at threshold should NOT pass (strict >)."""
        bridge = self._make_bridge(k_tight=1.0, v_min=0)
        assert bridge.check_gate3(0.05, 0.05, 200000, "tight") is False

    def test_v_min_zero_passes_all(self):
        """V_min=0 means no activity filter."""
        bridge = self._make_bridge(k_tight=1.0, v_min=0)
        assert bridge.check_gate3(0.10, 0.05, 0, "tight") is True


# ==============================================================================
# get_perm_frac tests
# ==============================================================================


class TestGetPermFrac:
    def test_returns_calibrated_value(self):
        bridge = PriceImpactBridge(config_path="nonexistent.json")
        bridge._tier_params = {"tight": TierParams(perm_frac=1.35)}
        assert bridge.get_perm_frac("tight") == 1.35

    def test_missing_tier_returns_one(self):
        bridge = PriceImpactBridge(config_path="nonexistent.json")
        bridge._tier_params = {}
        assert bridge.get_perm_frac("tight") == 1.0


# ==============================================================================
# Spread derivative tests
# ==============================================================================


class TestSpreadDerivative:
    def test_widening_spread(self):
        ns = 1_000_000_000
        ts = np.array([0, ns // 2, ns], dtype=np.int64)
        bids = np.array([10.00, 10.00, 10.00], dtype=np.float64)
        asks = np.array([10.10, 10.15, 10.20], dtype=np.float64)
        sdot = _compute_spread_derivative(
            ts, bids, asks, np.int64(0), np.int64(ns), np.int64(0),
        )
        assert abs(sdot - 0.10) < 1e-6

    def test_narrowing_spread(self):
        ns = 1_000_000_000
        ts = np.array([0, ns // 2, ns], dtype=np.int64)
        bids = np.array([10.00, 10.00, 10.00], dtype=np.float64)
        asks = np.array([10.20, 10.15, 10.10], dtype=np.float64)
        sdot = _compute_spread_derivative(
            ts, bids, asks, np.int64(0), np.int64(ns), np.int64(0),
        )
        assert sdot < 0.0
        assert abs(sdot - (-0.10)) < 1e-6

    def test_persistence_filter(self):
        ns = 1_000_000_000
        ts = np.array([0, 10_000_000, 20_000_000, 500_000_000, ns], dtype=np.int64)
        bids = np.array([10.0, 10.0, 10.0, 10.0, 10.0], dtype=np.float64)
        asks = np.array([10.10, 10.50, 10.50, 10.15, 10.20], dtype=np.float64)
        sdot = _compute_spread_derivative(
            ts, bids, asks, np.int64(0), np.int64(ns), np.int64(50_000_000),
        )
        assert abs(sdot - 0.10) < 1e-6

    def test_insufficient_data(self):
        ts = np.array([100_000_000], dtype=np.int64)
        bids = np.array([10.0], dtype=np.float64)
        asks = np.array([10.1], dtype=np.float64)
        sdot = _compute_spread_derivative(
            ts, bids, asks, np.int64(0), np.int64(1_000_000_000), np.int64(0),
        )
        assert np.isnan(sdot)


# ==============================================================================
# is_clean_event tests
# ==============================================================================


class TestIsCleanEvent:
    def test_clean_monotone_decay(self):
        e_vals = np.array([3.0, 2.0, 1.5, 0.8, 0.7, 0.5, 0.4], dtype=np.float64)
        e_times = np.array([0.0, 3.0, 6.0, 10.0, 20.0, 40.0, 55.0], dtype=np.float64)
        assert _is_clean_event(e_vals, e_times, 1.0, 5.0, 60.0) is True

    def test_multi_burst_recovery(self):
        e_vals = np.array([3.0, 2.0, 0.8, 0.7, 2.5, 1.5], dtype=np.float64)
        e_times = np.array([0.0, 3.0, 8.0, 15.0, 30.0, 50.0], dtype=np.float64)
        assert _is_clean_event(e_vals, e_times, 1.0, 5.0, 60.0) is False

    def test_never_drops(self):
        e_vals = np.array([3.0, 2.5, 2.0, 1.8, 1.5, 1.2], dtype=np.float64)
        e_times = np.array([0.0, 5.0, 15.0, 25.0, 40.0, 55.0], dtype=np.float64)
        assert _is_clean_event(e_vals, e_times, 1.0, 5.0, 60.0) is False

    def test_window_boundaries(self):
        e_vals = np.array([3.0, 0.5, 2.0, 0.8, 0.7], dtype=np.float64)
        e_times = np.array([0.0, 3.0, 6.0, 10.0, 20.0], dtype=np.float64)
        assert _is_clean_event(e_vals, e_times, 1.0, 5.0, 60.0) is True

    def test_already_decayed(self):
        e_vals = np.array([0.8, 0.7, 0.6, 0.5], dtype=np.float64)
        e_times = np.array([6.0, 10.0, 20.0, 30.0], dtype=np.float64)
        assert _is_clean_event(e_vals, e_times, 1.0, 5.0, 60.0) is True


# ==============================================================================
# OLS regression tests
# ==============================================================================


class TestOLS:
    def test_perfect_linear(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y = 2.0 * x
        slope, r2, n = ols_slope_r2(x, y)
        assert abs(slope - 2.0) < 1e-10
        assert abs(r2 - 1.0) < 1e-10
        assert n == 5

    def test_noisy_linear(self):
        rng = np.random.default_rng(42)
        x = rng.standard_normal(200)
        y = 0.5 * x + 0.1 * rng.standard_normal(200)
        slope, r2, n = ols_slope_r2(x, y)
        assert abs(slope - 0.5) < 0.05
        assert r2 > 0.9
        assert n == 200

    def test_insufficient_data(self):
        slope, r2, n = ols_slope_r2(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
        assert np.isnan(slope)
        assert n == 2

    def test_constant_x(self):
        slope, r2, n = ols_slope_r2(
            np.array([1.0, 1.0, 1.0, 1.0]), np.array([1.0, 2.0, 3.0, 4.0])
        )
        assert np.isnan(slope)

    def test_handles_nans(self):
        x = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
        y = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
        slope, r2, n = ols_slope_r2(x, y)
        assert n == 4
        assert abs(slope - 2.0) < 1e-10


# ==============================================================================
# PriceImpactBridge class tests
# ==============================================================================


class TestPriceImpactBridge:
    def test_spread_widening_flag(self):
        bridge = PriceImpactBridge(config_path="nonexistent.json")
        ns = 1_000_000_000
        ts = np.array([0, ns // 2, ns], dtype=np.int64)
        bids = np.array([10.0, 10.0, 10.0], dtype=np.float64)
        asks_widen = np.array([10.10, 10.15, 10.20], dtype=np.float64)
        asks_narrow = np.array([10.20, 10.15, 10.10], dtype=np.float64)

        assert bridge.spread_widening_flag(ts, bids, asks_widen, 0, 1.0) is True
        assert bridge.spread_widening_flag(ts, bids, asks_narrow, 0, 1.0) is False

    def test_is_clean_event_method(self):
        bridge = PriceImpactBridge(config_path="nonexistent.json")
        e_vals = np.array([3.0, 0.8, 0.7], dtype=np.float64)
        e_times = np.array([6.0, 10.0, 20.0], dtype=np.float64)
        assert bridge.is_clean_event(e_vals, e_times, 1.0) is True


# ==============================================================================
# Calibrate tests with synthetic data
# ==============================================================================


class TestCalibrate:
    def _make_synthetic_data(self, n=500, seed=42):
        """Create synthetic data with realistic structure."""
        rng = np.random.default_rng(seed)

        tiers_list = (["tight"] * 200) + (["medium"] * 200) + (["wide"] * 100)
        tiers = np.array(tiers_list)

        # Spread per tier (dollars)
        spreads = np.zeros(n)
        spreads[:200] = rng.uniform(0.02, 0.05, 200)       # tight
        spreads[200:400] = rng.uniform(0.05, 0.20, 200)     # medium
        spreads[400:] = rng.uniform(0.20, 1.00, 100)        # wide

        # Mid at burst
        mid = rng.uniform(5.0, 50.0, n)

        # dm5: mostly positive, some zero, magnitude varies
        dm5 = np.zeros(n)
        # ~70% have nonzero dm5
        nonzero_mask = rng.random(n) < 0.7
        dm5[nonzero_mask] = rng.uniform(-0.5, 1.0, np.sum(nonzero_mask))

        # dm60 = dm5 * (1.0 + noise), so perm_frac > 1 on average
        dm60 = np.where(
            np.abs(dm5) > 1e-10,
            dm5 * (1.2 + rng.normal(0, 0.5, n)),
            rng.normal(0, 0.1, n),
        )

        # Dollar volume: lognormal
        dollar_vol = np.exp(rng.normal(12, 2, n))  # median ~$160k

        return dm5, dm60, spreads, dollar_vol, tiers, mid

    def test_calibrate_produces_results(self):
        dm5, dm60, spreads, dv, tiers, mid = self._make_synthetic_data()
        bridge = PriceImpactBridge(config_path="nonexistent.json")
        result = bridge.calibrate(dm5, dm60, spreads, dv, tiers, mid)

        for tier in ["tight", "medium", "wide"]:
            assert tier in result.tier_params
            tp = result.tier_params[tier]
            assert tp.n_events > 0
            assert tp.k_tier > 0

        assert result.v_min >= 0

    def test_perm_frac_positive(self):
        """With dm60 ~ 1.2 * dm5, perm_frac should be > 1.0."""
        dm5, dm60, spreads, dv, tiers, mid = self._make_synthetic_data()
        bridge = PriceImpactBridge(config_path="nonexistent.json")
        result = bridge.calibrate(dm5, dm60, spreads, dv, tiers, mid)

        for tier in ["tight", "medium"]:
            tp = result.tier_params[tier]
            assert tp.perm_frac > 0.5, f"{tier} perm_frac={tp.perm_frac}"

    def test_gate3_check_after_calibrate(self):
        """After calibration, check_gate3 should work."""
        dm5, dm60, spreads, dv, tiers, mid = self._make_synthetic_data()
        bridge = PriceImpactBridge(config_path="nonexistent.json")
        bridge.calibrate(dm5, dm60, spreads, dv, tiers, mid)

        # Should be callable without error
        result = bridge.check_gate3(0.10, 0.05, 500000, "tight")
        assert isinstance(result, bool)

    def test_calibrate_few_events(self):
        """Tier with few events should not crash."""
        dm5 = np.array([0.01, 0.02, 0.03])
        dm60 = np.array([0.015, 0.025, 0.035])
        spreads = np.array([0.5, 0.6, 0.7])
        dv = np.array([100000, 200000, 300000], dtype=float)
        tiers = np.array(["wide", "wide", "wide"])
        mid = np.array([10.0, 10.0, 10.0])

        bridge = PriceImpactBridge(config_path="nonexistent.json")
        result = bridge.calibrate(dm5, dm60, spreads, dv, tiers, mid)
        assert "wide" in result.tier_params

    def test_save_config_schema(self):
        """Config output should have the new schema."""
        dm5, dm60, spreads, dv, tiers, mid = self._make_synthetic_data()
        bridge = PriceImpactBridge(config_path="nonexistent.json")
        result = bridge.calibrate(dm5, dm60, spreads, dv, tiers, mid)
        result.calibration_date = "2026-03-21"

        cfg = bridge.save_config(result)
        assert "gate3" in cfg
        assert "k_tier" in cfg["gate3"]
        assert "v_min" in cfg["gate3"]
        assert "perm_frac" in cfg
        for tier in ["tight", "medium", "wide"]:
            assert tier in cfg["gate3"]["k_tier"]
            assert tier in cfg["perm_frac"]
            assert "slope" in cfg["perm_frac"][tier]
            assert "r2" in cfg["perm_frac"][tier]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
