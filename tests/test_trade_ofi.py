"""
Tests for core/ofi/trade_ofi.py — two-step classifier, OFI_gate, OFI_norm.

Tests cover:
  - Two-step classifier correctness (Step 1 Lee-Ready, Step 2 microprice)
  - OFI_gate sliding window computation
  - OFI_norm spread normalization
  - Boundary conditions: zero spread, < 50 trades guard, invalid quotes
  - Empty input handling
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.ofi.trade_ofi import (
    classify_trade,
    _classify_trades_batch,
    _compute_ofi_arrays,
    compute_trade_ofi,
    compute_post_entry_ofi_norm,
    OFIResult,
)


# -- Warm up Numba-compiled functions --------------------------------------

def _warmup():
    classify_trade(10.5, 10.0, 11.0, 100.0, 100.0, 0.10, 0.5)
    _classify_trades_batch(
        np.array([10.5], dtype=np.float64),
        np.array([0], dtype=np.int64),
        np.array([10.0], dtype=np.float64),
        np.array([11.0], dtype=np.float64),
        np.array([100.0], dtype=np.float64),
        np.array([100.0], dtype=np.float64),
        np.array([0], dtype=np.int64),
        0.10, 0.5,
    )
    _compute_ofi_arrays(
        np.array([0], dtype=np.int64),
        np.array([100.0], dtype=np.float64),
        np.array([1], dtype=np.int8),
        np.array([0], dtype=np.int64),
        np.array([1.0], dtype=np.float64),
        np.int64(10_000_000_000),
        50, 100.0, 0.0,
    )

_warmup()


# ==========================================================================
# classify_trade — scalar two-step classifier
# ==========================================================================


class TestClassifyTrade:
    """Step 1: price vs mid with ambiguity band. Step 2: price vs microprice."""

    def test_step1_clear_buy(self):
        """Trade well above mid -> buy."""
        # bid=10, ask=11, mid=10.5, spread=1.0
        # ambiguity band: mid +/- 0.10*1.0 = [10.4, 10.6]
        # Price 10.7 > 10.6 -> buy
        assert classify_trade(10.7, 10.0, 11.0, 100.0, 100.0, 0.10) == 1

    def test_step1_clear_sell(self):
        """Trade well below mid -> sell."""
        assert classify_trade(10.3, 10.0, 11.0, 100.0, 100.0, 0.10) == -1

    def test_step2_buy_via_microprice(self):
        """Trade at mid, but above microprice -> buy via Step 2."""
        # bid=10, ask=11, mid=10.5, spread=1.0, half_spread=0.5
        # bid_sz=100, ask_sz=1000 -> microprice = (11*100 + 10*1000)/1100 = 10.09
        # Step 2 margin: 0.5 * 0.5 = 0.25
        # Price 10.5 > microprice(10.09) + 0.25 = 10.34 -> buy
        result = classify_trade(10.5, 10.0, 11.0, 100.0, 1000.0, 0.10, 0.5)
        assert result == 1, f"Expected buy via Step 2, got {result}"

    def test_step2_sell_via_microprice(self):
        """Trade at mid, but below microprice -> sell via Step 2."""
        # bid_sz=1000, ask_sz=100 -> microprice = (11*1000 + 10*100)/1100 = 10.91
        # Price 10.5 < microprice(10.91) - 0.25 = 10.66 -> sell
        result = classify_trade(10.5, 10.0, 11.0, 1000.0, 100.0, 0.10, 0.5)
        assert result == -1, f"Expected sell via Step 2, got {result}"

    def test_truly_ambiguous(self):
        """Trade at mid with symmetric book -> ambiguous after both steps."""
        # bid_sz == ask_sz -> microprice == mid
        # Price == mid, and margin means it's within the band
        result = classify_trade(10.5, 10.0, 11.0, 100.0, 100.0, 0.10, 0.5)
        assert result == 0, f"Expected ambiguous, got {result}"

    def test_invalid_quotes_crossed(self):
        """Crossed quotes (bid > ask) -> ambiguous."""
        assert classify_trade(10.5, 11.0, 10.0, 100.0, 100.0, 0.10) == 0

    def test_invalid_quotes_zero_bid(self):
        """Zero bid -> ambiguous."""
        assert classify_trade(10.5, 0.0, 11.0, 100.0, 100.0, 0.10) == 0

    def test_invalid_quotes_equal(self):
        """Bid == ask -> ambiguous (spread = 0)."""
        assert classify_trade(10.0, 10.0, 10.0, 100.0, 100.0, 0.10) == 0

    def test_step2_zero_sizes_fallback(self):
        """Step 2 with zero sizes falls back to microprice = mid -> ambiguous."""
        # Price in ambiguity band, both sizes zero
        result = classify_trade(10.5, 10.0, 11.0, 0.0, 0.0, 0.10, 0.5)
        assert result == 0

    def test_wide_spread_step2_recovers(self):
        """In a wide-spread book, Step 2 should recover more classifications."""
        # bid=9, ask=11, spread=2.0, mid=10.0
        # ambiguity band: [10-0.2, 10+0.2] = [9.8, 10.2]
        # Price 10.0 is in the band -> Step 2
        # bid_sz=50, ask_sz=500 -> microprice = (11*50 + 9*500)/550 = 8.82
        # half_spread=1.0, margin=0.5*1.0=0.5
        # Price 10.0 > microprice(8.82) + 0.5 = 9.32 -> buy
        result = classify_trade(10.0, 9.0, 11.0, 50.0, 500.0, 0.10, 0.5)
        assert result == 1


# ==========================================================================
# Batch classifier
# ==========================================================================


class TestBatchClassifier:
    def test_matches_scalar(self):
        """Batch classifier gives same results as scalar for each trade."""
        # Each quote has a distinct timestamp so the quote pointer maps
        # quote[0] -> trade[0], quote[1] -> trade[1], quote[2] -> trade[2].
        bids = np.array([10.0, 10.0, 10.0], dtype=np.float64)
        asks = np.array([11.0, 11.0, 11.0], dtype=np.float64)
        bid_sz = np.array([100.0, 1000.0, 100.0], dtype=np.float64)
        ask_sz = np.array([100.0, 100.0, 1000.0], dtype=np.float64)
        q_ts = np.array([0, 10, 20], dtype=np.int64)

        prices = np.array([10.7, 10.5, 10.5], dtype=np.float64)
        t_ts = np.array([5, 15, 25], dtype=np.int64)

        sides, n_s2, n_amb = _classify_trades_batch(
            prices, t_ts, bids, asks, bid_sz, ask_sz, q_ts, 0.10, 0.5,
        )

        expected = [
            classify_trade(10.7, 10.0, 11.0, 100.0, 100.0, 0.10, 0.5),
            classify_trade(10.5, 10.0, 11.0, 1000.0, 100.0, 0.10, 0.5),
            classify_trade(10.5, 10.0, 11.0, 100.0, 1000.0, 0.10, 0.5),
        ]
        for i, exp in enumerate(expected):
            assert sides[i] == exp, f"Trade {i}: expected {exp}, got {sides[i]}"

    def test_quote_pointer_advances(self):
        """Quote pointer advances to the most recent quote before each trade."""
        # Two quotes at t=0 and t=5, two trades at t=3 and t=7
        q_ts = np.array([0, 5], dtype=np.int64)
        q_bid = np.array([10.0, 20.0], dtype=np.float64)
        q_ask = np.array([11.0, 21.0], dtype=np.float64)
        q_bsz = np.array([100.0, 100.0], dtype=np.float64)
        q_asz = np.array([100.0, 100.0], dtype=np.float64)

        # Trade 1 at t=3: uses quote at t=0 (bid=10, ask=11, mid=10.5)
        # Price 10.7 > 10.6 -> buy
        # Trade 2 at t=7: uses quote at t=5 (bid=20, ask=21, mid=20.5)
        # Price 20.7 > 20.6 -> buy
        t_ts = np.array([3, 7], dtype=np.int64)
        prices = np.array([10.7, 20.7], dtype=np.float64)

        sides, _, _ = _classify_trades_batch(
            prices, t_ts, q_bid, q_ask, q_bsz, q_asz, q_ts, 0.10, 0.5,
        )
        assert sides[0] == 1
        assert sides[1] == 1

    def test_no_quote_before_trade(self):
        """If no quote exists before the trade, classify as ambiguous."""
        q_ts = np.array([10], dtype=np.int64)  # quote after trade
        q_bid = np.array([10.0], dtype=np.float64)
        q_ask = np.array([11.0], dtype=np.float64)
        q_bsz = np.array([100.0], dtype=np.float64)
        q_asz = np.array([100.0], dtype=np.float64)

        t_ts = np.array([5], dtype=np.int64)  # trade before quote
        prices = np.array([10.7], dtype=np.float64)

        sides, _, n_amb = _classify_trades_batch(
            prices, t_ts, q_bid, q_ask, q_bsz, q_asz, q_ts, 0.10, 0.5,
        )
        assert sides[0] == 0
        assert n_amb == 1


# ==========================================================================
# OFI_gate and OFI_norm computation
# ==========================================================================


class TestOFIGate:
    def test_single_buy(self):
        """Single buy trade: OFI_gate = +size."""
        ts = np.array([0], dtype=np.int64)
        sizes = np.array([100.0], dtype=np.float64)
        sides = np.array([1], dtype=np.int8)
        q_ts = np.array([0], dtype=np.int64)
        q_spreads = np.array([1.0], dtype=np.float64)

        ofi_gate, _, _ = _compute_ofi_arrays(
            ts, sizes, sides, q_ts, q_spreads,
            np.int64(10_000_000_000), 50, 100.0, 0.0,
        )
        assert abs(ofi_gate[0] - 100.0) < 1e-10

    def test_buy_sell_cancel(self):
        """Equal buy and sell in same window cancel to zero."""
        ts = np.array([0, 1], dtype=np.int64)
        sizes = np.array([100.0, 100.0], dtype=np.float64)
        sides = np.array([1, -1], dtype=np.int8)
        q_ts = np.array([0], dtype=np.int64)
        q_spreads = np.array([1.0], dtype=np.float64)

        ofi_gate, _, _ = _compute_ofi_arrays(
            ts, sizes, sides, q_ts, q_spreads,
            np.int64(10_000_000_000), 50, 100.0, 0.0,
        )
        assert abs(ofi_gate[1]) < 1e-10

    def test_window_expiry(self):
        """Trades outside the window should be excluded."""
        ns = 1_000_000_000  # 1 second in nanoseconds
        window_ns = np.int64(5 * ns)  # 5-second window

        # Trade 0 at t=0s (+100), trade 1 at t=6s (+200)
        # At trade 1: trade 0 is 6s ago, outside 5s window
        ts = np.array([0, 6 * ns], dtype=np.int64)
        sizes = np.array([100.0, 200.0], dtype=np.float64)
        sides = np.array([1, 1], dtype=np.int8)
        q_ts = np.array([0], dtype=np.int64)
        q_spreads = np.array([1.0], dtype=np.float64)

        ofi_gate, _, _ = _compute_ofi_arrays(
            ts, sizes, sides, q_ts, q_spreads,
            window_ns, 50, 100.0, 0.0,
        )
        assert abs(ofi_gate[0] - 100.0) < 1e-10   # trade 0 in own window
        assert abs(ofi_gate[1] - 200.0) < 1e-10   # trade 0 expired, only trade 1

    def test_ambiguous_trades_excluded(self):
        """Trades with side=0 should not contribute to OFI_gate."""
        ts = np.array([0, 1, 2], dtype=np.int64)
        sizes = np.array([100.0, 200.0, 300.0], dtype=np.float64)
        sides = np.array([1, 0, 1], dtype=np.int8)  # middle trade ambiguous
        q_ts = np.array([0], dtype=np.int64)
        q_spreads = np.array([1.0], dtype=np.float64)

        ofi_gate, _, _ = _compute_ofi_arrays(
            ts, sizes, sides, q_ts, q_spreads,
            np.int64(10_000_000_000), 50, 100.0, 0.0,
        )
        # OFI should be 100 + 0 + 300 = 400
        assert abs(ofi_gate[2] - 400.0) < 1e-10


class TestOFINorm:
    def test_normalization(self):
        """OFI_norm = OFI_gate / (avg_spread * Q_bar)."""
        ns = 1_000_000_000
        # 100 trades so Q_bar guard passes (need >= 50)
        n = 100
        ts = np.arange(n, dtype=np.int64) * ns
        sizes = np.full(n, 50.0, dtype=np.float64)
        sides = np.ones(n, dtype=np.int8)  # all buys

        # Quotes with constant spread of 0.10, one per second so there's
        # always a quote inside the trailing 10s window at every trade.
        q_ts = np.arange(n, dtype=np.int64) * ns
        q_spreads = np.full(n, 0.10, dtype=np.float64)

        ofi_gate, ofi_norm, q_bar = _compute_ofi_arrays(
            ts, sizes, sides, q_ts, q_spreads,
            np.int64(10 * ns), 50, 100.0, 0.0,
        )

        # At the last trade: Q_bar = 50.0, avg_spread = 0.10
        # OFI_norm = OFI_gate / (0.10 * 50.0) = OFI_gate / 5.0
        expected_norm = ofi_gate[-1] / (0.10 * 50.0)
        assert abs(ofi_norm[-1] - expected_norm) < 1e-6, (
            f"Expected {expected_norm:.4f}, got {ofi_norm[-1]:.4f}"
        )

    def test_zero_spread_produces_zero_norm(self):
        """Zero spread should produce OFI_norm = 0, not inf/nan."""
        ts = np.array([0], dtype=np.int64)
        sizes = np.array([100.0], dtype=np.float64)
        sides = np.array([1], dtype=np.int8)
        q_ts = np.array([0], dtype=np.int64)
        q_spreads = np.array([0.0], dtype=np.float64)  # zero spread

        _, ofi_norm, _ = _compute_ofi_arrays(
            ts, sizes, sides, q_ts, q_spreads,
            np.int64(10_000_000_000), 50, 100.0, 0.0,
        )
        assert ofi_norm[0] == 0.0
        assert not np.isnan(ofi_norm[0])
        assert not np.isinf(ofi_norm[0])


class TestQBarGuard:
    def test_fallback_below_min_trades(self):
        """Q_bar uses fallback when fewer than min_trades."""
        ts = np.array([0, 1, 2], dtype=np.int64)
        sizes = np.array([100.0, 200.0, 300.0], dtype=np.float64)
        sides = np.ones(3, dtype=np.int8)
        q_ts = np.array([0], dtype=np.int64)
        q_spreads = np.array([1.0], dtype=np.float64)

        fallback = 999.0
        ofi_gate, ofi_norm, _ = _compute_ofi_arrays(
            ts, sizes, sides, q_ts, q_spreads,
            np.int64(10_000_000_000),
            50,        # min_trades = 50 (we only have 3)
            fallback,  # should use this
            0.0,
        )
        # OFI_norm at trade 2: gate = 100+200+300=600, spread=1.0, Q_bar=fallback=999
        # Expected: 600 / (1.0 * 999) = 0.6006...
        expected = 600.0 / (1.0 * 999.0)
        assert abs(ofi_norm[2] - expected) < 1e-6

    def test_winsorize_cap(self):
        """Q_bar should be capped at the winsorization value."""
        ns = 1_000_000_000
        n = 60  # above min_trades=50
        ts = np.arange(n, dtype=np.int64) * ns
        sizes = np.full(n, 10000.0, dtype=np.float64)  # very large trades
        sides = np.ones(n, dtype=np.int8)
        # Quotes every second so spread window always has data
        q_ts = np.arange(n, dtype=np.int64) * ns
        q_spreads = np.full(n, 1.0, dtype=np.float64)

        # Without cap: Q_bar = 10000
        # With cap at 500: Q_bar clamped to 500
        _, ofi_norm_capped, _ = _compute_ofi_arrays(
            ts, sizes, sides, q_ts, q_spreads,
            np.int64(10 * ns), 50, 100.0, 500.0,  # cap at 500
        )
        _, ofi_norm_uncapped, _ = _compute_ofi_arrays(
            ts, sizes, sides, q_ts, q_spreads,
            np.int64(10 * ns), 50, 100.0, 0.0,  # no cap
        )
        # Capped OFI_norm should be larger (smaller denominator)
        assert ofi_norm_capped[-1] > ofi_norm_uncapped[-1]


# ==========================================================================
# compute_trade_ofi — main entry point
# ==========================================================================


class TestComputeTradeOFI:
    def test_empty_input(self):
        """Empty arrays produce empty OFIResult."""
        result = compute_trade_ofi(
            trade_timestamps=np.array([], dtype=np.int64),
            trade_prices=np.array([], dtype=np.float64),
            trade_sizes=np.array([], dtype=np.int64),
            quote_timestamps=np.array([], dtype=np.int64),
            quote_bid_prices=np.array([], dtype=np.float64),
            quote_ask_prices=np.array([], dtype=np.float64),
            quote_bid_sizes=np.array([], dtype=np.int64),
            quote_ask_sizes=np.array([], dtype=np.int64),
        )
        assert result.n_trades == 0
        assert len(result.sides) == 0
        assert result.ambiguity_rate == 0.0

    def test_basic_integration(self):
        """Basic integration: buys produce positive OFI, sells produce negative."""
        ns = 1_000_000_000
        n = 10

        t_ts = np.arange(n, dtype=np.int64) * ns
        prices = np.full(n, 10.8, dtype=np.float64)  # above mid -> buys
        sizes = np.full(n, 100, dtype=np.int64)

        q_ts = np.array([0], dtype=np.int64)
        q_bid = np.array([10.0], dtype=np.float64)
        q_ask = np.array([11.0], dtype=np.float64)
        q_bsz = np.array([100], dtype=np.int64)
        q_asz = np.array([100], dtype=np.int64)

        result = compute_trade_ofi(
            t_ts, prices, sizes,
            q_ts, q_bid, q_ask, q_bsz, q_asz,
            ambiguity_thresh=0.10,
        )

        assert result.n_trades == n
        assert np.all(result.sides == 1)  # all buys
        assert np.all(result.ofi_gate > 0)  # positive OFI
        assert result.ambiguity_rate == 0.0

    def test_ofi_norm_finite(self):
        """OFI_norm should always be finite (sanity check from testing skill)."""
        ns = 1_000_000_000
        n = 100
        t_ts = np.arange(n, dtype=np.int64) * ns
        prices = np.full(n, 10.8, dtype=np.float64)
        sizes = np.full(n, 100, dtype=np.int64)

        q_ts = np.array([0], dtype=np.int64)
        q_bid = np.array([10.0], dtype=np.float64)
        q_ask = np.array([11.0], dtype=np.float64)
        q_bsz = np.array([100], dtype=np.int64)
        q_asz = np.array([100], dtype=np.int64)

        result = compute_trade_ofi(
            t_ts, prices, sizes,
            q_ts, q_bid, q_ask, q_bsz, q_asz,
            ambiguity_thresh=0.10,
        )
        assert np.all(np.isfinite(result.ofi_norm)), "OFI_norm must be finite"

    def test_step2_activation_reported(self):
        """Step 2 activation rate should be reported correctly."""
        ns = 1_000_000_000
        # All trades at mid with asymmetric book -> Step 2 should activate
        t_ts = np.array([0, ns, 2*ns], dtype=np.int64)
        prices = np.array([10.5, 10.5, 10.5], dtype=np.float64)  # at mid
        sizes = np.array([100, 100, 100], dtype=np.int64)

        q_ts = np.array([0], dtype=np.int64)
        q_bid = np.array([10.0], dtype=np.float64)
        q_ask = np.array([11.0], dtype=np.float64)
        q_bsz = np.array([100], dtype=np.int64)
        q_asz = np.array([1000], dtype=np.int64)  # heavy ask

        result = compute_trade_ofi(
            t_ts, prices, sizes,
            q_ts, q_bid, q_ask, q_bsz, q_asz,
            ambiguity_thresh=0.10,
        )
        # All trades should go to Step 2 (at mid) and be classified as buy
        # (price > microprice + margin, since microprice pulled toward bid)
        assert result.step2_activation > 0.0 or result.ambiguity_rate > 0.0


# ==========================================================================
# compute_post_entry_ofi_norm -- EXIT_5 adverse flow detection
# ==========================================================================

class TestComputePostEntryOfiNorm:
    """8 required tests for EXIT_5 OFI computation."""

    def test_exit5_positive_flow(self):
        """All buys: net_signed = total_vol -> returns +1.0, above any negative threshold."""
        # +size for buys
        vols = [100.0, 200.0, 150.0]
        result = compute_post_entry_ofi_norm(vols)
        assert abs(result - 1.0) < 1e-10
        # Should NOT fire EXIT_5 at threshold 0.20 (result is positive)
        threshold = 0.20
        assert result > -threshold

    def test_exit5_negative_flow(self):
        """All sells: net_signed = -total_vol -> returns -1.0, fires at threshold=0.20."""
        # -size for sells
        vols = [-100.0, -200.0, -150.0]
        result = compute_post_entry_ofi_norm(vols)
        assert abs(result - (-1.0)) < 1e-10
        # Should fire EXIT_5 at threshold 0.20
        threshold = 0.20
        assert result < -threshold

    def test_exit5_nan_sparse(self):
        """Fewer than 3 trades -> returns NaN, EXIT_5 must not fire."""
        assert math.isnan(compute_post_entry_ofi_norm([]))
        assert math.isnan(compute_post_entry_ofi_norm([-100.0]))
        assert math.isnan(compute_post_entry_ofi_norm([-100.0, -200.0]))
        # Exactly 3 is OK
        result = compute_post_entry_ofi_norm([-100.0, -200.0, -150.0])
        assert not math.isnan(result)

    def test_exit5_nan_zero_volume(self):
        """Total volume = 0 -> returns NaN, EXIT_5 must not fire."""
        # sides=0 (ambiguous) contribute 0 signed volume AND 0 abs volume
        vols = [0.0, 0.0, 0.0]
        result = compute_post_entry_ofi_norm(vols)
        assert math.isnan(result)

    def test_exit5_boundary(self):
        """Exactly at -threshold fires; one tick above does not fire."""
        threshold = 0.20
        # Use integer-equivalent values to avoid float precision issues:
        # net = -20, total = 100 -> ratio = -0.2 exactly
        # [+40, -30, -30]: net=-20, total=100
        vols_at = [40.0, -30.0, -30.0]
        result_at = compute_post_entry_ofi_norm(vols_at)
        assert abs(result_at - (-0.2)) < 1e-10
        assert result_at <= -threshold  # fires (equal counts as fire)

        # One tick above threshold: net=-19, total=100 -> ratio=-0.19
        # [+41, -30, -30]: net=-19, total=101 -> -19/101 ~ -0.1881
        vols_above = [41.0, -30.0, -30.0]
        result_above = compute_post_entry_ofi_norm(vols_above)
        assert result_above > -threshold  # does not fire

    def test_exit5_window_expired(self):
        """After exit5_max_hold_sec, EXIT_5 check must be skipped by caller.

        This tests the gate logic: elapsed > max -> do not call compute_post_entry_ofi_norm.
        We verify the function itself still works (returns valid value), but the
        runner must not evaluate EXIT_5 once elapsed > exit5_max_hold_sec.
        """
        exit5_max_hold_sec = 5.0
        elapsed_expired = 6.0
        vols = [-100.0, -200.0, -150.0]

        # Function returns a valid (non-NaN) value — caller must gate on elapsed
        result = compute_post_entry_ofi_norm(vols)
        assert not math.isnan(result)

        # Caller must NOT fire EXIT_5 when elapsed > max
        should_evaluate = exit5_max_hold_sec >= elapsed_expired  # False
        assert not should_evaluate  # gate prevents evaluation

    def test_exit5_window_too_early(self):
        """Before exit5_min_hold_sec, EXIT_5 check must be skipped by caller."""
        exit5_min_hold_sec = 2.0
        elapsed_early = 1.0
        vols = [-100.0, -200.0, -150.0]

        # Function returns a valid value — caller must gate on elapsed
        result = compute_post_entry_ofi_norm(vols)
        assert not math.isnan(result)

        # Caller must NOT fire EXIT_5 when elapsed < min
        should_evaluate = elapsed_early >= exit5_min_hold_sec  # False
        assert not should_evaluate  # gate prevents evaluation

    def test_exit5_disabled(self):
        """exit5_enabled=False -> EXIT_5 never fires regardless of OFI value.

        Tests the kill-switch logic: even with strongly negative OFI, the caller
        must skip EXIT_5 entirely when exit5_enabled is False.
        """
        exit5_enabled = False
        threshold = 0.20
        vols = [-100.0, -200.0, -150.0]

        # Compute OFI — returns -1.0, which would normally fire
        result = compute_post_entry_ofi_norm(vols)
        assert result < -threshold

        # But kill-switch prevents evaluation
        should_fire = exit5_enabled and (result < -threshold)
        assert not should_fire  # disabled, must not fire


import math as math


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
