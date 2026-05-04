"""
Unit tests for core/sizing/position_sizer.py — Phase G

All 9 required test cases as specified in the Phase G spec.
"""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.sizing.position_sizer import PositionSizer


# ── Helpers ─────────────────────────────────────────────────────────────────


def make_sizer(equity=10_000.0, cap=3_000.0) -> PositionSizer:
    return PositionSizer(account_equity=equity, max_pos_cap=cap)


# ── Tests ────────────────────────────────────────────────────────────────────


def test_s_floor():
    """S never drops below 0.25 regardless of inputs."""
    ps = make_sizer()
    # E_at_entry well below EXIT2_THRESHOLD — very negative E_margin
    s = ps.compute_s(E_at_entry=0.5, lambda_sell=0.9, lambda_total=1.0, burst_age_sec=60.0)
    assert s >= 0.25, f"S={s} below floor 0.25"
    # All penalty factors at max
    s2 = ps.compute_s(E_at_entry=0.0, lambda_sell=1.0, lambda_total=1.0, burst_age_sec=100.0)
    assert s2 >= 0.25


def test_s_ceiling():
    """S = 1.0 when E_margin >= 0.50, sell_ratio <= 0.45, burst_age <= 15."""
    ps = make_sizer()
    # E_margin = (2.4 - 1.2) / 2.4 = 0.5 → S_e = clip(0.5/0.5, 0.25, 1.0) = 1.0
    # sell_ratio = 0.2 / 1.0 = 0.20 <= 0.45 → S_s = 1.0
    # burst_age = 10 <= 15 → S_a = 1.0
    s = ps.compute_s(E_at_entry=2.4, lambda_sell=0.2, lambda_total=1.0, burst_age_sec=10.0)
    assert math.isclose(s, 1.0), f"Expected S=1.0, got {s}"


def test_s_multiplicative():
    """S_e * S_s * S_a compounds correctly — late + contested + low E hits floor."""
    ps = make_sizer()
    # E_margin = (1.44 - 1.2) / 1.44 = 0.1667 → S_e = clip(0.1667/0.5, .25, 1.0) = 0.333
    # sell_ratio = 0.5 → S_s = 0.75
    # burst_age = 40 → S_a = 0.50
    # raw = 0.333 * 0.75 * 0.50 = 0.125 < 0.25 → S = 0.25 (floor)
    s = ps.compute_s(E_at_entry=1.44, lambda_sell=0.5, lambda_total=1.0, burst_age_sec=40.0)
    assert s == 0.25, f"Expected floor 0.25 from triple penalty, got {s}"

    # Partial penalty: S_s only
    # E_margin = (2.4-1.2)/2.4 = 0.5 → S_e = 1.0
    # sell_ratio = 0.5 → S_s = 0.75
    # burst_age = 5 → S_a = 1.0
    # raw = 1.0 * 0.75 * 1.0 = 0.75
    s2 = ps.compute_s(E_at_entry=2.4, lambda_sell=0.5, lambda_total=1.0, burst_age_sec=5.0)
    assert math.isclose(s2, 0.75), f"Expected S=0.75, got {s2}"


def test_cap_not_binding():
    """When half_kelly_size < cap, regime = 'half_kelly', size = equity * 0.079 * S."""
    # equity=10000, cap=3000, half_kelly=0.079, S=1.0
    # half_kelly_size = 10000 * 0.079 * 1.0 = 790 < 3000 → not binding
    ps = make_sizer(equity=10_000.0, cap=3_000.0)
    s = ps.compute_s(E_at_entry=2.4, lambda_sell=0.2, lambda_total=1.0, burst_age_sec=10.0)
    assert math.isclose(s, 1.0)
    size = ps.compute_size(s)
    assert ps.get_regime() == "half_kelly"
    assert math.isclose(size, 10_000.0 * 0.079 * 1.0, rel_tol=1e-9)


def test_cap_binding():
    """When half_kelly_size > cap, regime = 'scaled_kelly', scale in [0.040, 0.079]."""
    # equity=1_000_000, cap=3000, half_kelly=0.079, S=1.0
    # half_kelly_size = 1_000_000 * 0.079 = 79_000 >> 3_000 → cap binding
    # scale = clip(3000 / (1_000_000 * 0.079), 0.040, 0.079)
    #       = clip(0.03797, 0.040, 0.079) = 0.040 (floor)
    ps = PositionSizer(account_equity=1_000_000.0, max_pos_cap=3_000.0)
    size = ps.compute_size(1.0)
    assert ps.get_regime() == "scaled_kelly"
    # scale is clipped to quarter_kelly floor
    expected = 1_000_000.0 * 0.040 * 1.0
    assert math.isclose(size, expected, rel_tol=1e-9)


def test_relative_sizing_preserved():
    """At same equity/cap, S=0.25 trade is exactly 0.25x the size of S=1.0 trade."""
    ps = make_sizer(equity=10_000.0, cap=3_000.0)
    size_full = ps.compute_size(1.0)
    size_min = ps.compute_size(0.25)
    assert math.isclose(size_min, size_full * 0.25, rel_tol=1e-9), (
        f"Relative sizing broken: S=0.25 gave {size_min}, expected {size_full * 0.25}"
    )


def test_scale_floor():
    """Scale never drops below QUARTER_KELLY even at very small cap."""
    # extreme: cap = 1 dollar, equity = 1_000_000
    # raw scale = 1 / (1_000_000 * 0.079) ≈ 0.0000127 << 0.040
    # scale should be clipped to 0.040
    ps = PositionSizer(account_equity=1_000_000.0, max_pos_cap=1.0)
    size = ps.compute_size(1.0)
    assert ps.get_regime() == "scaled_kelly"
    # size = equity * quarter_kelly * S = 1_000_000 * 0.040 * 1.0 = 40_000
    assert math.isclose(size, 1_000_000.0 * 0.040, rel_tol=1e-9)


def test_equity_update():
    """update_equity() changes subsequent size computations correctly."""
    ps = make_sizer(equity=10_000.0, cap=50_000.0)
    size_before = ps.compute_size(1.0)
    assert math.isclose(size_before, 10_000.0 * 0.079)

    ps.update_equity(20_000.0)
    size_after = ps.compute_size(1.0)
    assert math.isclose(size_after, 20_000.0 * 0.079)
    assert math.isclose(size_after, 2.0 * size_before, rel_tol=1e-9)


def test_zero_lambda_total():
    """No division by zero when lambda_total = 0 — returns S_s = 1.0 (neutral)."""
    ps = make_sizer()
    # lambda_total = 0 → sell_ratio treated as 0.0 → S_s = 1.0 (no penalty)
    # E_at_entry=2.4 → S_e=1.0, burst_age=5 → S_a=1.0
    s = ps.compute_s(E_at_entry=2.4, lambda_sell=0.0, lambda_total=0.0, burst_age_sec=5.0)
    assert math.isclose(s, 1.0), f"Expected S=1.0 with lambda_total=0, got {s}"
