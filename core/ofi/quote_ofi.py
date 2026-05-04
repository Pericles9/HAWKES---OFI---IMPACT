"""
Quote-based OFI signals: microprice, quote imbalance, persistence filter.

Vectorized; no state. These are confirming signals -- trade OFI is primary.

Dependencies: None.
"""
from __future__ import annotations

import numpy as np
from numba import njit


# -- Scalar functions (hot path / live) ------------------------------------


@njit(cache=True)
def compute_microprice(
    bid_px: float, ask_px: float, bid_sz: float, ask_sz: float,
) -> float:
    """Size-weighted mid: m_w = (P_ask * Q_bid + P_bid * Q_ask) / (Q_bid + Q_ask).

    Returns simple mid if both sizes are zero (guard for thin pre-market books).
    """
    total = bid_sz + ask_sz
    if total <= 0.0:
        return (bid_px + ask_px) / 2.0
    return (ask_px * bid_sz + bid_px * ask_sz) / total


@njit(cache=True)
def compute_quote_imbalance(bid_sz: float, ask_sz: float) -> float:
    """QI = (Q_bid - Q_ask) / (Q_bid + Q_ask), in [-1, 1].

    Returns 0.0 if both sizes are zero.
    """
    total = bid_sz + ask_sz
    if total <= 0.0:
        return 0.0
    return (bid_sz - ask_sz) / total


# -- Vectorized array functions (calibration / batch) ----------------------


def compute_microprice_array(
    bid_prices: np.ndarray,
    ask_prices: np.ndarray,
    bid_sizes: np.ndarray,
    ask_sizes: np.ndarray,
) -> np.ndarray:
    """Vectorized microprice over arrays. Returns float64 array."""
    b = bid_sizes.astype(np.float64)
    a = ask_sizes.astype(np.float64)
    total = b + a
    valid = total > 0
    mp = np.empty(len(total), dtype=np.float64)
    mp[valid] = (
        ask_prices[valid] * b[valid] + bid_prices[valid] * a[valid]
    ) / total[valid]
    mp[~valid] = (bid_prices[~valid] + ask_prices[~valid]) / 2.0
    return mp


def compute_quote_imbalance_array(
    bid_sizes: np.ndarray,
    ask_sizes: np.ndarray,
) -> np.ndarray:
    """Vectorized QI over arrays. Returns float64 array in [-1, 1]."""
    b = bid_sizes.astype(np.float64)
    a = ask_sizes.astype(np.float64)
    total = b + a
    valid = total > 0
    qi = np.zeros(len(total), dtype=np.float64)
    qi[valid] = (b[valid] - a[valid]) / total[valid]
    return qi


# -- Persistence filter ----------------------------------------------------


@njit(cache=True)
def _persistence_filter_core(
    qi_values: np.ndarray,
    threshold: float,
    min_consecutive: int,
) -> np.ndarray:
    """Causal persistence filter for QI.

    At each quote update, counts consecutive same-sign updates ending at
    that point. Only outputs QI once the run reaches min_consecutive length.

    Args:
        qi_values: float64 QI series
        threshold: magnitude threshold for considering QI as directional
        min_consecutive: minimum consecutive same-sign updates required

    Returns:
        float64 array: filtered QI (zeroed where persistence not met)
    """
    n = len(qi_values)
    result = np.zeros(n, dtype=np.float64)

    run_sign = 0
    run_count = 0

    for i in range(n):
        qi = qi_values[i]
        if qi > threshold:
            current_sign = 1
        elif qi < -threshold:
            current_sign = -1
        else:
            current_sign = 0

        if current_sign != 0 and current_sign == run_sign:
            run_count += 1
        elif current_sign != 0:
            run_sign = current_sign
            run_count = 1
        else:
            run_sign = 0
            run_count = 0

        if run_count >= min_consecutive:
            result[i] = qi

    return result


def apply_persistence_filter(
    qi_series: np.ndarray,
    min_consecutive: int = 3,
    threshold: float = 0.0,
) -> np.ndarray:
    """Filter QI: require min_consecutive same-sign updates to count as signal.

    In a fast market, 3 updates may span 20ms; in a slow market 300ms.
    The filter adapts to market pace naturally.

    Args:
        qi_series: QI values in [-1, 1]
        min_consecutive: minimum consecutive same-sign updates (default 3)
        threshold: QI magnitude threshold for directionality (default 0.0)

    Returns:
        Filtered QI array (zeroed where persistence not met)
    """
    return _persistence_filter_core(
        qi_series.astype(np.float64),
        float(threshold),
        int(min_consecutive),
    )
