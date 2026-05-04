"""
Position Sizer — Phase G

Computes cap-aware Kelly-scaled position size using a three-factor entry
quality score S.

Entry quality score S:
    E_margin   = (E_at_entry - 1.2) / E_at_entry
    sell_ratio = lambda_sell_at_entry / lambda_total_at_entry
    burst_age  = seconds since T_event

    S_e = clip(E_margin / 0.50, 0.25, 1.0)
    S_s = 0.75 if sell_ratio > 0.45 else 1.0
    S_a = 0.50 if burst_age > 30 else (0.75 if burst_age > 15 else 1.0)

    S   = max(0.25, S_e * S_s * S_a)

Cap-aware Kelly scaling:
    half_kelly_size = account_equity * HALF_KELLY * S

    if half_kelly_size <= max_pos_cap:
        position_size = half_kelly_size          # regime: 'half_kelly'
    else:
        scale = clip(max_pos_cap / (account_equity * HALF_KELLY),
                     QUARTER_KELLY, HALF_KELLY)
        position_size = account_equity * scale * S  # regime: 'scaled_kelly'
"""
from __future__ import annotations

import math


class PositionSizer:
    """Cap-aware Kelly position sizer with entry quality scoring.

    Parameters
    ----------
    account_equity : float
        Current account equity in dollars.
    max_pos_cap : float
        Maximum dollar position size (hard cap).
    half_kelly : float
        Half-Kelly fraction of equity (default 0.079).
    quarter_kelly : float
        Quarter-Kelly floor fraction (default 0.040).
    """

    # EXIT_2 threshold used in E_margin formula
    EXIT2_THRESHOLD: float = 1.2
    # Sell-ratio threshold for S_s penalty
    SELL_RATIO_THRESHOLD: float = 0.45
    # Burst-age thresholds (seconds)
    BURST_AGE_LONG: float = 30.0
    BURST_AGE_MED: float = 15.0

    def __init__(
        self,
        account_equity: float,
        max_pos_cap: float,
        half_kelly: float = 0.079,
        quarter_kelly: float = 0.040,
    ) -> None:
        if account_equity <= 0:
            raise ValueError(f"account_equity must be positive, got {account_equity}")
        if max_pos_cap <= 0:
            raise ValueError(f"max_pos_cap must be positive, got {max_pos_cap}")
        if not (0 < quarter_kelly <= half_kelly):
            raise ValueError(
                f"Must have 0 < quarter_kelly <= half_kelly, "
                f"got quarter_kelly={quarter_kelly}, half_kelly={half_kelly}"
            )
        self._equity = float(account_equity)
        self._max_pos_cap = float(max_pos_cap)
        self._half_kelly = float(half_kelly)
        self._quarter_kelly = float(quarter_kelly)
        self._last_regime: str = "half_kelly"

    # ── Public interface ────────────────────────────────────────────────

    def compute_s(
        self,
        E_at_entry: float,
        lambda_sell: float,
        lambda_total: float,
        burst_age_sec: float,
    ) -> float:
        """Return entry quality score S in [0.25, 1.0].

        Parameters
        ----------
        E_at_entry : float
            Normalized Hawkes intensity at entry.
        lambda_sell : float
            Sell-side Hawkes intensity at entry.
        lambda_total : float
            Total Hawkes intensity at entry (buy + sell).
        burst_age_sec : float
            Seconds elapsed since T_event fired.
        """
        # S_e — E_margin factor
        if E_at_entry <= 0:
            e_margin = 0.0
        else:
            e_margin = (E_at_entry - self.EXIT2_THRESHOLD) / E_at_entry
        s_e = float(_clip(e_margin / 0.50, 0.25, 1.0))

        # S_s — sell-ratio factor (neutral when lambda_total is zero)
        if lambda_total <= 0:
            sell_ratio = 0.0
        else:
            sell_ratio = lambda_sell / lambda_total
        s_s = 0.75 if sell_ratio > self.SELL_RATIO_THRESHOLD else 1.0

        # S_a — burst-age factor
        if burst_age_sec > self.BURST_AGE_LONG:
            s_a = 0.50
        elif burst_age_sec > self.BURST_AGE_MED:
            s_a = 0.75
        else:
            s_a = 1.0

        return max(0.25, s_e * s_s * s_a)

    def compute_size(self, S: float) -> float:
        """Return dollar position size for entry quality score S.

        Updates internal regime state (retrievable via get_regime()).
        """
        half_kelly_size = self._equity * self._half_kelly * S

        if half_kelly_size <= self._max_pos_cap:
            self._last_regime = "half_kelly"
            return half_kelly_size
        else:
            scale = self._max_pos_cap / (self._equity * self._half_kelly)
            scale = float(_clip(scale, self._quarter_kelly, self._half_kelly))
            self._last_regime = "scaled_kelly"
            return self._equity * scale * S

    def get_regime(self) -> str:
        """Return 'half_kelly' or 'scaled_kelly' (result of last compute_size call)."""
        return self._last_regime

    def update_equity(self, new_equity: float) -> None:
        """Update account equity after a trade closes."""
        if new_equity <= 0:
            raise ValueError(f"new_equity must be positive, got {new_equity}")
        self._equity = float(new_equity)


# ── Internal helpers ─────────────────────────────────────────────────────


def _clip(value: float, lo: float, hi: float) -> float:
    """Clip value to [lo, hi] using positional args (Numba-safe pattern)."""
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value
