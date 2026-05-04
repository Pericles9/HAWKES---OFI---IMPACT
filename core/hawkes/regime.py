"""
Regime State Machine — four-state model tracking Hawkes regime transitions.

States: BASELINE → BUILDING → SUPERCRITICAL → COLLAPSE
Stateful: carries lockout counter, entry peak, halt flag.

Dependencies: None. EXIT 4 threshold from constructor argument.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass

import numba as nb


# ── Enums (pure Python for interface; int mapping for Numba) ────────────

class RegimeState(enum.IntEnum):
    BASELINE = 0
    BUILDING = 1
    SUPERCRITICAL = 2
    COLLAPSE = 3


class ExitSignal(enum.IntEnum):
    NONE = 0
    EXIT_1 = 1           # Price stop (emitted by caller)
    EXIT_2_SUBCRITICAL = 2
    EXIT_2_SUPERCRITICAL = 3
    EXIT_3 = 4
    EXIT_4 = 5           # Hard 90s time stop
    EXIT_AT_LIFT = 6     # Halt > 30s during position


@dataclass
class RegimeSignal:
    """Output of a regime update step."""
    state: RegimeState
    exit_signal: ExitSignal
    e_peak_entry: float
    lambda_hat_peak_entry: float


# ── Numba core ──────────────────────────────────────────────────────────

@nb.njit(cache=True)
def _regime_update(
    state: int,           # RegimeState as int
    E: float,
    Edot: float,
    n_base: float,
    lambda_hat: float,
    vol_accel: float,      # NaN = no signal
    n_thresh: float,
    E_min: float,
    theta_slope: float,
    E_collapse: float,
    p_exit3: float,
    lockout_remaining: int,
    n_events_since_collapse: int,
    in_position: bool,
    time_since_entry: float,
    max_hold_sec: float,
    e_peak_entry: float,
    lam_peak_entry: float,
    exit2_sub_threshold: float,
    halt_gt_30: bool,
) -> tuple:
    """Core regime transition logic. Returns (new_state, exit_signal,
    lockout, n_events_collapse, e_peak_entry, lam_peak_entry)."""

    exit_sig = 0  # NONE

    # EXIT 4 — hard time stop, checked first unconditionally
    if in_position and time_since_entry >= max_hold_sec:
        return state, 5, lockout_remaining, n_events_since_collapse, e_peak_entry, lam_peak_entry  # EXIT_4

    # Halt > 30s during position → EXIT_AT_LIFT
    if in_position and halt_gt_30:
        return state, 6, lockout_remaining, n_events_since_collapse, e_peak_entry, lam_peak_entry

    # Track entry peaks
    if in_position:
        if E > e_peak_entry:
            e_peak_entry = E
        if lambda_hat > lam_peak_entry:
            lam_peak_entry = lambda_hat

    new_state = state

    if state == 2:  # SUPERCRITICAL
        if n_base < n_thresh:
            new_state = 3  # → COLLAPSE
            lockout_remaining = 50
            n_events_since_collapse = 0

        # EXIT 2 supercritical: λ̂ drops below p_collapse × peak
        if in_position and lam_peak_entry > 0:
            p_collapse = 0.3  # 30% of peak
            if lambda_hat < p_collapse * lam_peak_entry:
                exit_sig = 3  # EXIT_2_SUPERCRITICAL

    elif state == 3:  # COLLAPSE
        n_events_since_collapse += 1
        if lockout_remaining > 0:
            lockout_remaining -= 1
        elif E <= E_collapse:
            new_state = 0  # → BASELINE

    elif state == 1:  # BUILDING
        if n_base >= n_thresh:
            new_state = 2  # → SUPERCRITICAL

        # EXIT 2 subcritical: E(t) decays below threshold
        if in_position and E < exit2_sub_threshold:
            exit_sig = 2  # EXIT_2_SUBCRITICAL

        # EXIT 3: vol_accel < 0 AND E < p_exit3 * e_peak_entry
        if in_position and not (vol_accel != vol_accel):  # NOT NaN
            if vol_accel < 0 and E < p_exit3 * e_peak_entry:
                exit_sig = 4  # EXIT_3

    elif state == 0:  # BASELINE
        if (Edot > theta_slope and E > E_min
                and n_events_since_collapse >= 50):
            new_state = 1  # → BUILDING

        # Also allow BASELINE → BUILDING after fresh start (no prior collapse)
        if (Edot > theta_slope and E > E_min
                and lockout_remaining == 0 and state == 0):
            new_state = 1

    return new_state, exit_sig, lockout_remaining, n_events_since_collapse, e_peak_entry, lam_peak_entry


# ── Python wrapper ──────────────────────────────────────────────────────

class RegimeStateMachine:
    """Four-state regime machine tracking Hawkes regime transitions.

    States: BASELINE → BUILDING → SUPERCRITICAL → COLLAPSE
    Exposes update(), on_entry(), check_hard_stop(), freeze(), resume().
    """

    def __init__(
        self,
        E_min: float = 1.5,
        n_thresh: float = 0.9,
        E_collapse: float = 1.2,
        p_exit3: float = 0.65,
        theta_slope: float = 5.0,
        max_hold_sec: float = 90.0,
        exit2_sub_threshold: float = 1.3,
    ):
        self.E_min = E_min
        self.n_thresh = n_thresh
        self.E_collapse = E_collapse
        self.p_exit3 = p_exit3
        self.theta_slope = theta_slope
        self.max_hold_sec = max_hold_sec
        self.exit2_sub_threshold = exit2_sub_threshold

        # State
        self._state = RegimeState.BASELINE
        self._lockout_remaining = 0
        self._n_events_since_collapse = 50  # Allow initial BUILDING
        self._in_position = False
        self._entry_time = 0.0
        self._e_peak_entry = 0.0
        self._lam_peak_entry = 0.0
        self._frozen = False
        self._halt_gt_30 = False

    @property
    def state(self) -> RegimeState:
        return self._state

    @property
    def e_peak_entry(self) -> float:
        return self._e_peak_entry

    @property
    def lambda_hat_peak_entry(self) -> float:
        return self._lam_peak_entry

    def on_entry(self, lambda_hat: float, E: float, entry_time: float = 0.0) -> None:
        """Called at trade entry. Resets entry peaks."""
        self._in_position = True
        self._entry_time = entry_time
        self._e_peak_entry = E
        self._lam_peak_entry = lambda_hat

    def on_exit(self) -> None:
        """Called when position is closed."""
        self._in_position = False

    def check_hard_stop(self, time_since_entry_sec: float) -> bool:
        """EXIT 4: unconditional 90s max hold. Checked first."""
        return time_since_entry_sec >= self.max_hold_sec

    def update(
        self,
        E: float,
        Edot: float,
        n_base: float,
        lambda_hat: float,
        vol_accel: float = float("nan"),
        current_time: float = 0.0,
    ) -> RegimeSignal:
        """Update regime state with new Hawkes output. Returns RegimeSignal."""
        if self._frozen:
            return RegimeSignal(
                state=self._state,
                exit_signal=ExitSignal.NONE,
                e_peak_entry=self._e_peak_entry,
                lambda_hat_peak_entry=self._lam_peak_entry,
            )

        time_since_entry = current_time - self._entry_time if self._in_position else 0.0

        new_state, exit_sig, lockout, n_collapse, e_peak, lam_peak = _regime_update(
            int(self._state),
            E, Edot, n_base, lambda_hat, vol_accel,
            self.n_thresh, self.E_min, self.theta_slope,
            self.E_collapse, self.p_exit3,
            self._lockout_remaining, self._n_events_since_collapse,
            self._in_position, time_since_entry, self.max_hold_sec,
            self._e_peak_entry, self._lam_peak_entry,
            self.exit2_sub_threshold, self._halt_gt_30,
        )

        self._state = RegimeState(new_state)
        self._lockout_remaining = lockout
        self._n_events_since_collapse = n_collapse
        self._e_peak_entry = e_peak
        self._lam_peak_entry = lam_peak

        return RegimeSignal(
            state=self._state,
            exit_signal=ExitSignal(exit_sig),
            e_peak_entry=self._e_peak_entry,
            lambda_hat_peak_entry=self._lam_peak_entry,
        )

    def freeze(self) -> None:
        """Freeze during LULD halt."""
        self._frozen = True

    def resume(self, halt_duration_sec: float) -> None:
        """Resume after halt."""
        self._frozen = False
        if halt_duration_sec > 30.0 and self._in_position:
            self._halt_gt_30 = True
        else:
            self._halt_gt_30 = False

    def reset(self) -> None:
        self._state = RegimeState.BASELINE
        self._lockout_remaining = 0
        self._n_events_since_collapse = 50
        self._in_position = False
        self._entry_time = 0.0
        self._e_peak_entry = 0.0
        self._lam_peak_entry = 0.0
        self._frozen = False
        self._halt_gt_30 = False
