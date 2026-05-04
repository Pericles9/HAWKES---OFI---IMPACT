"""
JAX-accelerated Hawkes log-likelihood for MLE fitting.

Uses jax.grad() for exact gradients and jax.jit() + lax.scan for
compiled sequential computation.  Replaces finite-difference gradients
in the MLE optimizer, yielding ~7-10x speedup per L-BFGS-B iteration
(1 forward + 1 backward vs 14 finite-difference LL evaluations).

The Numba _weighted_log_likelihood in forgetting.py is the reference
implementation for tests.  This module is used only by the fitting
functions in forgetting.py.
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

# Float64 precision — critical for Hawkes LL accuracy
jax.config.update("jax_enable_x64", True)


# ── Core JAX functions ────────────────────────────────────────────────

def _weighted_ll_jax(params, dt_arr, sides_buy, weights, T_minus_last):
    """Weighted Hawkes LL, JAX-differentiable via lax.scan.

    Parameters
    ----------
    params : (7,) jnp array [a_sb, a_cb, a_ss, a_sc, mu_b, mu_s, beta]
    dt_arr : (N,) inter-event times (dt[0]=0 for first event)
    sides_buy : (N,) 1.0=buy, 0.0=sell
    weights : (N,) forgetting weights rho^(N-1-i)
    T_minus_last : scalar, time from last event to session end
    """
    a_sb = params[0]
    a_cb = params[1]
    a_ss = params[2]
    a_sc = params[3]
    mu_b = params[4]
    mu_s = params[5]
    beta = params[6]
    mu_total = mu_b + mu_s

    def step(carry, x):
        R_b, R_s, lsum, comp = carry
        dt_i, is_buy, w_i = x

        # Compensator for interval [t_{i-1}, t_i]
        # When dt_i=0 (first event), factor=0 → no compensator contribution
        bdt = beta * dt_i
        factor = jnp.where(
            bdt < 1e-8,
            dt_i - 0.5 * beta * dt_i * dt_i,
            (1.0 - jnp.exp(-bdt)) / beta,
        )
        # Excitation compensator: buy stream + sell stream
        exc = (a_sb * R_b + a_cb * R_s + a_ss * R_s + a_sc * R_b) * factor
        comp = comp + w_i * (exc + mu_total * dt_i)

        # Decay R (when dt_i=0, decay=1 → no-op)
        decay = jnp.exp(-bdt)
        R_b = R_b * decay
        R_s = R_s * decay

        # Left-limit intensity lambda(t_i^-)
        lam_b = mu_b + a_sb * R_b + a_cb * R_s
        lam_s = mu_s + a_ss * R_s + a_sc * R_b
        lam_b = jnp.maximum(lam_b, 1e-300)
        lam_s = jnp.maximum(lam_s, 1e-300)

        log_lam = jnp.where(is_buy > 0.5, jnp.log(lam_b), jnp.log(lam_s))
        lsum = lsum + w_i * log_lam

        # Add event to R AFTER intensity computation
        R_b = R_b + is_buy
        R_s = R_s + (1.0 - is_buy)

        return (R_b, R_s, lsum, comp), None

    init = (
        jnp.float64(0.0),
        jnp.float64(0.0),
        jnp.float64(0.0),
        jnp.float64(0.0),
    )
    (R_b_f, R_s_f, log_sum, compensator), _ = lax.scan(
        step, init, (dt_arr, sides_buy, weights),
    )

    # Final interval [t_N, T]
    dt_f = jnp.maximum(T_minus_last, 0.0)
    bdt_f = beta * dt_f
    factor_f = jnp.where(
        bdt_f < 1e-8,
        dt_f - 0.5 * beta * dt_f * dt_f,
        (1.0 - jnp.exp(-bdt_f)) / beta,
    )
    compensator = compensator + (
        (a_sb * R_b_f + a_cb * R_s_f + a_ss * R_s_f + a_sc * R_b_f) * factor_f
        + mu_total * dt_f
    )

    return log_sum - compensator


def _branching_penalty_jax(params):
    """Two-layer branching-ratio penalty, JAX-differentiable."""
    a_sb = params[0]
    a_cb = params[1]
    a_ss = params[2]
    a_sc = params[3]
    beta = params[6]

    inv_beta = 1.0 / beta
    M11 = a_sb * inv_beta
    M12 = a_cb * inv_beta
    M21 = a_sc * inv_beta
    M22 = a_ss * inv_beta

    trace = M11 + M22
    diff = M11 - M22
    disc = jnp.maximum(diff * diff + 4.0 * M12 * M21, 0.0)
    n_base = (trace + jnp.sqrt(disc)) / 2.0

    p = jnp.where(n_base > 0.85, 5000.0 * (n_base - 0.85) ** 2, 0.0)
    p = p + jnp.where(n_base > 0.90, 50000.0 * (n_base - 0.90) ** 2, 0.0)
    return p


def _neg_objective(params, dt_arr, sides_buy, weights, T_minus_last):
    """Negative weighted LL + branching penalty.  Minimized by L-BFGS-B."""
    ll = _weighted_ll_jax(params, dt_arr, sides_buy, weights, T_minus_last)
    penalty = _branching_penalty_jax(params)
    return -ll + penalty


# JIT-compiled value-and-gradient of the full objective.
# Differentiates w.r.t. first arg (params) only.
_val_and_grad = jax.jit(jax.value_and_grad(_neg_objective))

# JIT-compiled raw LL (no penalty) for reporting
_jit_weighted_ll = jax.jit(_weighted_ll_jax)


# ── Data container ────────────────────────────────────────────────────

class JaxHawkesData:
    """Pre-processed JAX arrays for a single event/window.

    Converts numpy arrays to JAX arrays and pre-computes forgetting
    weights.  Re-use this object across all optimizer iterations for
    the same event to avoid repeated conversions.
    """
    __slots__ = ('dt_arr', 'sides_buy', 'weights', 'T_minus_last', 'N')

    def __init__(
        self,
        t_sec: np.ndarray,
        sides: np.ndarray,
        rho: float,
        T: float,
    ):
        N = len(t_sec)
        if N < 2:
            raise ValueError(f"Need >= 2 events for Hawkes LL, got {N}")
        self.N = N
        self.dt_arr = jnp.array(
            np.concatenate([[0.0], np.diff(t_sec)]),
            dtype=jnp.float64,
        )
        self.sides_buy = jnp.array(
            (sides == 1).astype(np.float64),
            dtype=jnp.float64,
        )
        self.weights = jnp.array(
            rho ** np.arange(N - 1, -1, -1, dtype=np.float64),
            dtype=jnp.float64,
        )
        self.T_minus_last = jnp.float64(max(T - t_sec[-1], 0.0))


# ── Scipy-compatible interface ────────────────────────────────────────

def scipy_neg_ll_and_grad(
    x: np.ndarray,
    data: JaxHawkesData,
) -> tuple[float, np.ndarray]:
    """Scipy-compatible (value, gradient) for minimize(..., jac=True).

    Parameters
    ----------
    x : (7,) numpy parameter vector [a_sb, a_cb, a_ss, a_sc, mu_b, mu_s, beta]
    data : pre-processed JAX data

    Returns
    -------
    (neg_obj_value, gradient) : (float, ndarray shape (7,))
    """
    params = jnp.array(x, dtype=jnp.float64)
    val, grad = _val_and_grad(
        params, data.dt_arr, data.sides_buy, data.weights, data.T_minus_last,
    )
    return float(val), np.asarray(grad, dtype=np.float64)


def raw_ll_jax(x: np.ndarray, data: JaxHawkesData) -> float:
    """Compute raw weighted LL (no penalty) for reporting."""
    params = jnp.array(x, dtype=jnp.float64)
    return float(_jit_weighted_ll(
        params, data.dt_arr, data.sides_buy, data.weights, data.T_minus_last,
    ))


# ── Warmup ────────────────────────────────────────────────────────────

def warmup_jax(N: int = 100) -> None:
    """Trigger JIT compilation with a small dummy sequence.

    Call once at process startup before timed work.
    """
    dummy_dt = jnp.zeros(N, dtype=jnp.float64)
    dummy_sides = jnp.ones(N, dtype=jnp.float64)
    dummy_weights = jnp.ones(N, dtype=jnp.float64)
    dummy_T = jnp.float64(1.0)
    dummy_params = jnp.array([1.0, 0.1, 1.0, 0.1, 1.0, 1.0, 50.0])
    _val_and_grad(dummy_params, dummy_dt, dummy_sides, dummy_weights, dummy_T)
