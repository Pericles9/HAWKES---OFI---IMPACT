"""
Cross-validation of Hawkes log-likelihood: brute-force O(N^2) vs engine O(N).
K=1 scalar API.

The engine uses a recursive R state (O(N) per event). This test uses a
direct O(N^2) summation over all prior events — a completely different
algorithm that computes the same mathematical quantity. Agreement between
the two proves both implementations are correct.

Also validates the forgetting-weighted LL from forgetting.py.
"""
from __future__ import annotations

import numpy as np
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.hawkes.engine import hawkes_log_likelihood
from core.hawkes.forgetting import _weighted_log_likelihood


# ── Brute-force O(N^2) LL implementation (K=1, scalar) ───────────────────

def bruteforce_bivariate_ll(
    t_sec: np.ndarray,
    sides: np.ndarray,
    alpha_buy_self: float,
    alpha_buy_cross: float,
    alpha_sell_self: float,
    alpha_sell_cross: float,
    mu_buy: float,
    mu_sell: float,
    beta: float,
    T: float,
) -> float:
    """Brute-force O(N^2) bivariate Hawkes LL with K=1.

    For each event i, directly sums over ALL prior events j < i.
    No recursive state — impossible to have a self-inclusion bug.
    """
    N = len(t_sec)
    if N < 2:
        return -np.inf

    # ── Log-sum: sum_i log(lambda_m(t_i^-)) ──
    log_sum = 0.0
    for i in range(N):
        lam_b = mu_buy
        lam_s = mu_sell

        for j in range(i):  # j < i: left-limit, excludes current event
            dt_ji = t_sec[i] - t_sec[j]
            kernel_val = np.exp(-beta * dt_ji)
            if sides[j] == 1:  # event j was a buy
                lam_b += alpha_buy_self * kernel_val
                lam_s += alpha_sell_cross * kernel_val
            else:  # event j was a sell
                lam_b += alpha_buy_cross * kernel_val
                lam_s += alpha_sell_self * kernel_val

        lam_b = max(lam_b, 1e-300)
        lam_s = max(lam_s, 1e-300)

        if sides[i] == 1:
            log_sum += np.log(lam_b)
        else:
            log_sum += np.log(lam_s)

    # ── Compensator: integral_0^T [lambda_buy(t) + lambda_sell(t)] dt ──
    compensator = mu_buy * T + mu_sell * T

    for j in range(N):
        dt_jT = T - t_sec[j]
        if beta * dt_jT < 1e-8:
            factor = dt_jT - 0.5 * beta * dt_jT * dt_jT
        else:
            factor = (1.0 - np.exp(-beta * dt_jT)) / beta

        if sides[j] == 1:  # buy event
            compensator += alpha_buy_self * factor
            compensator += alpha_sell_cross * factor
        else:  # sell event
            compensator += alpha_buy_cross * factor
            compensator += alpha_sell_self * factor

    return log_sum - compensator


def bruteforce_weighted_ll(
    t_sec: np.ndarray,
    sides: np.ndarray,
    alpha_buy_self: float,
    alpha_buy_cross: float,
    alpha_sell_self: float,
    alpha_sell_cross: float,
    mu_buy: float,
    mu_sell: float,
    beta: float,
    T: float,
    rho: float,
) -> float:
    """Brute-force O(N^2) weighted bivariate Hawkes LL with K=1.

    Same as bruteforce_bivariate_ll but with event-count forgetting weights.
    Weight for event i = rho^(N-1-i).
    """
    N = len(t_sec)
    if N < 2:
        return -1e18

    mu_total = mu_buy + mu_sell
    if mu_total < 1e-10:
        return -1e18

    log_sum = 0.0
    compensator = 0.0

    for i in range(N):
        weight = rho ** (N - 1 - i)

        # Intensity at left-limit
        lam_b = mu_buy
        lam_s = mu_sell

        for j in range(i):
            dt_ji = t_sec[i] - t_sec[j]
            kernel_val = np.exp(-beta * dt_ji)
            if sides[j] == 1:
                lam_b += alpha_buy_self * kernel_val
                lam_s += alpha_sell_cross * kernel_val
            else:
                lam_b += alpha_buy_cross * kernel_val
                lam_s += alpha_sell_self * kernel_val

        lam_b = max(lam_b, 1e-300)
        lam_s = max(lam_s, 1e-300)

        if sides[i] == 1:
            log_sum += weight * np.log(lam_b)
        else:
            log_sum += weight * np.log(lam_s)

        # Compensator: weighted inter-event intervals
        if i > 0:
            dt = t_sec[i] - t_sec[i - 1]
            interval_comp = mu_total * dt

            for j in range(i):
                dt_j_to_prev = t_sec[i - 1] - t_sec[j]
                R_at_prev = np.exp(-beta * dt_j_to_prev)
                bdt = beta * dt
                if bdt < 1e-8:
                    factor = dt - 0.5 * beta * dt * dt
                else:
                    factor = (1.0 - np.exp(-bdt)) / beta

                if sides[j] == 1:
                    interval_comp += (alpha_buy_self + alpha_sell_cross) * R_at_prev * factor
                else:
                    interval_comp += (alpha_buy_cross + alpha_sell_self) * R_at_prev * factor

            compensator += weight * interval_comp

    # Final interval [t_{N-1}, T]
    dt_final = T - t_sec[N - 1]
    if dt_final > 0:
        weight_final = 1.0  # most recent
        final_comp = mu_total * dt_final

        for j in range(N):
            dt_j_to_last = t_sec[N - 1] - t_sec[j]
            R_at_last = np.exp(-beta * dt_j_to_last)
            bdt = beta * dt_final
            if bdt < 1e-8:
                factor = dt_final - 0.5 * beta * dt_final * dt_final
            else:
                factor = (1.0 - np.exp(-bdt)) / beta

            if sides[j] == 1:
                final_comp += (alpha_buy_self + alpha_sell_cross) * R_at_last * factor
            else:
                final_comp += (alpha_buy_cross + alpha_sell_self) * R_at_last * factor

        compensator += weight_final * final_comp

    return log_sum - compensator


# ── Tests ─────────────────────────────────────────────────────────────────

class TestBruteforceVsEngine:
    """Cross-validate engine O(N) LL against brute-force O(N^2) LL."""

    def test_univariate_K1(self):
        """K=1, all buys — simplest non-trivial case."""
        beta = 2.0
        alpha_bs = 3.0
        alpha_bc = 0.0
        alpha_ss = 0.0
        alpha_sc = 0.0
        mu_buy, mu_sell = 1.0, 1.0

        times = np.array([0.0, 0.05, 0.12, 0.5, 0.51, 1.0, 2.0, 2.01, 2.05, 3.0])
        sides = np.ones(len(times), dtype=np.int8)
        T = 4.0

        ll_engine = float(hawkes_log_likelihood(
            times, sides, alpha_bs, alpha_bc, alpha_ss, alpha_sc,
            mu_buy, mu_sell, beta, T,
        ))
        ll_brute = bruteforce_bivariate_ll(
            times, sides, alpha_bs, alpha_bc, alpha_ss, alpha_sc,
            mu_buy, mu_sell, beta, T,
        )

        assert abs(ll_engine - ll_brute) < 1e-10, (
            f"K=1 univariate: engine={ll_engine:.10f}, brute={ll_brute:.10f}, "
            f"diff={ll_engine - ll_brute:.2e}"
        )

    def test_bivariate_K1(self):
        """K=1, mixed buy/sell with cross-excitation."""
        beta = 1.5
        alpha_bs = 2.0
        alpha_bc = 1.0
        alpha_ss = 2.5
        alpha_sc = 0.8
        mu_buy, mu_sell = 0.5, 0.7

        times = np.array([0.0, 0.1, 0.3, 0.31, 0.8, 1.5, 1.51, 2.0])
        sides = np.array([1, -1, 1, 1, -1, 1, -1, 1], dtype=np.int8)
        T = 3.0

        ll_engine = float(hawkes_log_likelihood(
            times, sides, alpha_bs, alpha_bc, alpha_ss, alpha_sc,
            mu_buy, mu_sell, beta, T,
        ))
        ll_brute = bruteforce_bivariate_ll(
            times, sides, alpha_bs, alpha_bc, alpha_ss, alpha_sc,
            mu_buy, mu_sell, beta, T,
        )

        assert abs(ll_engine - ll_brute) < 1e-10, (
            f"K=1 bivariate: engine={ll_engine:.10f}, brute={ll_brute:.10f}, "
            f"diff={ll_engine - ll_brute:.2e}"
        )

    def test_asymmetric_alpha(self):
        """K=1, asymmetric alpha (buy != sell) — realistic for directional bursts."""
        beta = 5.0
        alpha_bs = 10.0
        alpha_bc = 0.5
        alpha_ss = 2.0
        alpha_sc = 0.3
        mu_buy, mu_sell = 1.0, 0.8

        rng = np.random.RandomState(42)
        times = np.sort(rng.uniform(0, 10, 25)).astype(np.float64)
        times[0] = 0.0
        sides = rng.choice([1, -1], size=25).astype(np.int8)
        T = 12.0

        ll_engine = float(hawkes_log_likelihood(
            times, sides, alpha_bs, alpha_bc, alpha_ss, alpha_sc,
            mu_buy, mu_sell, beta, T,
        ))
        ll_brute = bruteforce_bivariate_ll(
            times, sides, alpha_bs, alpha_bc, alpha_ss, alpha_sc,
            mu_buy, mu_sell, beta, T,
        )

        assert abs(ll_engine - ll_brute) < 1e-8, (
            f"Asymmetric: engine={ll_engine:.10f}, brute={ll_brute:.10f}, "
            f"diff={ll_engine - ll_brute:.2e}"
        )

    def test_clustered_events(self):
        """Tight clusters of events — stress-tests R accumulation."""
        beta = 50.0
        alpha_bs = 10.0
        alpha_bc = 3.0
        alpha_ss = 8.0
        alpha_sc = 2.0
        mu_buy, mu_sell = 0.5, 0.5

        # Two tight clusters with a gap
        cluster1 = np.array([0.0, 0.001, 0.002, 0.003, 0.005])
        cluster2 = np.array([2.0, 2.001, 2.003, 2.004, 2.01])
        times = np.concatenate([cluster1, cluster2])
        sides = np.array([1, 1, -1, 1, -1, -1, 1, 1, -1, 1], dtype=np.int8)
        T = 3.0

        ll_engine = float(hawkes_log_likelihood(
            times, sides, alpha_bs, alpha_bc, alpha_ss, alpha_sc,
            mu_buy, mu_sell, beta, T,
        ))
        ll_brute = bruteforce_bivariate_ll(
            times, sides, alpha_bs, alpha_bc, alpha_ss, alpha_sc,
            mu_buy, mu_sell, beta, T,
        )

        assert abs(ll_engine - ll_brute) < 1e-8, (
            f"Clustered: engine={ll_engine:.10f}, brute={ll_brute:.10f}, "
            f"diff={ll_engine - ll_brute:.2e}"
        )

    def test_high_beta(self):
        """K=1 with high beta (fast decay) — production-like."""
        beta = 200.0
        alpha_bs = 50.0
        alpha_bc = 5.0
        alpha_ss = 50.0
        alpha_sc = 5.0
        mu_buy, mu_sell = 1.0, 1.0

        rng = np.random.RandomState(99)
        times = np.sort(rng.uniform(0, 2, 20)).astype(np.float64)
        times[0] = 0.0
        sides = rng.choice([1, -1], size=20).astype(np.int8)
        T = 3.0

        ll_engine = float(hawkes_log_likelihood(
            times, sides, alpha_bs, alpha_bc, alpha_ss, alpha_sc,
            mu_buy, mu_sell, beta, T,
        ))
        ll_brute = bruteforce_bivariate_ll(
            times, sides, alpha_bs, alpha_bc, alpha_ss, alpha_sc,
            mu_buy, mu_sell, beta, T,
        )

        assert abs(ll_engine - ll_brute) < 1e-6, (
            f"High beta: engine={ll_engine:.10f}, brute={ll_brute:.10f}, "
            f"diff={ll_engine - ll_brute:.2e}"
        )


class TestWeightedBruteforceVsForgetting:
    """Cross-validate forgetting-weighted LL against brute-force weighted LL."""

    def test_weighted_K1(self):
        """K=1, weighted LL must match brute-force weighted."""
        beta = 2.0
        alpha_bs = 3.0
        alpha_bc = 0.5
        alpha_ss = 3.0
        alpha_sc = 0.5
        mu_buy, mu_sell = 1.0, 1.0
        rho = 0.99

        times = np.array([0.0, 0.1, 0.3, 0.8, 1.5, 2.0, 2.5, 3.0])
        sides = np.array([1, -1, 1, 1, -1, 1, -1, 1], dtype=np.int8)
        T = 4.0

        ll_forgetting = float(_weighted_log_likelihood(
            times, sides.astype(np.int8),
            alpha_bs, alpha_bc, alpha_ss, alpha_sc,
            mu_buy, mu_sell, beta, T, rho,
        ))
        ll_brute = bruteforce_weighted_ll(
            times, sides, alpha_bs, alpha_bc, alpha_ss, alpha_sc,
            mu_buy, mu_sell, beta, T, rho,
        )

        assert abs(ll_forgetting - ll_brute) < 1e-8, (
            f"Weighted K=1: forgetting={ll_forgetting:.10f}, brute={ll_brute:.10f}, "
            f"diff={ll_forgetting - ll_brute:.2e}"
        )

    def test_weighted_rho_sweep(self):
        """Verify weighted LL matches at multiple rho values."""
        beta = 5.0
        rng = np.random.RandomState(55)
        alpha_bs = rng.uniform(0.1, 5.0)
        alpha_bc = rng.uniform(0.01, 1.0)
        alpha_ss = rng.uniform(0.1, 5.0)
        alpha_sc = rng.uniform(0.01, 1.0)
        mu_buy, mu_sell = 0.8, 0.8

        times = np.sort(rng.uniform(0, 5, 15)).astype(np.float64)
        times[0] = 0.0
        sides = rng.choice([1, -1], size=15).astype(np.int8)
        T = 6.0

        for rho in [0.9, 0.99, 0.999, 0.9999, 1.0]:
            ll_forgetting = float(_weighted_log_likelihood(
                times, sides,
                alpha_bs, alpha_bc, alpha_ss, alpha_sc,
                mu_buy, mu_sell, beta, T, rho,
            ))
            ll_brute = bruteforce_weighted_ll(
                times, sides, alpha_bs, alpha_bc, alpha_ss, alpha_sc,
                mu_buy, mu_sell, beta, T, rho,
            )

            assert abs(ll_forgetting - ll_brute) < 1e-6, (
                f"Weighted rho={rho}: forgetting={ll_forgetting:.10f}, "
                f"brute={ll_brute:.10f}, diff={ll_forgetting - ll_brute:.2e}"
            )

    def test_rho_1_matches_unweighted(self):
        """At rho=1.0, weighted LL must equal unweighted LL."""
        beta = 3.0
        rng = np.random.RandomState(88)
        alpha_bs = rng.uniform(0.5, 3.0)
        alpha_bc = rng.uniform(0.1, 1.0)
        alpha_ss = rng.uniform(0.5, 3.0)
        alpha_sc = rng.uniform(0.1, 1.0)
        mu_buy, mu_sell = 1.0, 1.0

        times = np.sort(rng.uniform(0, 5, 20)).astype(np.float64)
        times[0] = 0.0
        sides = rng.choice([1, -1], size=20).astype(np.int8)
        T = 6.0

        ll_weighted = float(_weighted_log_likelihood(
            times, sides,
            alpha_bs, alpha_bc, alpha_ss, alpha_sc,
            mu_buy, mu_sell, beta, T, 1.0,
        ))
        ll_unweighted = float(hawkes_log_likelihood(
            times, sides, alpha_bs, alpha_bc, alpha_ss, alpha_sc,
            mu_buy, mu_sell, beta, T,
        ))

        assert abs(ll_weighted - ll_unweighted) < 1e-8, (
            f"rho=1 should match unweighted: weighted={ll_weighted:.10f}, "
            f"unweighted={ll_unweighted:.10f}, diff={ll_weighted - ll_unweighted:.2e}"
        )

    def test_weighted_asymmetric(self):
        """Weighted LL with asymmetric alpha (buy != sell)."""
        beta = 10.0
        alpha_bs = 8.0
        alpha_bc = 0.5
        alpha_ss = 3.0
        alpha_sc = 1.0
        mu_buy, mu_sell = 0.5, 0.7
        rho = 0.995

        rng = np.random.RandomState(77)
        times = np.sort(rng.uniform(0, 3, 12)).astype(np.float64)
        times[0] = 0.0
        sides = rng.choice([1, -1], size=12).astype(np.int8)
        T = 4.0

        ll_forgetting = float(_weighted_log_likelihood(
            times, sides,
            alpha_bs, alpha_bc, alpha_ss, alpha_sc,
            mu_buy, mu_sell, beta, T, rho,
        ))
        ll_brute = bruteforce_weighted_ll(
            times, sides, alpha_bs, alpha_bc, alpha_ss, alpha_sc,
            mu_buy, mu_sell, beta, T, rho,
        )

        assert abs(ll_forgetting - ll_brute) < 1e-8, (
            f"Asymmetric weighted: forgetting={ll_forgetting:.10f}, "
            f"brute={ll_brute:.10f}, diff={ll_forgetting - ll_brute:.2e}"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
