"""Tests for VaR/CVaR + backtests."""
from __future__ import annotations

import math

import numpy as np

from var import (
    christoffersen_independence,
    historical_cvar,
    historical_var,
    kupiec_pof,
    monte_carlo_var,
    parametric_cvar,
    parametric_var,
)


# ----- Parametric Normal VaR identities --------------------------------

def test_parametric_var_known_value():
    """Standard normal VaR at 95%: -1.6449 * sigma - mu.
    With mu=0, sigma=1: VaR = 1.6449."""
    v = parametric_var(mean=0.0, std=1.0, alpha=0.05)
    assert math.isclose(v, 1.6448536269514722, rel_tol=1e-6)


def test_parametric_var_99pct_more_conservative_than_95pct():
    """99% VaR > 95% VaR (more conservative quantile)."""
    v_95 = parametric_var(mean=0.0, std=1.0, alpha=0.05)
    v_99 = parametric_var(mean=0.0, std=1.0, alpha=0.01)
    assert v_99 > v_95


def test_parametric_var_scales_with_std():
    """VaR(2*sigma) = 2 * VaR(sigma) when mu = 0 (homogeneity)."""
    v_1 = parametric_var(mean=0.0, std=1.0, alpha=0.05)
    v_2 = parametric_var(mean=0.0, std=2.0, alpha=0.05)
    assert math.isclose(v_2, 2 * v_1, rel_tol=1e-12)


# ----- CVaR >= VaR identity (the coherence test) ----------------------

def test_cvar_geq_var_normal():
    """For ANY return distribution, CVaR >= VaR (CVaR is the expected
    value in the worst tail, must be at least as bad as the threshold)."""
    var = parametric_var(mean=0.0, std=1.0, alpha=0.05)
    cvar = parametric_cvar(mean=0.0, std=1.0, alpha=0.05)
    assert cvar >= var


def test_cvar_geq_var_historical():
    """Same identity for historical returns."""
    np.random.seed(0)
    r = np.random.randn(10_000)
    var = historical_var(r, alpha=0.05)
    cvar = historical_cvar(r, alpha=0.05)
    assert cvar >= var


# ----- Historical VaR ---------------------------------------------------

def test_historical_var_known_distribution():
    """For a uniform on [-1, 1], the 5% VaR should be ~0.90 (quantile at 5%
    is -0.90 -> positive loss 0.90)."""
    r = np.linspace(-1, 1, 10_001)
    v = historical_var(r, alpha=0.05)
    assert math.isclose(v, 0.9, abs_tol=0.01)


def test_historical_var_matches_quantile():
    np.random.seed(0)
    r = np.random.randn(5000)
    v = historical_var(r, alpha=0.05)
    expected = -np.quantile(r, 0.05)
    assert math.isclose(v, expected, rel_tol=1e-12)


# ----- Monte Carlo VaR converges to parametric ------------------------

def test_monte_carlo_var_converges_to_parametric():
    """With many MC simulations, MC VaR should be very close to
    parametric Normal VaR."""
    rng = np.random.default_rng(0)
    v_mc    = monte_carlo_var(mean=0.0, std=1.0, alpha=0.05,
                              n_simulations=200_000, rng=rng)
    v_param = parametric_var(mean=0.0, std=1.0, alpha=0.05)
    assert abs(v_mc - v_param) < 0.02


# ----- Kupiec POF backtest ---------------------------------------------

def test_kupiec_does_not_reject_well_calibrated_model():
    """If the empirical exceedance rate is close to alpha, the test
    should NOT reject the model."""
    np.random.seed(0)
    # Generate exceedances at exactly alpha=5%
    n = 1000
    exceedances = (np.random.rand(n) < 0.05).astype(int)
    res = kupiec_pof(exceedances, alpha=0.05)
    assert not res.reject_at_5pct, f"got LR = {res.lr_stat}"


def test_kupiec_rejects_under_estimated_var():
    """If the actual exceedance rate is FAR above alpha, the test
    rejects (model under-estimates risk)."""
    np.random.seed(0)
    n = 1000
    # 15% exceedance rate vs claimed 5%
    exceedances = (np.random.rand(n) < 0.15).astype(int)
    res = kupiec_pof(exceedances, alpha=0.05)
    assert res.reject_at_5pct
    assert res.empirical_rate > res.expected_rate


# ----- Christoffersen Independence backtest ---------------------------

def test_christoffersen_does_not_reject_random_exceedances():
    """Random (independent) exceedances should NOT be rejected."""
    np.random.seed(0)
    n = 5000
    exceedances = (np.random.rand(n) < 0.05).astype(int)
    res = christoffersen_independence(exceedances)
    assert not res.reject_at_5pct


def test_christoffersen_rejects_clustered_exceedances():
    """Heavily clustered exceedances should be rejected."""
    np.random.seed(0)
    n = 1000
    # Create clustered pattern: exceedance triggers more exceedances
    exceedances = np.zeros(n, dtype=int)
    state = 0
    for t in range(n):
        if state == 0:
            exceedances[t] = 1 if np.random.rand() < 0.05 else 0
        else:  # in cluster, high probability of continuing
            exceedances[t] = 1 if np.random.rand() < 0.50 else 0
        state = exceedances[t]
    res = christoffersen_independence(exceedances)
    assert res.reject_at_5pct
