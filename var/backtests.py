"""VaR backtesting: Kupiec POF + Christoffersen independence.

Once you have a VaR model, you need to test whether the OBSERVED rate
of exceedances matches the MODEL's claimed alpha.

  - **Kupiec POF (Proportion of Failures)**: a likelihood-ratio test
    on the binomial count of exceedances.

        LR_POF = -2 ln[ (1-alpha)^(n-x) alpha^x / ((1-pi_hat)^(n-x) pi_hat^x) ]

    where pi_hat = x/n is the empirical exceedance rate.

  - **Christoffersen Independence**: tests whether VaR exceedances are
    INDEPENDENT (not clustered) -- a property of a good model.  Builds
    a 2x2 transition table of (exceedance_{t-1}, exceedance_t) and
    tests for first-order Markov independence.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class KupiecResult:
    n_observations:    int
    n_exceedances:     int
    expected_rate:     float
    empirical_rate:    float
    lr_stat:           float
    reject_at_5pct:    bool


def kupiec_pof(exceedances: np.ndarray, alpha: float) -> KupiecResult:
    """Kupiec Proportion-of-Failures test.

    `exceedances` is a Boolean array (1 = VaR was exceeded at t, 0 = not).
    Under H_0 the model is correctly calibrated and pi = alpha.

    LR ~ chi-squared(1) under H_0; reject at 5% if LR > 3.84.
    """
    x = np.asarray(exceedances).astype(int)
    n = len(x)
    n_ex = int(x.sum())
    pi_hat = n_ex / n if n > 0 else 0.0

    # LR statistic
    def safe_log(p: float) -> float:
        return np.log(p) if p > 0 else -1e10

    if pi_hat in (0.0, 1.0):
        lr = 0.0   # degenerate; can't be evaluated meaningfully
    else:
        ll_h0 = (n - n_ex) * safe_log(1 - alpha) + n_ex * safe_log(alpha)
        ll_h1 = (n - n_ex) * safe_log(1 - pi_hat) + n_ex * safe_log(pi_hat)
        lr = -2.0 * (ll_h0 - ll_h1)

    return KupiecResult(
        n_observations=n, n_exceedances=n_ex,
        expected_rate=alpha, empirical_rate=pi_hat,
        lr_stat=float(lr),
        reject_at_5pct=lr > 3.84,
    )


@dataclass(frozen=True)
class ChristoffersenResult:
    lr_independence:   float
    reject_at_5pct:    bool
    n00: int
    n01: int
    n10: int
    n11: int


def christoffersen_independence(exceedances: np.ndarray) -> ChristoffersenResult:
    """Test whether exceedances are first-order independent (not clustered).

    Build the transition matrix and compute LR vs an independent
    binomial.  LR ~ chi-squared(1)."""
    x = np.asarray(exceedances).astype(int)
    n = len(x)
    if n < 2:
        return ChristoffersenResult(0, False, 0, 0, 0, 0)

    n00 = n01 = n10 = n11 = 0
    for t in range(1, n):
        if x[t - 1] == 0 and x[t] == 0: n00 += 1
        if x[t - 1] == 0 and x[t] == 1: n01 += 1
        if x[t - 1] == 1 and x[t] == 0: n10 += 1
        if x[t - 1] == 1 and x[t] == 1: n11 += 1

    pi_01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0.0
    pi_11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0.0
    pi    = (n01 + n11) / (n00 + n01 + n10 + n11)

    def safe_log(p: float) -> float:
        return np.log(p) if p > 0 else -1e10

    ll_h1 = (n00 * safe_log(1 - pi_01) + n01 * safe_log(pi_01)
             + n10 * safe_log(1 - pi_11) + n11 * safe_log(pi_11))
    ll_h0 = ((n00 + n10) * safe_log(1 - pi)
             + (n01 + n11) * safe_log(pi))
    lr = -2.0 * (ll_h0 - ll_h1)

    return ChristoffersenResult(
        lr_independence=float(lr),
        reject_at_5pct=lr > 3.84,
        n00=n00, n01=n01, n10=n10, n11=n11,
    )
