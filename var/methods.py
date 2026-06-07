"""VaR (Value at Risk) and CVaR (Conditional VaR / Expected Shortfall).

Value at Risk is the LOSS THRESHOLD that won't be exceeded with
probability (1 - alpha):

    P(L > VaR_alpha)  =  alpha

For a return series r (where positive r = gain), VaR_alpha at the
(1-alpha) confidence level is:

    VaR_alpha  =  -Quantile(r, alpha)

(Convention: positive VaR = loss magnitude.)

Three estimation methods:

  1. **Historical** -- empirical quantile of the return distribution
  2. **Parametric (Normal)** -- VaR = -(mu + sigma * Phi^{-1}(alpha))
  3. **Monte Carlo** -- simulate many paths, take the empirical quantile

CVaR (Expected Shortfall, ES) is the EXPECTED LOSS GIVEN the loss
exceeded VaR:

    CVaR_alpha  =  -E[r | r <= -VaR_alpha]

Coherent risk measure -- subadditive, monotonic, positive homogeneous,
translation invariant.  VaR fails subadditivity (sometimes), CVaR does
not.  Identity: CVaR >= VaR ALWAYS (taking expectation in the tail
can only be at least as bad as the threshold).
"""
from __future__ import annotations

import math

import numpy as np


# ---------------------------------------------------------------------------
#  Historical VaR / CVaR
# ---------------------------------------------------------------------------

def historical_var(returns: np.ndarray, alpha: float = 0.05) -> float:
    """Empirical VaR at the (1 - alpha) confidence level.

    Returns POSITIVE loss magnitude.  e.g. alpha=0.05 -> 95% VaR.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    r = np.asarray(returns, dtype=float)
    q = np.quantile(r, alpha)        # the alpha-quantile of returns
    return float(-q)                  # convert to positive loss


def historical_cvar(returns: np.ndarray, alpha: float = 0.05) -> float:
    """Empirical CVaR (Expected Shortfall): mean of the worst alpha-tail."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    r = np.asarray(returns, dtype=float)
    threshold = np.quantile(r, alpha)
    tail = r[r <= threshold]
    if len(tail) == 0:
        return float(-threshold)
    return float(-tail.mean())


# ---------------------------------------------------------------------------
#  Parametric VaR / CVaR (Normal)
# ---------------------------------------------------------------------------

def parametric_var(mean: float, std: float, alpha: float = 0.05) -> float:
    """Normal VaR:  -(mu + sigma * Phi^{-1}(alpha)).

    For alpha = 0.05: Phi^{-1}(0.05) ~= -1.6449  ->  VaR = -mu + 1.6449 * sigma.
    """
    from scipy.stats import norm
    z = norm.ppf(alpha)
    return -(mean + std * z)


def parametric_cvar(mean: float, std: float, alpha: float = 0.05) -> float:
    """Normal CVaR:  -(mu - sigma * phi(z) / alpha)
    where z = Phi^{-1}(alpha) and phi is the standard normal density."""
    from scipy.stats import norm
    z = norm.ppf(alpha)
    return -(mean - std * norm.pdf(z) / alpha)


# ---------------------------------------------------------------------------
#  Monte Carlo VaR (with a user-supplied generating distribution)
# ---------------------------------------------------------------------------

def monte_carlo_var(mean: float, std: float,
                    alpha: float = 0.05,
                    n_simulations: int = 100_000,
                    rng: np.random.Generator | None = None) -> float:
    """Simulate normal returns and take the empirical alpha-quantile."""
    if rng is None:
        rng = np.random.default_rng()
    r = rng.normal(loc=mean, scale=std, size=n_simulations)
    return historical_var(r, alpha=alpha)
