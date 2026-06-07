# var-lab

Risk management toolkit: Value at Risk (3 methods) + Conditional VaR
(Expected Shortfall) + 2 industry-standard backtests.

**12/12 tests passing in 1.83s** with strict algebraic identities
(CVaR ≥ VaR coherence, parametric homogeneity, MC converges to closed-form).

```python
from var import (
    historical_var, historical_cvar,
    parametric_var, parametric_cvar,
    monte_carlo_var,
    kupiec_pof, christoffersen_independence,
)

returns = portfolio_returns_history       # length ~252 (1y daily)

# Three VaR methods
v_hist  = historical_var(returns, alpha=0.05)
v_param = parametric_var(returns.mean(), returns.std(), alpha=0.05)
v_mc    = monte_carlo_var(returns.mean(), returns.std(), n_simulations=100_000)

# Coherence: CVaR is always >= VaR
cv = historical_cvar(returns, alpha=0.05)
assert cv >= v_hist

# Validate against actual exceedances
exceedances = (forward_returns < -v_hist)
kupiec_pof(exceedances, alpha=0.05)              # is the rate right?
christoffersen_independence(exceedances)         # are they clustered?
```

## What's in here

| Module | Topic |
|---|---|
| `methods.py` | Historical, parametric (Normal), and Monte Carlo VaR + CVaR |
| `backtests.py` | Kupiec POF + Christoffersen Independence likelihood-ratio tests |

## Algebraic identities tested

- **CVaR ≥ VaR always** (coherence — taking expectation in the tail can't be better than the threshold)
- Parametric VaR scales linearly with σ (homogeneity)
- 99% VaR > 95% VaR (monotonicity in confidence)
- Standard normal 95% VaR = 1.6449 exactly (closed form)
- Historical VaR equals `-quantile(r, alpha)` exactly
- **Monte Carlo VaR converges to parametric VaR** within 0.02 at 200k sims
- Kupiec **does not reject** a calibrated model (5% empirical = 5% claimed)
- Kupiec **rejects** an under-estimating model (15% actual vs 5% claimed)
- Christoffersen does not reject random exceedances
- Christoffersen rejects clustered exceedances

## Why this matters

Every quant fund's risk team runs this nightly.  Banks under Basel III/
FRTB require backtested VaR.  The toolkit is small and **the math is
visible** — no internal CVAR or RiskMetrics library black box.

## Related repos

- [`tinystat`](https://github.com/sauloduttra/tinystat) — descriptive stats backing the parametric VaR mean/std estimates
- [`port-lab`](https://github.com/sauloduttra/port-lab) — risk contributions decomposition complements VaR (per-asset attribution)

## References

- Kupiec, P. (1995). *Techniques for Verifying the Accuracy of Risk Measurement Models.*
- Christoffersen, P. (1998). *Evaluating Interval Forecasts.*
- Artzner, Delbaen, Eber, Heath (1999). *Coherent Measures of Risk.*

## License
MIT.
