"""var: Value at Risk + CVaR + backtests."""
from var.methods import (
    historical_cvar,
    historical_var,
    monte_carlo_var,
    parametric_cvar,
    parametric_var,
)
from var.backtests import (
    ChristoffersenResult,
    KupiecResult,
    christoffersen_independence,
    kupiec_pof,
)

__version__ = "0.1.0"
