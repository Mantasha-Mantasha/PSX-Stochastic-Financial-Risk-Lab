import numpy as np
import pandas as pd
from simulation import calculate_returns, estimate_parameters, simulate_correlated_gbm, calculate_portfolio_risk

def test_returns_and_simulation():
    idx = pd.date_range("2023-01-01", periods=80, freq="B")
    prices = pd.DataFrame({
        "AAA": 100*np.exp(np.cumsum(np.random.default_rng(1).normal(0, .01, len(idx)))),
        "BBB": 80*np.exp(np.cumsum(np.random.default_rng(2).normal(0, .012, len(idx)))),
    }, index=idx)
    returns, mu, sigma, corr = estimate_parameters(prices)
    assert len(returns) == 79
    paths = simulate_correlated_gbm(prices, mu, sigma, corr, horizon_days=10, n_sims=100, seed=7)
    assert paths.shape == (11, 100, 2)
    terminal, pnl, var, es = calculate_portfolio_risk(paths, [0.5, 0.5])
    assert len(terminal) == 100
    assert np.isfinite(var) and np.isfinite(es)
