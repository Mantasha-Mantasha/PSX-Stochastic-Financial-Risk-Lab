"""Reusable stochastic simulation functions for the PSX Financial Risk Lab."""
import numpy as np
import pandas as pd

def calculate_returns(prices: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise ValueError("prices must be a non-empty pandas DataFrame")
    if (prices <= 0).any().any():
        raise ValueError("All adjusted closing prices must be positive")
    return np.log(prices / prices.shift(1)).replace([np.inf, -np.inf], np.nan).dropna(how="any")

def estimate_parameters(prices: pd.DataFrame, trading_days: int = 252):
    returns = calculate_returns(prices)
    if len(returns) < 30:
        raise ValueError("At least 30 daily return observations are recommended")
    sigma = returns.std(ddof=1) * np.sqrt(trading_days)
    mu = returns.mean() * trading_days + 0.5 * sigma**2
    corr = returns.corr()
    return returns, mu, sigma, corr

def simulate_correlated_gbm(prices, mu, sigma, corr, horizon_days=90, n_sims=2000, seed=42):
    tickers = list(prices.columns)
    if len(tickers) == 0:
        raise ValueError("At least one asset is required")
    if horizon_days < 1 or n_sims < 1:
        raise ValueError("horizon_days and n_sims must be positive")
    c = corr.reindex(index=tickers, columns=tickers).to_numpy(dtype=float)
    c = (c + c.T) / 2
    vals, vecs = np.linalg.eigh(c)
    vals = np.clip(vals, 1e-10, None)
    c = vecs @ np.diag(vals) @ vecs.T
    d = np.sqrt(np.diag(c))
    c = c / np.outer(d, d)
    try:
        chol = np.linalg.cholesky(c)
    except np.linalg.LinAlgError:
        chol = np.linalg.cholesky(c + np.eye(len(tickers)) * 1e-8)
    s0 = prices.iloc[-1].to_numpy(dtype=float)
    m = mu.reindex(tickers).to_numpy(dtype=float)
    s = sigma.reindex(tickers).to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((horizon_days, n_sims, len(tickers))) @ chol.T
    dt = 1 / 252
    increments = (m - 0.5*s**2)[None, None, :]*dt + s[None, None, :]*np.sqrt(dt)*z
    log_path = np.cumsum(increments, axis=0)
    paths = np.empty((horizon_days+1, n_sims, len(tickers)))
    paths[0] = s0
    paths[1:] = s0[None, None, :] * np.exp(log_path)
    return paths

def calculate_portfolio_risk(paths, weights, initial_investment=1_000_000, confidence=0.95):
    weights = np.asarray(weights, dtype=float)
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("Portfolio weights must sum to 1")
    terminal = paths[-1]
    initial = paths[0, 0]
    portfolio_terminal = initial_investment * ((terminal / initial[None, :]) @ weights)
    pnl = portfolio_terminal - initial_investment
    losses = -pnl
    var = float(np.quantile(losses, confidence))
    es = float(losses[losses >= var].mean())
    return portfolio_terminal, pnl, var, es
