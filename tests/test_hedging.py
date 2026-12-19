"""Tests for hedging: near-zero error for correct model with frequent rebalancing."""

import numpy as np
from src.models import simulate_heston_paths, heston_price
from src.hedging import run_hedge_on_paths


def test_correct_model_converges():
    """With correct Heston delta and high rebalancing frequency, error std should be small."""
    S0, v0, K, T, r = 100.0, 0.04, 100.0, 1.0, 0.05
    params = {"kappa": 2.0, "theta": 0.04, "xi": 0.3, "rho": -0.7}
    n_paths, n_steps = 200, 252
    S, v = simulate_heston_paths(S0, v0, T, r, **params, n_paths=n_paths, n_steps=n_steps, seed=123)
    premium = heston_price(S0, v0, K, T, r, **params)

    # Daily rebalancing (every step)
    errors = run_hedge_on_paths(
        S, v, K, T, r, params, rebalance_every=1, rule="heston", initial_premium=premium
    )
    # Residual discretisation error should be modest
    assert np.std(errors) < 2.0
    assert abs(np.mean(errors)) < 1.0
