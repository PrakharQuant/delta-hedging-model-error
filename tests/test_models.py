"""Tests for models: put-call parity, Heston→BS limit, simulation moments."""

import numpy as np
import pytest
from src.models import heston_price, black_scholes_price, simulate_heston_paths


def test_put_call_parity_heston():
    S0, v0, K, T, r = 100.0, 0.04, 100.0, 1.0, 0.05
    kappa, theta, xi, rho = 2.0, 0.04, 0.3, -0.7
    call = heston_price(S0, v0, K, T, r, kappa, theta, xi, rho, "call")
    put = heston_price(S0, v0, K, T, r, kappa, theta, xi, rho, "put")
    parity = call - put - S0 + K * np.exp(-r * T)
    assert abs(parity) < 1e-3


def test_heston_bs_limit():
    """When vol-of-vol → 0 and mean reversion strong, Heston ≈ BS with vol=sqrt(theta)."""
    S0, v0, K, T, r = 100.0, 0.04, 100.0, 1.0, 0.05
    kappa, theta, xi, rho = 50.0, 0.04, 0.001, 0.0
    heston = heston_price(S0, v0, K, T, r, kappa, theta, xi, rho)
    bs = black_scholes_price(S0, K, T, r, np.sqrt(theta))
    assert abs(heston - bs) < 0.5


def test_simulation_moments():
    S0, v0, T, r = 100.0, 0.04, 1.0, 0.05
    kappa, theta, xi, rho = 2.0, 0.04, 0.3, -0.5
    S, v = simulate_heston_paths(S0, v0, T, r, kappa, theta, xi, rho, n_paths=5000, n_steps=252, seed=42)
    # Terminal mean of S should be close to forward
    mean_S = np.mean(S[:, -1])
    forward = S0 * np.exp(r * T)
    assert abs(mean_S - forward) / forward < 0.05
