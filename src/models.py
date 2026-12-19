"""
Models for the delta-hedging model-error experiment.

True data-generating process: Heston stochastic volatility.
Pricing and Greeks: semi-analytical Heston (via characteristic function)
and closed-form Black-Scholes.
"""

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm


def heston_characteristic_function(phi, S0, v0, K, T, r, kappa, theta, xi, rho, j=1):
    """
    Heston characteristic function for the log-spot.
    j=1 for P1 (stock measure), j=2 for P2 (risk-neutral).
    """
    if j == 1:
        u = 0.5
        b = kappa - rho * xi
    else:
        u = -0.5
        b = kappa

    a = kappa * theta
    x = np.log(S0)
    d = np.sqrt((rho * xi * phi * 1j - b) ** 2 - xi ** 2 * (2 * u * phi * 1j - phi ** 2))
    g = (b - rho * xi * phi * 1j + d) / (b - rho * xi * phi * 1j - d)

    C = (r * phi * 1j * T
         + (a / xi ** 2) * ((b - rho * xi * phi * 1j + d) * T
                            - 2 * np.log((1 - g * np.exp(d * T)) / (1 - g))))
    D = ((b - rho * xi * phi * 1j + d) / xi ** 2
         * (1 - np.exp(d * T)) / (1 - g * np.exp(d * T)))

    return np.exp(C + D * v0 + 1j * phi * x)


def heston_price(S0, v0, K, T, r, kappa, theta, xi, rho, option_type="call"):
    """
    European call/put price under Heston via numerical integration of the CF.
    """
    def integrand(phi, j):
        cf = heston_characteristic_function(phi, S0, v0, K, T, r, kappa, theta, xi, rho, j)
        return np.real(np.exp(-1j * phi * np.log(K)) * cf / (1j * phi))

    # P1 and P2
    P1 = 0.5 + (1 / np.pi) * quad(lambda phi: integrand(phi, 1), 0, 100, limit=200)[0]
    P2 = 0.5 + (1 / np.pi) * quad(lambda phi: integrand(phi, 2), 0, 100, limit=200)[0]

    call = S0 * P1 - K * np.exp(-r * T) * P2
    if option_type == "call":
        return max(call, 0.0)
    else:
        # put via put-call parity
        return max(call - S0 + K * np.exp(-r * T), 0.0)


def heston_delta(S0, v0, K, T, r, kappa, theta, xi, rho, option_type="call", eps=1e-4):
    """
    Delta via central finite difference on the price (robust and simple).
    """
    price_up = heston_price(S0 + eps, v0, K, T, r, kappa, theta, xi, rho, option_type)
    price_down = heston_price(S0 - eps, v0, K, T, r, kappa, theta, xi, rho, option_type)
    return (price_up - price_down) / (2 * eps)


def black_scholes_price(S, K, T, r, sigma, option_type="call"):
    """Closed-form Black-Scholes price."""
    if T <= 0:
        if option_type == "call":
            return max(S - K, 0.0)
        return max(K - S, 0.0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def black_scholes_delta(S, K, T, r, sigma, option_type="call"):
    """Black-Scholes delta."""
    if T <= 0:
        if option_type == "call":
            return 1.0 if S > K else 0.0
        return -1.0 if S < K else 0.0
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    if option_type == "call":
        return norm.cdf(d1)
    return norm.cdf(d1) - 1.0


def simulate_heston_paths(S0, v0, T, r, kappa, theta, xi, rho,
                          n_paths, n_steps, seed=42):
    """
    Euler-Maruyama simulation of Heston paths.
    Variance is reflected at zero to keep it non-negative.
    Returns S and v arrays of shape (n_paths, n_steps+1).
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    S = np.zeros((n_paths, n_steps + 1))
    v = np.zeros((n_paths, n_steps + 1))
    S[:, 0] = S0
    v[:, 0] = v0

    # Correlated Brownian increments
    Z1 = rng.standard_normal((n_paths, n_steps))
    Z2 = rng.standard_normal((n_paths, n_steps))
    W1 = Z1
    W2 = rho * Z1 + np.sqrt(1 - rho ** 2) * Z2

    for t in range(n_steps):
        sqrt_v = np.sqrt(np.maximum(v[:, t], 0.0))
        S[:, t + 1] = S[:, t] * np.exp(
            (r - 0.5 * v[:, t]) * dt + sqrt_v * np.sqrt(dt) * W1[:, t]
        )
        v[:, t + 1] = v[:, t] + kappa * (theta - v[:, t]) * dt + xi * sqrt_v * np.sqrt(dt) * W2[:, t]
        # Reflection
        v[:, t + 1] = np.maximum(v[:, t + 1], 0.0)

    return S, v
