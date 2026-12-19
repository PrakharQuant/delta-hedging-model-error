"""
Delta-hedging engine.

Tracks a short European call, financed cash account, and discrete rebalancing
under three delta rules.
"""

import numpy as np
from .models import heston_delta, black_scholes_delta


def compute_deltas(S, v, K, tau, r, params, rule, fixed_sigma=None):
    """
    Compute delta for a given rule at the current state.
    rule: 'heston', 'bs', 'naive'
    """
    if tau <= 1e-8:
        return 1.0 if S > K else 0.0

    if rule == "heston":
        return heston_delta(
            S, v, K, tau, r,
            params["kappa"], params["theta"], params["xi"], params["rho"]
        )
    elif rule == "bs":
        sigma = fixed_sigma if fixed_sigma is not None else np.sqrt(params["theta"])
        return black_scholes_delta(S, K, tau, r, sigma)
    elif rule == "naive":
        return 0.5
    else:
        raise ValueError(f"Unknown delta rule: {rule}")


def run_hedge_on_paths(S_paths, v_paths, K, T, r, params,
                       rebalance_every, rule, fixed_sigma=None,
                       initial_premium=None):
    """
    Run discrete delta hedge on many paths.

    S_paths, v_paths: (n_paths, n_steps+1)
    rebalance_every: integer step interval (1 = every step)
    Returns array of terminal hedging errors (portfolio value - payoff).
    """
    n_paths, n_steps_plus = S_paths.shape
    n_steps = n_steps_plus - 1
    dt = T / n_steps

    errors = np.zeros(n_paths)

    for i in range(n_paths):
        cash = initial_premium if initial_premium is not None else 0.0
        shares = 0.0
        last_rebalance = 0

        for t in range(n_steps):
            # Interest on cash
            cash *= np.exp(r * dt)

            # Rebalance?
            if t % rebalance_every == 0 or t == 0:
                tau = T - t * dt
                delta = compute_deltas(
                    S_paths[i, t], v_paths[i, t], K, tau, r, params, rule, fixed_sigma
                )
                # Trade
                trade = delta - shares
                cash -= trade * S_paths[i, t]
                shares = delta
                last_rebalance = t

        # Final settlement
        payoff = max(S_paths[i, -1] - K, 0.0)
        portfolio = cash + shares * S_paths[i, -1]
        errors[i] = portfolio - payoff

    return errors
