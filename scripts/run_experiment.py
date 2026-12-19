#!/usr/bin/env python3
"""
Main reproducible experiment: model error in delta hedging under Heston.
"""

import json
import os
import sys
import numpy as np

# Allow running from repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import simulate_heston_paths, heston_price
from src.hedging import run_hedge_on_paths
from src.metrics import error_statistics, fit_convergence_slope


def main():
    # Fixed parameters (reproducible)
    S0 = 100.0
    v0 = 0.04
    K = 100.0
    T = 1.0
    r = 0.05
    params = {"kappa": 2.0, "theta": 0.04, "xi": 0.5, "rho": -0.7}

    n_paths = 500  # increase for production runs (slower)
    n_steps = 252  # daily steps
    seed = 42

    print("Simulating Heston paths...")
    S, v = simulate_heston_paths(
        S0, v0, T, r, **params, n_paths=n_paths, n_steps=n_steps, seed=seed
    )

    premium = heston_price(S0, v0, K, T, r, **params)
    print(f"Heston call premium: {premium:.4f}")

    # Fixed vol for misspecified BS (sqrt of long-run variance)
    fixed_sigma = np.sqrt(params["theta"])

    rules = ["heston", "bs", "naive"]
    # Rebalance every N steps: daily=1, weekly≈5, monthly≈21, quarterly≈63
    rebalance_map = {1: 252, 5: 50, 21: 12, 63: 4}  # steps_between -> rebalances_per_year
    frequencies = list(rebalance_map.values())

    results = {}

    for rule in rules:
        results[rule] = {}
        for steps_between, freq in rebalance_map.items():
            print(f"Running {rule} hedge, rebalance every {steps_between} steps ({freq}/yr)...")
            errors = run_hedge_on_paths(
                S, v, K, T, r, params,
                rebalance_every=steps_between,
                rule=rule,
                fixed_sigma=fixed_sigma,
                initial_premium=premium,
            )
            stats = error_statistics(errors)
            results[rule][str(freq)] = {
                "stats": stats,
                "errors_sample": errors[:100].tolist(),  # small sample for inspection
            }
            print(f"  mean={stats['mean']:.3f}, std={stats['std']:.3f}, CVaR={stats['cvar']:.3f}")

    # Convergence slopes
    slopes = {}
    for rule in rules:
        stds = [results[rule][str(f)]["stats"]["std"] for f in frequencies]
        slope, intercept = fit_convergence_slope(frequencies, stds)
        slopes[rule] = {"slope": slope, "intercept": intercept}
        print(f"{rule} convergence slope: {slope:.3f}")

    results["slopes"] = slopes
    results["parameters"] = {
        "S0": S0, "v0": v0, "K": K, "T": T, "r": r,
        "params": params, "n_paths": n_paths, "fixed_sigma": fixed_sigma,
        "premium": premium,
    }

    os.makedirs("results", exist_ok=True)
    with open("results/experiment_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved results/experiment_results.json")


if __name__ == "__main__":
    main()
