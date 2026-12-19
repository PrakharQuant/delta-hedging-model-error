#!/usr/bin/env python3
"""
Generate figures for the README from experiment results.
"""

import json
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    with open("results/experiment_results.json") as f:
        data = json.load(f)

    rules = ["heston", "bs", "naive"]
    labels = {"heston": "Correct (Heston)", "bs": "Misspecified (BS)", "naive": "Naive (50%)"}
    colors = {"heston": "#2ecc71", "bs": "#e74c3c", "naive": "#95a5a6"}

    # 1. Histogram of errors at daily frequency (252)
    fig, ax = plt.subplots(figsize=(8, 5))
    for rule in rules:
        # Use sample; for full histogram we would store all, but for demo use the stats context
        # Here we approximate by sampling from reported mean/std for illustration if sample small
        sample = np.array(data[rule]["252"]["errors_sample"])
        ax.hist(sample, bins=30, alpha=0.6, label=labels[rule], color=colors[rule], density=True)
    ax.set_xlabel("Terminal hedging error (portfolio − payoff)")
    ax.set_ylabel("Density")
    ax.set_title("Hedging error distribution (daily rebalancing)")
    ax.legend()
    ax.axvline(0, color="k", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig("results/fig1_error_histogram.png", dpi=150)
    plt.close()

    # 2. Bar chart of CVaR across rules at daily
    fig, ax = plt.subplots(figsize=(6, 4))
    cvars = [data[rule]["252"]["stats"]["cvar"] for rule in rules]
    ax.bar([labels[r] for r in rules], cvars, color=[colors[r] for r in rules])
    ax.set_ylabel("95% CVaR of loss")
    ax.set_title("Model-error gap in tail risk (daily rebalancing)")
    fig.tight_layout()
    fig.savefig("results/fig2_cvar_bars.png", dpi=150)
    plt.close()

    # 3. Log-log convergence
    fig, ax = plt.subplots(figsize=(7, 5))
    freqs = [252, 50, 12, 4]
    for rule in rules:
        stds = [data[rule][str(f)]["stats"]["std"] for f in freqs]
        ax.loglog(freqs, stds, "o-", label=labels[rule], color=colors[rule])
        # Fitted line
        slope = data["slopes"][rule]["slope"]
        intercept = data["slopes"][rule]["intercept"]
        fit_stds = np.exp(intercept) * np.array(freqs) ** slope
        ax.loglog(freqs, fit_stds, "--", color=colors[rule], alpha=0.7)
    ax.set_xlabel("Rebalances per year")
    ax.set_ylabel("Std of hedging error")
    ax.set_title("Convergence of hedging error with rebalancing frequency")
    ax.legend()
    ax.grid(True, which="both", ls="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig("results/fig3_convergence.png", dpi=150)
    plt.close()

    print("Figures saved to results/")


if __name__ == "__main__":
    main()
