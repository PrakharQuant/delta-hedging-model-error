"""
Error statistics, VaR/CVaR, and convergence analysis.
"""

import numpy as np
from scipy.stats import norm


def error_statistics(errors, alpha=0.95):
    """
    Mean, std, VaR, CVaR of hedging errors.
    VaR/CVaR on the loss side (negative errors are losses for the hedger).
    """
    mean = float(np.mean(errors))
    std = float(np.std(errors, ddof=1))
    # Loss = -error (positive loss bad)
    losses = -errors
    var = float(np.quantile(losses, alpha))
    cvar = float(np.mean(losses[losses >= var]))
    return {
        "mean": mean,
        "std": std,
        "var": var,
        "cvar": cvar,
        "n": len(errors),
    }


def fit_convergence_slope(freqs, stds):
    """
    Log-log linear regression of std vs rebalances-per-year.
    Returns slope and intercept.
    """
    log_f = np.log(np.asarray(freqs))
    log_s = np.log(np.asarray(stds))
    # Simple least squares
    A = np.vstack([log_f, np.ones(len(log_f))]).T
    slope, intercept = np.linalg.lstsq(A, log_s, rcond=None)[0]
    return float(slope), float(intercept)
