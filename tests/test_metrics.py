"""Tests for metrics."""

import numpy as np
from src.metrics import error_statistics, fit_convergence_slope


def test_error_statistics():
    errors = np.array([-1.0, 0.0, 1.0, 2.0, -0.5])
    stats = error_statistics(errors)
    assert "mean" in stats
    assert "std" in stats
    assert "var" in stats
    assert "cvar" in stats
    assert stats["n"] == 5


def test_convergence_slope():
    freqs = [12, 52, 252]
    stds = [2.0, 1.0, 0.5]
    slope, intercept = fit_convergence_slope(freqs, stds)
    # Roughly -0.5 for pure discretisation
    assert slope < 0
