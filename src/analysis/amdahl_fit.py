"""
amdahl_fit.py — Fit Amdahl's Law to empirical speedup data via
                non-linear least squares regression.

Paper: "Amdahl na Prática" — Diego Magnata, CESAR School

Amdahl's Law:  S(n) = 1 / ((1 - p) + p/n)
  where p = parallel fraction, n = number of threads.

The fit uses all data points (not a single-point estimate) and reports
the parameter estimate with its standard error.
"""

import numpy as np
from scipy.optimize import curve_fit
from typing import Tuple, Dict, Optional
from dataclasses import dataclass


@dataclass
class AmdahlFitResult:
    """Result of Amdahl's Law non-linear regression."""
    p: float                    # Estimated parallel fraction
    p_stderr: float             # Standard error of p
    serial_fraction: float      # (1 - p)
    s_max: float                # Theoretical max speedup = 1/(1-p)
    residuals: np.ndarray       # S_observed - S_predicted
    r_squared: float            # Coefficient of determination
    n_points: int               # Number of data points used


def amdahl_speedup(n: np.ndarray, p: float) -> np.ndarray:
    """
    Amdahl's Law speedup model.

    S(n) = 1 / ((1 - p) + p/n)

    Args:
        n: Number of threads (array or scalar).
        p: Parallel fraction (0 <= p <= 1).

    Returns:
        Predicted speedup for each n.
    """
    return 1.0 / ((1.0 - p) + p / n)


def amdahl_efficiency(n: np.ndarray, p: float) -> np.ndarray:
    """
    Amdahl's Law efficiency model.

    E(n) = S(n) / n * 100%

    Args:
        n: Number of threads.
        p: Parallel fraction.

    Returns:
        Predicted efficiency (%) for each n.
    """
    s = amdahl_speedup(n, p)
    return (s / n) * 100.0


def fit_amdahl(
    n_threads: np.ndarray,
    speedup_observed: np.ndarray,
    p0: float = 0.9,
    bounds: Tuple = (0.0, 1.0),
) -> AmdahlFitResult:
    """
    Fit Amdahl's Law to observed speedup data via non-linear least squares.

    Uses scipy.optimize.curve_fit to minimize:
        sum_i (S_obs(n_i) - S_amdahl(n_i; p))^2

    Args:
        n_threads: Array of thread counts.
        speedup_observed: Array of observed speedup values.
        p0: Initial guess for p.
        bounds: Parameter bounds for p.

    Returns:
        AmdahlFitResult with fitted parameters and diagnostics.

    Raises:
        RuntimeError: If the fit does not converge.
    """
    n = np.asarray(n_threads, dtype=float)
    s_obs = np.asarray(speedup_observed, dtype=float)

    if len(n) != len(s_obs):
        raise ValueError("n_threads and speedup_observed must have same length")
    if len(n) < 2:
        raise ValueError("Need at least 2 data points for regression")

    try:
        popt, pcov = curve_fit(
            amdahl_speedup,
            n, s_obs,
            p0=[p0],
            bounds=([bounds[0]], [bounds[1]]),
            method='trf',
            maxfev=10000,
        )
    except RuntimeError as e:
        raise RuntimeError(f"Amdahl fit did not converge: {e}")

    p_fit = popt[0]
    p_stderr = np.sqrt(pcov[0, 0])

    # Residuals and R²
    s_pred = amdahl_speedup(n, p_fit)
    residuals = s_obs - s_pred
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((s_obs - np.mean(s_obs)) ** 2)
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    serial_fraction = 1.0 - p_fit
    s_max = 1.0 / serial_fraction if serial_fraction > 0 else float('inf')

    return AmdahlFitResult(
        p=round(p_fit, 4),
        p_stderr=round(p_stderr, 4),
        serial_fraction=round(serial_fraction, 4),
        s_max=round(s_max, 2),
        residuals=residuals,
        r_squared=round(r_squared, 4),
        n_points=len(n),
    )


def compute_gap(
    n_threads: np.ndarray,
    efficiency_observed: np.ndarray,
    p: float,
) -> np.ndarray:
    """
    Compute gap between Amdahl-predicted efficiency and observed efficiency.

    Gap = Efficiency_Amdahl - Efficiency_observed

    Positive gap: model over-predicts (observed is worse than model).
    Negative gap: model under-predicts (observed is better than model).

    Args:
        n_threads: Array of thread counts.
        efficiency_observed: Observed efficiency (%).
        p: Fitted parallel fraction.

    Returns:
        Array of gap values in percentage points.
    """
    eff_amdahl = amdahl_efficiency(np.asarray(n_threads, dtype=float), p)
    return eff_amdahl - efficiency_observed


def predict_speedup_curve(
    p: float,
    n_max: int = 22,
    n_points: int = 200,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a smooth Amdahl speedup curve for plotting.

    Args:
        p: Parallel fraction.
        n_max: Maximum number of threads.
        n_points: Number of points in the curve.

    Returns:
        Tuple of (n_values, speedup_values).
    """
    n = np.linspace(1, n_max, n_points)
    s = amdahl_speedup(n, p)
    return n, s
