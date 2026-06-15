"""
metrics.py — Compute speedup, efficiency, and coefficient of variation.

Paper: "Amdahl na Prática" — Diego Magnata, CESAR School
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple


def compute_speedup(t1_mean: float, tn_mean: float) -> float:
    """
    Compute speedup: S(n) = T(1) / T(n).

    Args:
        t1_mean: Mean execution time with 1 thread (baseline).
        tn_mean: Mean execution time with n threads.

    Returns:
        Speedup ratio.

    Raises:
        ValueError: If tn_mean is zero or negative.
    """
    if tn_mean <= 0:
        raise ValueError(f"T(n) must be positive, got {tn_mean}")
    return t1_mean / tn_mean


def compute_efficiency(speedup: float, n_threads: int) -> float:
    """
    Compute parallel efficiency: E(n) = S(n) / n × 100%.

    Args:
        speedup: Speedup value S(n).
        n_threads: Number of threads.

    Returns:
        Efficiency as percentage.

    Raises:
        ValueError: If n_threads < 1.
    """
    if n_threads < 1:
        raise ValueError(f"n_threads must be >= 1, got {n_threads}")
    return (speedup / n_threads) * 100.0


def compute_cv(times: np.ndarray) -> float:
    """
    Compute coefficient of variation: CV = (std / mean) × 100%.

    Args:
        times: Array of execution times from repetitions.

    Returns:
        Coefficient of variation as percentage.
    """
    mean_t = np.mean(times)
    if mean_t == 0:
        return 0.0
    return (np.std(times, ddof=1) / mean_t) * 100.0


def compute_all_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all metrics from raw experimental data.

    Args:
        df: DataFrame with columns ['threads', 'repetition', 'time_s'].

    Returns:
        DataFrame with one row per thread configuration containing:
        n, T_mean, T_std, CV, Speedup, Efficiency.
    """
    thread_values = sorted(df['threads'].unique())

    # Baseline: mean time with 1 thread
    t1_times = df[df['threads'] == 1]['time_s'].values
    t1_mean = np.mean(t1_times)

    rows = []
    for n in thread_values:
        times = df[df['threads'] == n]['time_s'].values
        t_mean = np.mean(times)
        t_std = np.std(times, ddof=1)
        cv = compute_cv(times)
        speedup = compute_speedup(t1_mean, t_mean)
        efficiency = compute_efficiency(speedup, n)

        rows.append({
            'n': n,
            'T_mean': round(t_mean, 4),
            'T_std': round(t_std, 4),
            'CV_pct': round(cv, 1),
            'Speedup': round(speedup, 3),
            'Efficiency_pct': round(efficiency, 2),
            'n_reps': len(times),
        })

    return pd.DataFrame(rows)


def compute_speedup_error(
    t1_mean: float, t1_std: float,
    tn_mean: float, tn_std: float
) -> float:
    """
    Propagate uncertainty in speedup S = T1/Tn using standard error propagation.

    δS/S = sqrt((δT1/T1)² + (δTn/Tn)²)

    Args:
        t1_mean: Mean of T(1).
        t1_std: Std dev of T(1).
        tn_mean: Mean of T(n).
        tn_std: Std dev of T(n).

    Returns:
        Standard deviation of speedup.
    """
    s = t1_mean / tn_mean
    rel_err = np.sqrt((t1_std / t1_mean) ** 2 + (tn_std / tn_mean) ** 2)
    return s * rel_err
