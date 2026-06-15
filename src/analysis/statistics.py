"""
statistics.py — Descriptive statistics, variance analysis, and
                cache contention calculations.

Paper: "Amdahl na Prática" — Diego Magnata, CESAR School
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple


def descriptive_stats(times: np.ndarray) -> Dict[str, float]:
    """
    Compute descriptive statistics for a set of time measurements.

    Args:
        times: Array of execution times.

    Returns:
        Dictionary with mean, std, cv, min, max, median, n.
    """
    n = len(times)
    mean = np.mean(times)
    std = np.std(times, ddof=1) if n > 1 else 0.0
    cv = (std / mean * 100.0) if mean > 0 else 0.0

    return {
        'mean': round(mean, 4),
        'std': round(std, 4),
        'cv_pct': round(cv, 1),
        'min': round(np.min(times), 4),
        'max': round(np.max(times), 4),
        'median': round(np.median(times), 4),
        'n': n,
    }


def variance_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze measurement variance across thread configurations.

    Identifies CV regime transitions (stable vs. unstable).

    Args:
        df: DataFrame with columns ['threads', 'time_s'].

    Returns:
        DataFrame with variance metrics per thread count.
    """
    thread_values = sorted(df['threads'].unique())
    rows = []

    for n in thread_values:
        times = df[df['threads'] == n]['time_s'].values
        stats = descriptive_stats(times)
        regime = 'stable' if stats['cv_pct'] < 10.0 else 'unstable'

        rows.append({
            'n': n,
            'mean': stats['mean'],
            'std': stats['std'],
            'cv_pct': stats['cv_pct'],
            'min': stats['min'],
            'max': stats['max'],
            'range': round(stats['max'] - stats['min'], 4),
            'regime': regime,
        })

    return pd.DataFrame(rows)


def cache_l3_per_thread(
    l3_total_mib: float,
    n_threads: int,
) -> float:
    """
    Compute effective L3 cache per thread assuming equal sharing.

    Args:
        l3_total_mib: Total shared L3 cache in MiB.
        n_threads: Number of active threads.

    Returns:
        L3 per thread in MiB.
    """
    if n_threads < 1:
        raise ValueError(f"n_threads must be >= 1, got {n_threads}")
    return l3_total_mib / n_threads


def cache_analysis_table(
    thread_values: List[int],
    l3_total_mib: float = 24.0,
    matrix_size: int = 1200,
    element_bytes: int = 8,
) -> pd.DataFrame:
    """
    Generate cache contention analysis table.

    Computes L3 per thread and whether a single matrix fits in cache.

    Args:
        thread_values: List of thread counts.
        l3_total_mib: Total L3 cache (MiB).
        matrix_size: N for NxN matrix.
        element_bytes: Bytes per element (8 for double).

    Returns:
        DataFrame with cache analysis per thread configuration.
    """
    matrix_mib = (matrix_size ** 2 * element_bytes) / (1024 ** 2)
    three_matrices_mib = 3 * matrix_mib

    rows = []
    for n in thread_values:
        l3_per = cache_l3_per_thread(l3_total_mib, n)
        fits_one = l3_per >= matrix_mib
        fits_workset = l3_per >= (three_matrices_mib / n)

        rows.append({
            'n': n,
            'L3_per_thread_MiB': round(l3_per, 1),
            'matrix_MiB': round(matrix_mib, 1),
            'fits_single_matrix': fits_one,
            'contention_level': (
                'none' if l3_per >= matrix_mib * 2 else
                'low' if l3_per >= matrix_mib else
                'moderate' if l3_per >= matrix_mib / 2 else
                'severe'
            ),
        })

    return pd.DataFrame(rows)


def outlier_sensitivity(
    df: pd.DataFrame,
    thread_count: int,
) -> Dict[str, float]:
    """
    Perform outlier sensitivity analysis for a specific thread count.

    Computes metrics with and without the most extreme measurement.

    Paper context: for n=22, one of five repetitions (0.361s) is ~70%
    higher than the mean of the other four (0.229s).

    Args:
        df: DataFrame with columns ['threads', 'time_s'].
        thread_count: Thread count to analyze.

    Returns:
        Dictionary with full and trimmed statistics.
    """
    times = df[df['threads'] == thread_count]['time_s'].values
    t1_mean = df[df['threads'] == 1]['time_s'].mean()

    # Full dataset
    full_mean = np.mean(times)
    full_std = np.std(times, ddof=1)
    full_speedup = t1_mean / full_mean
    full_eff = full_speedup / thread_count * 100

    # Remove max outlier
    idx_max = np.argmax(times)
    trimmed = np.delete(times, idx_max)
    trim_mean = np.mean(trimmed)
    trim_std = np.std(trimmed, ddof=1)
    trim_speedup = t1_mean / trim_mean
    trim_eff = trim_speedup / thread_count * 100

    outlier_value = times[idx_max]
    ratio = outlier_value / trim_mean

    return {
        'thread_count': thread_count,
        'outlier_value': round(outlier_value, 4),
        'outlier_ratio': round(ratio, 2),
        'full_mean': round(full_mean, 4),
        'full_std': round(full_std, 4),
        'full_speedup': round(full_speedup, 3),
        'full_efficiency_pct': round(full_eff, 2),
        'trimmed_mean': round(trim_mean, 4),
        'trimmed_std': round(trim_std, 4),
        'trimmed_speedup': round(trim_speedup, 3),
        'trimmed_efficiency_pct': round(trim_eff, 2),
    }
