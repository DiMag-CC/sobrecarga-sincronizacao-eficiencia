#!/usr/bin/env python3
"""
run_analysis.py — Complete analysis pipeline.

Reads raw data, computes all metrics, fits Amdahl's Law,
generates tables, figures, and saves results.

Usage:
    python scripts/run_analysis.py
"""

import sys
import logging
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.analysis.metrics import compute_all_metrics
from src.analysis.amdahl_fit import fit_amdahl, amdahl_efficiency, compute_gap
from src.analysis.statistics import (
    variance_analysis,
    cache_analysis_table,
    outlier_sensitivity,
)
from src.visualization.plots import (
    figure1_speedup_efficiency,
    figure_cv_analysis,
    figure_cache_contention,
    figure_gap_analysis,
)

# Ensure log directory exists before configuring logging
Path('results/logs').mkdir(parents=True, exist_ok=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('results/logs/analysis.log', mode='w'),
    ],
)
logger = logging.getLogger(__name__)


def main():
    """Run the complete analysis pipeline."""
    logger.info("=" * 70)
    logger.info("Amdahl WSL2 SMT Overhead — Complete Analysis Pipeline")
    logger.info("=" * 70)

    # Ensure output directories exist
    for d in ['results/tables', 'results/figures', 'results/logs',
              'data/processed']:
        Path(d).mkdir(parents=True, exist_ok=True)

    # ── Step 1: Load raw data ──
    logger.info("[1/7] Loading raw data...")
    raw_df = pd.read_csv('data/raw/resultados.csv')
    logger.info(f"  Loaded {len(raw_df)} rows: "
                f"{raw_df['threads'].nunique()} thread configs × "
                f"{raw_df['repetition'].nunique()} repetitions")

    # ── Step 2: Compute metrics ──
    logger.info("[2/7] Computing metrics (speedup, efficiency, CV)...")
    metrics_df = compute_all_metrics(raw_df)
    logger.info(f"  Metrics computed for n = {metrics_df['n'].tolist()}")
    logger.info(f"  Speedup range: {metrics_df['Speedup'].min():.3f}x "
                f"to {metrics_df['Speedup'].max():.3f}x")
    logger.info(f"  Peak speedup at n = "
                f"{metrics_df.loc[metrics_df['Speedup'].idxmax(), 'n']}")

    # ── Step 3: Fit Amdahl's Law ──
    logger.info("[3/7] Fitting Amdahl's Law via non-linear regression...")
    fit_result = fit_amdahl(
        n_threads=metrics_df['n'].values,
        speedup_observed=metrics_df['Speedup'].values,
    )
    logger.info(f"  p = {fit_result.p:.4f} ± {fit_result.p_stderr:.4f}")
    logger.info(f"  (1-p) = {fit_result.serial_fraction:.4f} "
                f"(effective overhead fraction)")
    logger.info(f"  S_max = {fit_result.s_max:.2f}x")
    logger.info(f"  R² = {fit_result.r_squared:.4f}")

    # Compute Amdahl efficiency and gap
    n_vals = metrics_df['n'].values.astype(float)
    eff_amdahl = amdahl_efficiency(n_vals, fit_result.p)
    gap = compute_gap(n_vals, metrics_df['Efficiency_pct'].values, fit_result.p)
    metrics_df['Eff_Amdahl_pct'] = np.round(eff_amdahl, 2)
    metrics_df['Gap_pp'] = np.round(gap, 2)

    # ── Step 4: Variance and outlier analysis ──
    logger.info("[4/7] Performing variance and outlier analysis...")
    var_df = variance_analysis(raw_df)

    # Outlier sensitivity for n=22
    outlier_result = outlier_sensitivity(raw_df, 22)
    logger.info(f"  n=22 outlier: {outlier_result['outlier_value']:.4f}s "
                f"({outlier_result['outlier_ratio']:.2f}x trimmed mean)")
    logger.info(f"  n=22 full: speedup={outlier_result['full_speedup']:.3f}x, "
                f"eff={outlier_result['full_efficiency_pct']:.2f}%")
    logger.info(f"  n=22 trimmed: speedup={outlier_result['trimmed_speedup']:.3f}x, "
                f"eff={outlier_result['trimmed_efficiency_pct']:.2f}%")

    # ── Step 5: Cache analysis ──
    logger.info("[5/7] Computing cache contention analysis...")
    cache_df = cache_analysis_table(
        thread_values=metrics_df['n'].tolist(),
        l3_total_mib=24.0,
        matrix_size=1200,
        element_bytes=8,
    )

    # ── Step 6: Save tables ──
    logger.info("[6/7] Saving tables...")

    # Table 2: Complete results (main paper table)
    table2 = metrics_df[['n', 'T_mean', 'T_std', 'CV_pct', 'Speedup',
                          'Efficiency_pct', 'Eff_Amdahl_pct', 'Gap_pp']].copy()
    table2.columns = ['n', 'T(n) (s)', 'DP (s)', 'CV (%)', 'Speedup',
                       'Ef. (%)', 'Ef. Amdahl (%)', 'Gap (pp)']
    table2.to_csv('results/tables/table2_results.csv', index=False)
    table2.to_latex('results/tables/table2_results.tex', index=False,
                    float_format='%.2f', caption='Resultados completos: '
                    '7 configurações de threads, 5 repetições cada.',
                    label='tab:results')
    logger.info("  Table 2 (main results) saved")

    # Table 3: Cache L3 per thread
    cache_df.to_csv('results/tables/table3_cache.csv', index=False)
    logger.info("  Table 3 (cache analysis) saved")

    # Variance analysis table
    var_df.to_csv('results/tables/variance_analysis.csv', index=False)
    logger.info("  Variance analysis table saved")

    # Amdahl fit summary
    fit_summary = pd.DataFrame([{
        'p': fit_result.p,
        'p_stderr': fit_result.p_stderr,
        'serial_fraction': fit_result.serial_fraction,
        'S_max': fit_result.s_max,
        'R_squared': fit_result.r_squared,
        'n_points': fit_result.n_points,
    }])
    fit_summary.to_csv('results/tables/amdahl_fit_summary.csv', index=False)
    logger.info("  Amdahl fit summary saved")

    # Processed data
    metrics_df.to_csv('data/processed/metrics.csv', index=False)
    logger.info("  Processed metrics saved to data/processed/metrics.csv")

    # ── Step 7: Generate figures ──
    logger.info("[7/7] Generating figures...")

    figure1_speedup_efficiency(
        metrics_df=metrics_df,
        raw_df=raw_df,
        p_fit=fit_result.p,
        output_path='results/figures/figure1_speedup_efficiency.png',
    )

    figure_cv_analysis(
        metrics_df=metrics_df,
        output_path='results/figures/figure_cv_analysis.png',
    )

    figure_cache_contention(
        thread_values=metrics_df['n'].tolist(),
        l3_total_mib=24.0,
        matrix_mib=11.0,
        output_path='results/figures/figure_cache_contention.png',
    )

    figure_gap_analysis(
        metrics_df=metrics_df,
        p_fit=fit_result.p,
        output_path='results/figures/figure_gap_analysis.png',
    )

    # ── Summary ──
    logger.info("=" * 70)
    logger.info("ANALYSIS COMPLETE — Summary of Key Results")
    logger.info("=" * 70)
    logger.info(f"  Amdahl fit: p = {fit_result.p} ± {fit_result.p_stderr}")
    logger.info(f"  Effective overhead: (1-p) = {fit_result.serial_fraction:.1%}")
    logger.info(f"  Peak speedup: {metrics_df['Speedup'].max():.3f}x "
                f"at n={metrics_df.loc[metrics_df['Speedup'].idxmax(), 'n']}")
    logger.info(f"  Speedup at n=22: {metrics_df[metrics_df['n']==22]['Speedup'].values[0]:.3f}x "
                f"(BELOW peak — non-monotonic)")
    logger.info(f"  CV regime transition: stable (≤11 threads) → "
                f"unstable (≥16 threads)")
    logger.info("")
    logger.info("Output files:")
    logger.info("  Tables:  results/tables/")
    logger.info("  Figures: results/figures/")
    logger.info("  Logs:    results/logs/analysis.log")
    logger.info("  Data:    data/processed/metrics.csv")


if __name__ == '__main__':
    main()
