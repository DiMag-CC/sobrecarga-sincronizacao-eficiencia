"""
plots.py — Generate all figures from the paper.

Paper: "Amdahl na Prática" — Diego Magnata, CESAR School

Figure 1: Two-panel figure
  (a) Speedup observed vs. Amdahl fitted vs. ideal linear
  (b) Efficiency observed vs. Amdahl fitted
  Green circle marks empirical peak at n=11.
  Error bars = ±1 std propagated from T(n).
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path
from typing import Optional

from src.analysis.amdahl_fit import amdahl_speedup, amdahl_efficiency, predict_speedup_curve
from src.analysis.metrics import compute_speedup_error


# Style configuration
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'font.family': 'serif',
})


def figure1_speedup_efficiency(
    metrics_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    p_fit: float,
    output_path: str = 'results/figures/figure1_speedup_efficiency.png',
    physical_cores: int = 11,
) -> None:
    """
    Generate Figure 1 from the paper: two-panel speedup and efficiency plot.

    Args:
        metrics_df: DataFrame with columns [n, T_mean, T_std, Speedup, Efficiency_pct].
        raw_df: Raw data DataFrame for computing error bars.
        p_fit: Fitted parallel fraction from Amdahl regression.
        output_path: Path to save the figure.
        physical_cores: Number of physical cores (for peak annotation).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    n_vals = metrics_df['n'].values
    speedup_obs = metrics_df['Speedup'].values
    eff_obs = metrics_df['Efficiency_pct'].values
    t_mean = metrics_df['T_mean'].values
    t_std = metrics_df['T_std'].values

    # Compute speedup error bars via error propagation
    t1_mean = t_mean[0]
    t1_std = t_std[0]
    speedup_err = np.array([
        compute_speedup_error(t1_mean, t1_std, tm, ts) if n > 1 else 0.0
        for n, tm, ts in zip(n_vals, t_mean, t_std)
    ])
    # Efficiency error = speedup_error / n * 100
    eff_err = np.array([
        se / n * 100.0 if n > 1 else 0.0
        for n, se in zip(n_vals, speedup_err)
    ])

    # Smooth Amdahl curve
    n_smooth, s_smooth = predict_speedup_curve(p_fit, n_max=24, n_points=200)
    eff_smooth = amdahl_efficiency(n_smooth, p_fit)

    # Ideal linear
    n_ideal = np.linspace(1, 24, 100)
    s_ideal = n_ideal

    # ---- Panel (a): Speedup ----
    ax1.set_title(f'(a) Speedup: Observado vs. Amdahl Ajustado')

    # Ideal linear
    ax1.plot(n_ideal, s_ideal, '--', color='#aaaaaa', linewidth=1.2,
             label='Speedup ideal (linear)')

    # Amdahl curve
    ax1.plot(n_smooth, s_smooth, '-', color='#2196F3', linewidth=2,
             label=f'Amdahl ajustado (p={p_fit:.3f})')

    # Observed with error bars
    ax1.errorbar(n_vals, speedup_obs, yerr=speedup_err,
                 fmt='s', color='#E53935', markersize=7, capsize=4,
                 linewidth=1.5, markeredgewidth=1.5,
                 label=f'Speedup observado (média ± DP, {raw_df["repetition"].nunique()} execuções)')

    # Peak marker at n=physical_cores
    peak_idx = np.argmax(speedup_obs)
    ax1.plot(n_vals[peak_idx], speedup_obs[peak_idx], 'o',
             color='#4CAF50', markersize=14, markerfacecolor='none',
             markeredgewidth=2.5, label=f'Pico empírico (n={n_vals[peak_idx]})')

    ax1.set_xlabel('Número de threads (n)')
    ax1.set_ylabel('Speedup S(n)')
    ax1.set_xticks(n_vals)
    ax1.set_xlim(0, 24)
    ax1.set_ylim(0, max(speedup_obs) * 1.3)
    ax1.legend(loc='upper left', framealpha=0.9)
    ax1.grid(True, alpha=0.3)

    # ---- Panel (b): Efficiency ----
    ax2.set_title(f'(b) Eficiência: Observada vs. Amdahl Ajustado')

    # Amdahl curve
    ax2.plot(n_smooth, eff_smooth, '-', color='#2196F3', linewidth=2,
             label=f'Amdahl ajustado (p={p_fit:.3f})')

    # Observed with error bars
    ax2.errorbar(n_vals, eff_obs, yerr=eff_err,
                 fmt='s', color='#E53935', markersize=7, capsize=4,
                 linewidth=1.5, markeredgewidth=1.5,
                 label=f'Eficiência observada (média ± DP)')

    # Peak marker
    ax2.plot(n_vals[peak_idx], eff_obs[peak_idx], 'o',
             color='#4CAF50', markersize=14, markerfacecolor='none',
             markeredgewidth=2.5)

    ax2.set_xlabel('Número de threads (n)')
    ax2.set_ylabel('Eficiência (%)')
    ax2.set_xticks(n_vals)
    ax2.set_xlim(0, 24)
    ax2.set_ylim(0, 110)
    ax2.legend(loc='upper right', framealpha=0.9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[Figure 1] Saved to {output_path}")


def figure_cv_analysis(
    metrics_df: pd.DataFrame,
    output_path: str = 'results/figures/figure_cv_analysis.png',
) -> None:
    """
    Generate supplementary figure: Coefficient of Variation vs. thread count.

    Shows the transition from stable (CV < 10%) to unstable (CV > 10%)
    measurement regime.

    Args:
        metrics_df: DataFrame with columns [n, CV_pct].
        output_path: Path to save the figure.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    n_vals = metrics_df['n'].values
    cv_vals = metrics_df['CV_pct'].values

    # Color bars by regime
    colors = ['#4CAF50' if cv < 10 else '#E53935' for cv in cv_vals]

    bars = ax.bar(range(len(n_vals)), cv_vals, color=colors, edgecolor='white',
                  linewidth=0.8, width=0.6)

    # Threshold line
    ax.axhline(y=10, color='#FF9800', linestyle='--', linewidth=1.5,
               label='Limiar estável/instável (10%)')

    ax.set_xlabel('Número de threads (n)')
    ax.set_ylabel('Coeficiente de Variação (%)')
    ax.set_title('Instabilidade Crescente: CV por Configuração de Threads')
    ax.set_xticks(range(len(n_vals)))
    ax.set_xticklabels(n_vals)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # Annotate values
    for i, (bar, cv) in enumerate(zip(bars, cv_vals)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f'{cv:.1f}%', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[CV Analysis] Saved to {output_path}")


def figure_cache_contention(
    thread_values: list,
    l3_total_mib: float = 24.0,
    matrix_mib: float = 11.0,
    output_path: str = 'results/figures/figure_cache_contention.png',
) -> None:
    """
    Generate supplementary figure: L3 cache per thread vs. matrix size.

    Args:
        thread_values: List of thread counts.
        l3_total_mib: Total L3 cache in MiB.
        matrix_mib: Size of one matrix in MiB.
        output_path: Path to save the figure.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    l3_per = [l3_total_mib / n for n in thread_values]

    ax.bar(range(len(thread_values)), l3_per, color='#42A5F5',
           edgecolor='white', linewidth=0.8, width=0.6, label='L3 por thread')
    ax.axhline(y=matrix_mib, color='#E53935', linestyle='--', linewidth=2,
               label=f'Tamanho de 1 matriz ({matrix_mib:.0f} MiB)')

    ax.set_xlabel('Número de threads (n)')
    ax.set_ylabel('Cache L3 por Thread (MiB)')
    ax.set_title('Contenção de Cache L3: Divisão por Thread')
    ax.set_xticks(range(len(thread_values)))
    ax.set_xticklabels(thread_values)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    for i, (n, l3) in enumerate(zip(thread_values, l3_per)):
        ax.text(i, l3 + 0.3, f'{l3:.1f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[Cache Contention] Saved to {output_path}")


def figure_gap_analysis(
    metrics_df: pd.DataFrame,
    p_fit: float,
    output_path: str = 'results/figures/figure_gap_analysis.png',
) -> None:
    """
    Generate supplementary figure: Gap between Amdahl predicted and
    observed efficiency.

    Args:
        metrics_df: DataFrame with columns [n, Efficiency_pct].
        p_fit: Fitted parallel fraction.
        output_path: Path to save the figure.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    n_vals = metrics_df['n'].values.astype(float)
    eff_obs = metrics_df['Efficiency_pct'].values
    eff_amdahl = amdahl_efficiency(n_vals, p_fit)
    gap = eff_amdahl - eff_obs

    colors = ['#4CAF50' if g < 0 else '#E53935' for g in gap]

    bars = ax.bar(range(len(n_vals)), gap, color=colors, edgecolor='white',
                  linewidth=0.8, width=0.6)

    ax.axhline(y=0, color='black', linewidth=0.8)
    ax.set_xlabel('Número de threads (n)')
    ax.set_ylabel('Gap (pp): Amdahl − Observado')
    ax.set_title('Gap entre Eficiência Amdahl e Observada')
    ax.set_xticks(range(len(n_vals)))
    ax.set_xticklabels(n_vals.astype(int))
    ax.grid(True, alpha=0.3, axis='y')

    for i, (bar, g) in enumerate(zip(bars, gap)):
        y_pos = bar.get_height() + (0.3 if g >= 0 else -1.5)
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                f'{g:+.1f}', ha='center', va='bottom', fontsize=9)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#4CAF50', label='Observado > Amdahl (gap < 0)'),
        Patch(facecolor='#E53935', label='Observado < Amdahl (gap > 0)'),
    ]
    ax.legend(handles=legend_elements, loc='lower left')

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[Gap Analysis] Saved to {output_path}")
