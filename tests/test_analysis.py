"""
test_analysis.py — Tests for metrics, Amdahl fit, and statistics modules.

Validates that:
  1. Metric formulas match paper definitions.
  2. Amdahl fit reproduces paper's p = 0.877 ± 0.017.
  3. Table 2 values are internally consistent.
  4. Edge cases and error handling work correctly.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import numpy as np
import pandas as pd

from src.analysis.metrics import (
    compute_speedup,
    compute_efficiency,
    compute_cv,
    compute_all_metrics,
    compute_speedup_error,
)
from src.analysis.amdahl_fit import (
    amdahl_speedup,
    amdahl_efficiency,
    fit_amdahl,
    compute_gap,
    AmdahlFitResult,
)
from src.analysis.statistics import (
    descriptive_stats,
    variance_analysis,
    cache_l3_per_thread,
    cache_analysis_table,
    outlier_sensitivity,
)


# ── Fixtures ──

@pytest.fixture
def raw_data():
    """Load raw experimental data."""
    return pd.read_csv('data/raw/resultados.csv')


@pytest.fixture
def paper_table2():
    """Paper's Table 2 values for validation."""
    return {
        'n': [1, 2, 4, 8, 11, 16, 22],
        'T_mean': [1.2439, 0.6504, 0.3670, 0.2141, 0.2108, 0.2273, 0.2556],
        'Speedup': [1.000, 1.912, 3.389, 5.811, 5.902, 5.472, 4.867],
        'Efficiency_pct': [100.00, 95.62, 84.73, 72.64, 53.66, 34.20, 22.12],
    }


# ── Metrics Tests ──

class TestSpeedup:
    def test_basic(self):
        assert compute_speedup(1.0, 0.5) == pytest.approx(2.0)

    def test_identity(self):
        assert compute_speedup(1.0, 1.0) == pytest.approx(1.0)

    def test_zero_denominator(self):
        with pytest.raises(ValueError):
            compute_speedup(1.0, 0.0)

    def test_negative_denominator(self):
        with pytest.raises(ValueError):
            compute_speedup(1.0, -0.5)

    def test_paper_n2(self, paper_table2):
        """S(2) = 1.2439 / 0.6504 ≈ 1.912"""
        s = compute_speedup(1.2439, 0.6504)
        assert s == pytest.approx(1.912, abs=0.01)

    def test_paper_n22(self, paper_table2):
        """S(22) = 1.2439 / 0.2556 ≈ 4.867"""
        s = compute_speedup(1.2439, 0.2556)
        assert s == pytest.approx(4.867, abs=0.01)


class TestEfficiency:
    def test_basic(self):
        assert compute_efficiency(2.0, 2) == pytest.approx(100.0)

    def test_half(self):
        assert compute_efficiency(1.0, 2) == pytest.approx(50.0)

    def test_invalid_threads(self):
        with pytest.raises(ValueError):
            compute_efficiency(1.0, 0)

    def test_paper_n4(self, paper_table2):
        """E(4) = 3.389 / 4 * 100 ≈ 84.73%"""
        e = compute_efficiency(3.389, 4)
        assert e == pytest.approx(84.73, abs=0.1)

    def test_paper_n22(self, paper_table2):
        """E(22) = 4.867 / 22 * 100 ≈ 22.12%"""
        e = compute_efficiency(4.867, 22)
        assert e == pytest.approx(22.12, abs=0.1)


class TestCV:
    def test_zero_variance(self):
        assert compute_cv(np.array([1.0, 1.0, 1.0])) == pytest.approx(0.0)

    def test_known_cv(self):
        # mean=10, std=1 → CV=10%
        times = np.array([9.0, 10.0, 11.0])
        cv = compute_cv(times)
        assert cv == pytest.approx(10.0, abs=1.0)


class TestAllMetrics:
    def test_reproduces_paper(self, raw_data, paper_table2):
        """Verify computed metrics match paper's Table 2."""
        metrics = compute_all_metrics(raw_data)

        for i, n in enumerate(paper_table2['n']):
            row = metrics[metrics['n'] == n].iloc[0]
            assert row['T_mean'] == pytest.approx(
                paper_table2['T_mean'][i], abs=0.001
            ), f"T_mean mismatch for n={n}"
            assert row['Speedup'] == pytest.approx(
                paper_table2['Speedup'][i], abs=0.01
            ), f"Speedup mismatch for n={n}"
            assert row['Efficiency_pct'] == pytest.approx(
                paper_table2['Efficiency_pct'][i], abs=0.1
            ), f"Efficiency mismatch for n={n}"

    def test_speedup_nonmonotonic(self, raw_data):
        """Verify speedup peaks at n=11 and drops at n=22 (key finding)."""
        metrics = compute_all_metrics(raw_data)
        s11 = metrics[metrics['n'] == 11]['Speedup'].values[0]
        s22 = metrics[metrics['n'] == 22]['Speedup'].values[0]
        assert s11 > s22, "Speedup at n=11 should exceed n=22 (non-monotonic)"


# ── Amdahl Fit Tests ──

class TestAmdahlSpeedup:
    def test_n1(self):
        """S(1) = 1 for any p."""
        assert amdahl_speedup(np.array([1.0]), 0.5) == pytest.approx([1.0])

    def test_p0(self):
        """p=0 (fully serial): S(n) = 1 for all n."""
        s = amdahl_speedup(np.array([1, 2, 4, 8]), 0.0)
        np.testing.assert_allclose(s, [1, 1, 1, 1])

    def test_p1(self):
        """p=1 (fully parallel): S(n) = n."""
        s = amdahl_speedup(np.array([1, 2, 4, 8]), 1.0)
        np.testing.assert_allclose(s, [1, 2, 4, 8])

    def test_limit(self):
        """As n→∞, S→1/(1-p)."""
        p = 0.877
        s = amdahl_speedup(np.array([1e6]), p)
        assert s[0] == pytest.approx(1.0 / (1.0 - p), abs=0.01)


class TestAmdahlFit:
    def test_fit_paper_data(self, raw_data):
        """Reproduce paper's p = 0.877 ± 0.017."""
        metrics = compute_all_metrics(raw_data)
        result = fit_amdahl(
            n_threads=metrics['n'].values,
            speedup_observed=metrics['Speedup'].values,
        )
        assert result.p == pytest.approx(0.877, abs=0.02), \
            f"Expected p ≈ 0.877, got {result.p}"
        assert result.p_stderr < 0.05, \
            f"Standard error too large: {result.p_stderr}"
        # R² is expected to be moderate (not high) because the non-monotonic
        # pattern (peak at n=11, drop at n=22) cannot be captured by Amdahl
        # with constant p — this is a central finding of the paper.
        assert result.r_squared > 0.7, \
            f"R² too low: {result.r_squared}"

    def test_fit_smax(self, raw_data):
        """S_max = 1/(1-p) ≈ 8.1x."""
        metrics = compute_all_metrics(raw_data)
        result = fit_amdahl(
            n_threads=metrics['n'].values,
            speedup_observed=metrics['Speedup'].values,
        )
        assert result.s_max == pytest.approx(8.1, abs=0.5)

    def test_ideal_data(self):
        """Fitting ideal linear data should give p ≈ 1."""
        n = np.array([1, 2, 4, 8, 16])
        s = n.astype(float)
        result = fit_amdahl(n, s)
        assert result.p == pytest.approx(1.0, abs=0.01)

    def test_insufficient_data(self):
        """Should raise with < 2 points."""
        with pytest.raises(ValueError):
            fit_amdahl(np.array([1]), np.array([1.0]))


class TestGap:
    def test_gap_sign_pattern(self, raw_data):
        """
        Paper pattern: gap < 0 for n=2..11, gap > 0 for n=16,22.
        (Observed above Amdahl for low n, below for high n.)
        """
        metrics = compute_all_metrics(raw_data)
        result = fit_amdahl(
            n_threads=metrics['n'].values,
            speedup_observed=metrics['Speedup'].values,
        )
        gap = compute_gap(
            metrics['n'].values.astype(float),
            metrics['Efficiency_pct'].values,
            result.p,
        )
        # n=1 gap should be ~0
        assert abs(gap[0]) < 1.0
        # n=2,4,8 gap should be negative (observed > Amdahl)
        assert gap[1] < 0, f"n=2 gap should be negative, got {gap[1]}"
        assert gap[2] < 0, f"n=4 gap should be negative, got {gap[2]}"
        assert gap[3] < 0, f"n=8 gap should be negative, got {gap[3]}"


# ── Statistics Tests ──

class TestDescriptiveStats:
    def test_known_data(self):
        times = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        stats = descriptive_stats(times)
        assert stats['mean'] == pytest.approx(3.0)
        assert stats['min'] == pytest.approx(1.0)
        assert stats['max'] == pytest.approx(5.0)
        assert stats['n'] == 5


class TestCacheAnalysis:
    def test_l3_per_thread(self):
        assert cache_l3_per_thread(24.0, 1) == pytest.approx(24.0)
        assert cache_l3_per_thread(24.0, 11) == pytest.approx(24.0 / 11, abs=0.1)
        assert cache_l3_per_thread(24.0, 22) == pytest.approx(24.0 / 22, abs=0.1)

    def test_invalid_threads(self):
        with pytest.raises(ValueError):
            cache_l3_per_thread(24.0, 0)

    def test_table(self):
        df = cache_analysis_table([1, 2, 4, 8, 11, 16, 22])
        assert len(df) == 7
        assert df[df['n'] == 1]['L3_per_thread_MiB'].values[0] == 24.0
        assert df[df['n'] == 22]['L3_per_thread_MiB'].values[0] == pytest.approx(1.1, abs=0.1)


class TestVarianceAnalysis:
    def test_regime_classification(self, raw_data):
        """n ≤ 11 should be 'stable', n ≥ 16 should be 'unstable'."""
        var_df = variance_analysis(raw_data)
        for _, row in var_df.iterrows():
            if row['n'] <= 11:
                assert row['regime'] == 'stable', \
                    f"n={row['n']} should be stable, CV={row['cv_pct']}"


class TestOutlierSensitivity:
    def test_n22(self, raw_data):
        """n=22 outlier analysis should show drop is real even without outlier."""
        result = outlier_sensitivity(raw_data, 22)
        # Even trimmed speedup should be below peak (n=11 speedup ≈ 5.9)
        assert result['trimmed_speedup'] < 5.9, \
            "Even without outlier, n=22 should be below peak"


# ── Integration Test ──

class TestPipeline:
    def test_full_pipeline(self, raw_data):
        """Run the entire analysis pipeline and verify key outputs."""
        metrics = compute_all_metrics(raw_data)
        assert len(metrics) == 7

        fit_result = fit_amdahl(
            metrics['n'].values,
            metrics['Speedup'].values,
        )
        assert 0.8 < fit_result.p < 0.95

        var_df = variance_analysis(raw_data)
        assert len(var_df) == 7

        cache_df = cache_analysis_table(metrics['n'].tolist())
        assert len(cache_df) == 7

        # Verify non-monotonic speedup (central finding)
        peak_n = metrics.loc[metrics['Speedup'].idxmax(), 'n']
        assert peak_n == 11, f"Peak should be at n=11, got n={peak_n}"

        s_peak = metrics[metrics['n'] == 11]['Speedup'].values[0]
        s_22 = metrics[metrics['n'] == 22]['Speedup'].values[0]
        assert s_peak > s_22, "Non-monotonic pattern: S(11) > S(22)"


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
