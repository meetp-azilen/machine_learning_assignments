"""The statistics behind the advanced EDA, checked against known values."""
import numpy as np
import pytest

from src.eda.advanced.base import absorb, change_point, clustered_ols, holm, k_means, robust_z, t_critical, t_p_value
from src.eda.advanced.statistics import friedman, welch


def test_t_distribution_matches_published_tables():
    assert t_p_value(2.228, 10) == pytest.approx(0.05, abs=1e-4)
    assert t_p_value(-2.660, 60) == pytest.approx(0.01, abs=1e-4)
    assert t_p_value(0, 5) == pytest.approx(1)
    assert t_critical(87) == pytest.approx(1.9876, abs=1e-3)


def test_holm_keeps_order_and_never_lowers_a_p_value():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_group_codes_and_dummy_matrix_give_the_same_residuals():
    rng = np.random.default_rng(1)
    codes = rng.integers(0, 6, 80)
    x = rng.normal(size=(80, 2))
    assert np.allclose(absorb(codes, x)[0], absorb(np.eye(6)[codes], x)[0])


def test_clustered_regression_recovers_the_effect_inside_groups():
    rng = np.random.default_rng(2)
    groups, days = np.tile(np.arange(10), 60), np.repeat(np.arange(60), 10)
    x = rng.integers(0, 2, 600).astype(float)
    y = 0.5 * x + groups * 3.0 + rng.normal(0, 0.2, 60)[days] + rng.normal(0, 0.1, 600)
    result = clustered_ols(y, x[:, None], groups, days)[0]
    assert result["low"] < 0.5 < result["high"] and result["effect"] == pytest.approx(0.5, abs=0.05) and result["p"] < 0.001


def test_change_point_finds_a_shift_and_ignores_noise():
    noise = np.random.default_rng(3).normal(size=84)
    at, p = change_point(noise + 5 * (np.arange(84) >= 42))
    assert at == 42 and p < 0.01
    assert change_point(noise)[1] > 0.05


def test_group_tests():
    rows = np.tile([1.0, 2.0, 3.0, 4.0], (20, 1))
    chi2, p, w = friedman(rows)
    assert (chi2, w) == pytest.approx((60, 1)) and p < 1e-6
    a = np.array([1.0, 2, 3, 4, 5])
    assert welch(a, a)["p"] == pytest.approx(1) and welch(a, a + 10)["p"] < 0.001


def test_clusters_and_robust_z():
    points = np.vstack([np.zeros((5, 2)), np.full((5, 2), 9.0)])
    labels = k_means(points, 2)
    assert len(set(labels[:5])) == len(set(labels[5:])) == 1 and labels[0] != labels[5]
    assert robust_z(np.array([1.0, 2, 3, 4, 100]))[-1] > 3.5
