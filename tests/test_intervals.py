import numpy as np
import pytest
from statsmodels.stats.proportion import proportion_confint

from judge_checker.stats.intervals import wilson_interval


@pytest.mark.parametrize("n", [1, 5, 30, 1000])
@pytest.mark.parametrize("level", [0.9, 0.95, 0.99])
def test_wilson_matches_statsmodels(n: int, level: float) -> None:
    ks = np.unique(np.linspace(0, n, 12).astype(int))
    low, high = wilson_interval(ks, n, level)
    ref_low, ref_high = proportion_confint(ks, n, alpha=1 - level, method="wilson")
    np.testing.assert_allclose(low, ref_low, atol=1e-12)
    np.testing.assert_allclose(high, ref_high, atol=1e-12)


def test_wilson_is_vectorised() -> None:
    ks, ns = np.array([1, 5, 9]), np.array([10, 10, 20])
    low, high = wilson_interval(ks, ns)
    for i in range(3):
        lo_i, hi_i = wilson_interval(ks[i], ns[i])
        assert (low[i], high[i]) == (lo_i, hi_i)


def test_wilson_n_zero_is_nan() -> None:
    low, high = wilson_interval(0, 0)
    assert np.isnan(low) and np.isnan(high)


@pytest.mark.parametrize("k", [0, 25])
def test_wilson_stays_in_unit_interval(k: int) -> None:
    low, high = wilson_interval(k, 25)
    assert 0.0 <= low <= high <= 1.0
