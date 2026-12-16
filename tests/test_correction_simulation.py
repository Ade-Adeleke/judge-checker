"""Coverage of the corrected-pass-rate interval by simulation (spec: 93 to 97 percent)."""

import itertools

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.stats import norm

from judge_checker.stats.correction import adjusted_wald_interval

N_DATASETS = 2000
LEVEL = 0.95

THETAS = (0.3, 0.6)
ERROR_RATES = ((0.8, 0.9), (0.9, 0.9), (0.7, 0.95))  # (specificity q0, sensitivity q1): J >= 0.5
TEST_SIZES = (500, 5000)
CALIBRATION_SIZES = (50, 200)  # per human class


def eq8(
    p: NDArray[np.float64],
    n: int,
    q0: NDArray[np.float64],
    m0: int,
    q1: NDArray[np.float64],
    m1: int,
    level: float = LEVEL,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Lee et al. (2025) Eq. 8 written out for arrays, independent of the library code."""
    z = norm.ppf(1 - (1 - level) / 2)
    n_t, m0_t, m1_t = n + z**2, m0 + 2, m1 + 2
    p_t = (n * p + z**2 / 2) / n_t
    q0_t = (m0 * q0 + 1) / m0_t
    q1_t = (m1 * q1 + 1) / m1_t
    j = q0_t + q1_t - 1
    theta = (p_t + q0_t - 1) / j
    shift = 2 * z**2 * (-(1 - theta) * q0_t * (1 - q0_t) / m0_t + theta * q1_t * (1 - q1_t) / m1_t)
    se = (
        np.sqrt(
            p_t * (1 - p_t) / n_t
            + (1 - theta) ** 2 * q0_t * (1 - q0_t) / m0_t
            + theta**2 * q1_t * (1 - q1_t) / m1_t
        )
        / j
    )
    centre = theta + shift
    return np.clip(centre - z * se, 0, 1), np.clip(centre + z * se, 0, 1)


def coverage(theta: float, q0: float, q1: float, n: int, m: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    pi = theta * q1 + (1 - theta) * (1 - q0)
    p = rng.binomial(n, pi, size=N_DATASETS) / n
    q1_hat = rng.binomial(m, q1, size=N_DATASETS) / m
    q0_hat = rng.binomial(m, q0, size=N_DATASETS) / m
    low, high = eq8(p, n, q0_hat, m, q1_hat, m)
    return float(np.mean((low <= theta) & (theta <= high)))


GRID = list(itertools.product(THETAS, ERROR_RATES, TEST_SIZES, CALIBRATION_SIZES))


@pytest.mark.parametrize(("theta", "rates", "n", "m"), GRID)
def test_interval_covers_the_true_rate(
    theta: float, rates: tuple[float, float], n: int, m: int
) -> None:
    q0, q1 = rates
    assert q0 + q1 - 1 >= 0.3
    seed = int(1000 * theta) * 1_000_003 + int(1000 * q0) * 10_007 + int(1000 * q1) * 101 + n + m
    cover = coverage(theta, q0, q1, n, m, seed)
    assert 0.93 <= cover <= 0.97, f"coverage {cover:.3f} for {theta=} {q0=} {q1=} {n=} {m=}"


def test_library_function_matches_the_vectorised_formula() -> None:
    rng = np.random.default_rng(11)
    for _ in range(50):
        p = float(rng.uniform(0, 1))
        q0, q1 = (float(x) for x in rng.uniform(0.6, 1.0, size=2))
        n = int(rng.integers(20, 5000))
        m0, m1 = (int(x) for x in rng.integers(10, 400, size=2))
        low, high = adjusted_wald_interval(p, n, q0, m0, q1, m1)
        e_low, e_high = eq8(np.array([p]), n, np.array([q0]), m0, np.array([q1]), m1)
        assert low == pytest.approx(float(e_low[0]), abs=1e-12)
        assert high == pytest.approx(float(e_high[0]), abs=1e-12)


# Cells at the edge of the required range (J >= 0.3) and with sensitivity and specificity near
# 1. The paper's interval is conservative there (coverage above 97%); the test only requires
# that it does not under-cover. The measured values are in docs/methods.md.
EDGE_GRID = [
    (0.3, 0.65, 0.65, 5000, 50),
    (0.6, 0.65, 0.65, 500, 200),
    (0.6, 0.99, 0.99, 5000, 50),
    (0.3, 0.99, 0.99, 500, 200),
    (0.6, 0.95, 0.99, 5000, 50),
]


@pytest.mark.parametrize(("theta", "q0", "q1", "n", "m"), EDGE_GRID)
def test_interval_does_not_under_cover_at_the_edges(
    theta: float, q0: float, q1: float, n: int, m: int
) -> None:
    seed = (
        7 + int(1000 * theta) * 1_000_003 + int(1000 * q0) * 10_007 + int(1000 * q1) * 101 + n + m
    )
    assert coverage(theta, q0, q1, n, m, seed) >= 0.93
