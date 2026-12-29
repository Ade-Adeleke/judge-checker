"""Coverage simulation for Newcombe (1998) Method 10 paired Wilson intervals."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.stats import norm

from judge_checker.stats.compare import newcombe_paired_interval

N_DATASETS = 2000
LEVEL = 0.95


def _wilson_vec(
    k: NDArray[np.float64], n: NDArray[np.float64], level: float = LEVEL
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    z = float(norm.ppf(1 - (1 - level) / 2))
    p = k / n
    denom = 1.0 + z**2 / n
    centre = (p + z**2 / (2.0 * n)) / denom
    half = z * np.sqrt(p * (1.0 - p) / n + z**2 / (4.0 * n**2)) / denom
    return np.clip(centre - half, 0.0, 1.0), np.clip(centre + half, 0.0, 1.0)


def _newcombe_method10_vec(
    e: NDArray[np.float64],
    f: NDArray[np.float64],
    g: NDArray[np.float64],
    h: NDArray[np.float64],
    level: float = LEVEL,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Newcombe (1998) Method 10 written independently for arrays of paired 2x2 tables."""
    n = e + f + g + h
    la, ua = _wilson_vec(e + f, n, level)
    lb, ub = _wilson_vec(e + g, n, level)
    pa = (e + f) / n
    pb = (e + g) / n
    dl_a, du_a = pa - la, ua - pa
    dl_b, du_b = pb - lb, ub - pb
    denom = (e + g) * (f + h) * (e + f) * (g + h)
    num = e * h - f * g
    adj = np.where(num > 0.0, np.maximum(num - n / 2.0, 0.0), num)
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.where(denom > 0.0, adj / np.sqrt(np.where(denom > 0.0, denom, 1.0)), 0.0)
    delta = pb - pa
    half_low = np.sqrt(np.maximum(0.0, dl_b**2 - 2.0 * phi * dl_b * du_a + du_a**2))
    half_high = np.sqrt(np.maximum(0.0, du_b**2 - 2.0 * phi * du_b * dl_a + dl_a**2))
    return np.maximum(-1.0, delta - half_low), np.minimum(1.0, delta + half_high)


def _joint_probs(pa: float, pb: float, rho: float) -> tuple[float, float, float, float]:
    """Construct valid paired Bernoulli cell probabilities (p11, p10, p01, p00)."""
    cov = rho * np.sqrt(pa * (1.0 - pa) * pb * (1.0 - pb))
    p11 = pa * pb + cov
    p10 = pa - p11
    p01 = pb - p11
    p00 = 1.0 - p11 - p10 - p01
    assert min(p11, p10, p01, p00) >= 0.0
    return float(p11), float(p10), float(p01), float(p00)


def _coverage(pa: float, pb: float, rho: float, n: int, seed: int) -> float:
    probs = _joint_probs(pa, pb, rho)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n, probs, size=N_DATASETS).astype(np.float64)
    low, high = _newcombe_method10_vec(draws[:, 0], draws[:, 1], draws[:, 2], draws[:, 3])
    true_delta = pb - pa
    return float(np.mean((low <= true_delta) & (true_delta <= high)))


PROPORTION_PAIRS = ((0.70, 0.70), (0.70, 0.80), (0.50, 0.65), (0.60, 0.75))
CORRELATIONS = (0.3, 0.6)
SAMPLE_SIZES = (100, 200, 500)

GRID = list(itertools.product(PROPORTION_PAIRS, CORRELATIONS, SAMPLE_SIZES))


@pytest.mark.parametrize(("pair", "rho", "n"), GRID)
def test_newcombe_method10_covers_true_difference(
    pair: tuple[float, float], rho: float, n: int
) -> None:
    pa, pb = pair
    seed = int(1000 * pa) * 1_000_003 + int(1000 * pb) * 10_007 + int(100 * rho) * 101 + n
    cover = _coverage(pa, pb, rho, n, seed)
    assert 0.93 <= cover <= 0.97, f"coverage {cover:.3f} for {pa=} {pb=} {rho=} {n=}"


# Small-sample and near-boundary paired tables where Newcombe's n/2 correlation
# correction is intentionally conservative (coverage above 97%, never anti-conservative).
EDGE_GRID = [
    (0.85, 0.90, 0.6, 50),
    (0.95, 0.98, 0.4, 50),
    (0.95, 0.95, 0.7, 50),
    (0.90, 0.98, 0.3, 200),
    (0.10, 0.15, 0.6, 50),
]


@pytest.mark.parametrize(("pa", "pb", "rho", "n"), EDGE_GRID)
def test_newcombe_method10_does_not_under_cover_at_edges(
    pa: float, pb: float, rho: float, n: int
) -> None:
    seed = 17 + int(1000 * pa) * 1_000_003 + int(1000 * pb) * 10_007 + int(100 * rho) * 101 + n
    assert _coverage(pa, pb, rho, n, seed) >= 0.93


def test_library_function_matches_vectorised_formula() -> None:
    rng = np.random.default_rng(29)
    for _ in range(100):
        counts = rng.integers(0, 200, size=4)
        if counts.sum() == 0:
            continue
        e, f, g, h = (int(x) for x in counts)
        low, high = newcombe_paired_interval(e, f, g, h)
        v_low, v_high = _newcombe_method10_vec(
            np.array([float(e)]),
            np.array([float(f)]),
            np.array([float(g)]),
            np.array([float(h)]),
        )
        assert low == pytest.approx(float(v_low[0]), abs=1e-12)
        assert high == pytest.approx(float(v_high[0]), abs=1e-12)
