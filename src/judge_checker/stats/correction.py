"""Corrected pass rate: adjust a judge's pass rate for its measured error rates.

A judge's raw pass rate ``p`` on a test set mixes true passes it catches (sensitivity ``q1``)
and true failures it lets through (``1 - q0``, with specificity ``q0``). Given ``q0`` and ``q1``
estimated on a human-labelled calibration set, the Rogan-Gladen estimator recovers the true
pass rate ``theta``.

References
----------
Lee et al., "How to Correctly Report LLM-as-a-Judge Evaluations", arXiv 2511.21140.
Rogan, W. J. and Gladen, B. (1978), "Estimating prevalence from the results of a screening
test", American Journal of Epidemiology 107.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm

from judge_checker.errors import InputError
from judge_checker.stats.bootstrap import percentile_interval

__all__ = [
    "adjusted_wald_interval",
    "bootstrap_corrected",
    "reliability",
    "rogan_gladen",
    "youden_j",
]


def youden_j(q0: float, q1: float) -> float:
    """Return Youden's J, ``q0 + q1 - 1``: 0 for a chance-level judge, 1 for a perfect one.

    Examples
    --------
    >>> round(youden_j(0.8, 0.9), 2)
    0.7
    """
    return q0 + q1 - 1.0


def rogan_gladen(p: float, q0: float, q1: float) -> tuple[float, bool]:
    """Return the corrected pass rate and whether it had to be clipped to [0, 1].

    ``theta = (p + q0 - 1) / (q0 + q1 - 1)`` (Lee et al. 2025, Eq. 7; Rogan and Gladen 1978).
    The value is ``nan`` (not clipped) when ``q0 + q1 - 1 <= 0``, because a judge no better
    than chance carries no information to correct with.

    Examples
    --------
    >>> value, clipped = rogan_gladen(0.6, 0.8, 0.9)
    >>> round(value, 4), clipped
    (0.5714, False)
    >>> rogan_gladen(0.95, 0.8, 0.9)
    (1.0, True)
    """
    j = youden_j(q0, q1)
    if j <= 0:
        return math.nan, False
    raw = (p + q0 - 1.0) / j
    if raw > 1.0:
        return 1.0, True
    if raw < 0.0:
        return 0.0, True
    return raw, False


def reliability(j: float, min_youden: float = 0.2) -> tuple[bool, str | None]:
    """Say whether a correction is trustworthy, and if not, why.

    The correction divides by ``J = q0 + q1 - 1``, so a small ``J`` multiplies noise. Below
    ``min_youden`` (default 0.2) the estimate is flagged unreliable; at or below 0 it is
    undefined. The threshold is this project's guard rail, not the paper's.

    Examples
    --------
    >>> reliability(0.7)
    (True, None)
    >>> ok, reason = reliability(0.1)
    >>> ok
    False
    """
    if not 0.0 <= min_youden < 1.0:
        raise InputError(f"min_youden={min_youden!r} must be at least 0 and below 1")
    if j <= 0:
        return False, (
            f"Youden's J is {j:.2f}: the judge is no better than chance against the human "
            "labels, so its pass rate cannot be corrected; fix or replace the judge"
        )
    if j < min_youden:
        return False, (
            f"Youden's J is {j:.2f}, below the minimum of {min_youden:g}: the correction "
            "amplifies noise by 1/J, so treat the result as unreliable; use a better judge "
            "or collect more human labels"
        )
    return True, None


def _check_unit(value: float, name: str) -> None:
    if not 0.0 <= value <= 1.0:
        raise InputError(f"{name}={value!r} must be a proportion between 0 and 1")


def _check_count(value: int, name: str) -> None:
    if value < 1:
        raise InputError(f"{name}={value!r} must be at least 1; more items are needed")


def _check_level(level: float) -> None:
    if not 0.0 < level < 1.0:
        raise InputError(f"level={level!r} must be between 0 and 1, for example 0.95")


def adjusted_wald_interval(
    p: float, n: int, q0: float, m0: int, q1: float, m1: int, level: float = 0.95
) -> tuple[float, float]:
    """Return the adjusted Wald interval for the corrected pass rate (Lee et al. 2025, Eq. 8).

    ``p`` is the judge's pass rate on ``n`` test items; ``q0`` and ``q1`` are the specificity
    and sensitivity measured on ``m0`` human-fail and ``m1`` human-pass calibration items.
    Following the "add two successes and two failures" idea of Agresti and Caffo (2000), each
    proportion is shrunk (``p~ = (n p + z^2/2)/(n + z^2)``, ``q~ = (m q + 1)/(m + 2)``), the
    delta-method variance is evaluated at the shrunk values, the centre is shifted by the
    paper's ``dtheta`` term, and the endpoints are clipped to [0, 1]. Both the test-set and the
    calibration-set uncertainty are included. The result is ``(nan, nan)`` when the adjusted
    ``q0 + q1 - 1`` is not positive.

    References
    ----------
    Lee et al., arXiv 2511.21140, Eqs. 8 to 12. Agresti, A. and Caffo, B. (2000), "Simple and
    effective confidence intervals for proportions and differences of proportions result from
    adding two successes and two failures", The American Statistician 54.

    Examples
    --------
    >>> low, high = adjusted_wald_interval(0.6, 200, 0.8, 100, 0.9, 100)
    >>> round(low, 3), round(high, 3)
    (0.45, 0.691)
    """
    _check_unit(p, "p")
    _check_unit(q0, "q0")
    _check_unit(q1, "q1")
    _check_count(n, "n")
    _check_count(m0, "m0")
    _check_count(m1, "m1")
    _check_level(level)
    z = float(norm.ppf(1 - (1 - level) / 2))
    n_t, m0_t, m1_t = n + z * z, m0 + 2.0, m1 + 2.0
    p_t = (n * p + z * z / 2) / n_t
    q0_t = (m0 * q0 + 1) / m0_t
    q1_t = (m1 * q1 + 1) / m1_t
    j = q0_t + q1_t - 1.0
    if j <= 0:
        return math.nan, math.nan
    theta = (p_t + q0_t - 1.0) / j
    shift = 2 * z * z * (-(1 - theta) * q0_t * (1 - q0_t) / m0_t + theta * q1_t * (1 - q1_t) / m1_t)
    variance = (
        p_t * (1 - p_t) / n_t
        + (1 - theta) ** 2 * q0_t * (1 - q0_t) / m0_t
        + theta**2 * q1_t * (1 - q1_t) / m1_t
    )
    half = z * math.sqrt(variance) / j
    centre = theta + shift
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_corrected(
    tp: int,
    fn: int,
    fp: int,
    tn: int,
    test_pass: int,
    n_test: int,
    level: float,
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[float, float, int]:
    """Return a percentile bootstrap interval for the corrected pass rate, and dropped draws.

    The calibration items are resampled with replacement (a multinomial draw over the four
    cells ``tp`` human pass and judge pass, ``fn`` human pass and judge fail, ``fp`` human
    fail and judge pass, ``tn`` human fail and judge fail), and the test items are resampled
    independently (a binomial draw of the pass count). Each draw gives a clipped Rogan-Gladen
    estimate. Draws in which a class is empty or ``q0 + q1 - 1 <= 0`` are undefined; their
    number is the third value.

    Examples
    --------
    >>> low, high, dropped = bootstrap_corrected(
    ...     90, 10, 20, 80, 1200, 2000, 0.95, 200, np.random.default_rng(0)
    ... )
    >>> bool(low < 0.5714 < high), dropped
    (True, 0)
    """
    _check_level(level)
    if n_boot < 1:
        raise InputError(f"n_boot={n_boot!r} must be at least 1")
    _check_count(n_test, "n_test")
    cells = np.array([tp, fn, fp, tn], dtype=np.float64)
    m = int(cells.sum())
    _check_count(m, "calibration items")
    draws = rng.multinomial(m, cells / m, size=n_boot).astype(np.float64)
    passes = rng.binomial(n_test, test_pass / n_test, size=n_boot) / n_test
    with np.errstate(divide="ignore", invalid="ignore"):
        q1 = draws[:, 0] / (draws[:, 0] + draws[:, 1])
        q0 = draws[:, 3] / (draws[:, 2] + draws[:, 3])
        j = q0 + q1 - 1.0
        theta = np.clip((passes + q0 - 1.0) / j, 0.0, 1.0)
    theta = np.where(j > 0, theta, np.nan)
    return percentile_interval(theta, level)
