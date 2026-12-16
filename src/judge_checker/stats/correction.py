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

from judge_checker.errors import InputError

__all__ = ["reliability", "rogan_gladen", "youden_j"]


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
