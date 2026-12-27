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
from pydantic import BaseModel
from scipy.stats import norm

from judge_checker.errors import InputError
from judge_checker.models import Estimate
from judge_checker.stats.bootstrap import percentile_interval
from judge_checker.stats.intervals import wilson_interval

__all__ = [
    "CorrectedPassRate",
    "LabelBudget",
    "adjusted_wald_interval",
    "bootstrap_corrected",
    "corrected_pass_rate",
    "label_budget",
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


def _eq8_parts(
    p: float, n: int, q0: float, m0: int, q1: float, m1: int, level: float
) -> tuple[float, float, float, float] | None:
    """Return Eq. 8's centre, half-width and the two calibration variance terms.

    ``None`` when the adjusted ``q0 + q1 - 1`` is not positive. The half-width is not clipped.
    """
    z = float(norm.ppf(1 - (1 - level) / 2))
    n_t, m0_t, m1_t = n + z * z, m0 + 2.0, m1 + 2.0
    p_t = (n * p + z * z / 2) / n_t
    q0_t = (m0 * q0 + 1) / m0_t
    q1_t = (m1 * q1 + 1) / m1_t
    j = q0_t + q1_t - 1.0
    if j <= 0:
        return None
    theta = (p_t + q0_t - 1.0) / j
    shift = 2 * z * z * (-(1 - theta) * q0_t * (1 - q0_t) / m0_t + theta * q1_t * (1 - q1_t) / m1_t)
    term0 = (1 - theta) ** 2 * q0_t * (1 - q0_t) / m0_t
    term1 = theta**2 * q1_t * (1 - q1_t) / m1_t
    half = z * math.sqrt(p_t * (1 - p_t) / n_t + term0 + term1) / j
    return theta + shift, half, term0, term1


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
    parts = _eq8_parts(p, n, q0, m0, q1, m1, level)
    if parts is None:
        return math.nan, math.nan
    centre, half, _, _ = parts
    return min(1.0, max(0.0, centre - half)), min(1.0, max(0.0, centre + half))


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


class LabelBudget(BaseModel):
    """How many more human labels would reach a target interval half-width.

    ``extra_pass`` is the number of additional human-pass calibration items and ``extra_fail``
    the additional human-fail items. ``attainable`` is false when more calibration labels
    cannot reach the target (see ``note``).

    ``extra_test`` is the estimated number of additional unlabelled test items needed with
    calibration held fixed, or ``None`` when no finite estimate is available.

    Examples
    --------
    >>> LabelBudget(target_half_width=0.05, extra_pass=1, extra_fail=2, extra_total=3,
    ...             attainable=True, note="").extra_total
    3
    """

    target_half_width: float
    extra_pass: int
    extra_fail: int
    extra_total: int
    attainable: bool
    note: str
    extra_test: int | None = None


_MAX_BUDGET_STEPS = 20000


def _budget(
    target: float,
    extra_pass: int,
    extra_fail: int,
    attainable: bool,
    note: str,
    extra_test: int | None = None,
) -> LabelBudget:
    return LabelBudget(
        target_half_width=target,
        extra_pass=extra_pass,
        extra_fail=extra_fail,
        extra_total=extra_pass + extra_fail,
        attainable=attainable,
        note=note,
        extra_test=extra_test,
    )


def _extra_test_items(
    p: float, n: int, q0: float, m0: int, q1: float, m1: int, h: float, level: float
) -> int | None:
    """Estimate extra test items using Eq. 8 with calibration held fixed.

    Hold the estimated pass rate and calibration rates constant. Check the limiting
    calibration variance, then search for a sample size whose adjusted half-width meets h.
    """
    parts = _eq8_parts(p, n, q0, m0, q1, m1, level)
    if parts is None:
        return None
    if parts[1] <= h:
        return 0

    z = float(norm.ppf(1 - (1 - level) / 2))
    q0_t = (m0 * q0 + 1) / (m0 + 2)
    q1_t = (m1 * q1 + 1) / (m1 + 2)
    j = q0_t + q1_t - 1
    theta = (p + q0_t - 1) / j
    calibration = (1 - theta) ** 2 * q0_t * (1 - q0_t) / (m0 + 2) + theta**2 * q1_t * (1 - q1_t) / (
        m1 + 2
    )
    if z * math.sqrt(calibration) / j >= h:
        return None

    low, high = n, 2 * n
    while True:
        parts = _eq8_parts(p, high, q0, m0, q1, m1, level)
        if parts is not None and parts[1] <= h:
            break
        low, high = high, 2 * high

    while high - low > 1:
        mid = (low + high) // 2
        parts = _eq8_parts(p, mid, q0, m0, q1, m1, level)
        if parts is not None and parts[1] <= h:
            high = mid
        else:
            low = mid
    return high - n


def label_budget(
    p: float,
    n: int,
    q0: float,
    m0: int,
    q1: float,
    m1: int,
    target_half_width: float,
    level: float = 0.95,
) -> LabelBudget:
    """Return the extra calibration labels needed for a target interval half-width.

    The target uses the adjusted Wald half-width (Lee et al. 2025, Eq. 8) before clipping,
    even when a bootstrap interval is displayed. If the current half-width meets the target,
    no extra labels are needed.

    Otherwise, plan with the delta-method variance (Lee et al. 2025, Eq. 15)
    ``[p(1-p)/n + A/m0 + B/m1] / J^2`` where ``A = (1-theta)^2 q0 (1-q0)``,
    ``B = theta^2 q1 (1-q1)`` and ``J = q0 + q1 - 1``. A half-width ``h`` needs
    ``A/m0 + B/m1 <= T`` with ``T = (h J / z)^2 - p(1-p)/n``. For a fixed total the cheapest
    split is ``m0 : m1 = sqrt(A) : sqrt(B)`` (the paper's Prop. 5.2 for q near 1), giving
    ``m0 = sqrt(A)(sqrt(A)+sqrt(B))/T`` and ``m1 = sqrt(B)(sqrt(A)+sqrt(B))/T``. A class that
    already has more labels than its optimum is held fixed and the other is solved on its own.
    If necessary, the plan is topped up one label at a time until the adjusted half-width
    meets the target. This derivation is the project's own. The paper gives no budget formula.
    If ``T <= 0``, the planner treats the test set as too noisy for calibration alone.

    Examples
    --------
    >>> b = label_budget(0.6, 2000, 0.8, 100, 0.9, 100, 0.05)
    >>> b.extra_pass >= 196, b.attainable
    (True, True)
    """
    if not 0.0 < target_half_width < 1.0:
        raise InputError(
            f"target_half_width={target_half_width!r} must be between 0 and 1, for example 0.03"
        )
    _check_unit(p, "p")
    _check_unit(q0, "q0")
    _check_unit(q1, "q1")
    _check_count(n, "n")
    _check_count(m0, "m0")
    _check_count(m1, "m1")
    _check_level(level)
    h = target_half_width
    j = youden_j(q0, q1)
    if j <= 0:
        return _budget(
            h, 0, 0, False, "the judge is no better than chance, so more labels cannot fix it"
        )
    theta, _ = rogan_gladen(p, q0, q1)
    a = (1 - theta) ** 2 * q0 * (1 - q0)
    b = theta**2 * q1 * (1 - q1)
    z = float(norm.ppf(1 - (1 - level) / 2))
    target_variance = (h * j / z) ** 2
    test_variance = p * (1 - p) / n
    t = target_variance - test_variance
    extra_test = _extra_test_items(p, n, q0, m0, q1, m1, h, level)
    test_note = ""
    if test_variance > target_variance / 2:
        if extra_test is None:
            test_note = (
                "The test set uses more than half the target variance, but more test items "
                "alone cannot reach the target with the current calibration labels."
            )
        elif extra_test == 0:
            test_note = (
                "The test set uses more than half the target variance, but the target is met."
            )
        else:
            test_note = (
                f"The test set limits this interval: adding {extra_test} unlabelled test items "
                "would reach the target with the existing calibration labels."
            )

    def finish(extra_pass: int, extra_fail: int, attainable: bool, note: str = "") -> LabelBudget:
        if t <= 0 and extra_test is None:
            combined_note = (
                "The test set alone exhausts the target variance budget. "
                "Reaching the target requires both more calibration labels and more test "
                "items, or choosing a wider target."
            )
        else:
            combined_note = " ".join(
                part[0].upper() + part[1:].rstrip(".") + "." for part in (note, test_note) if part
            )
        return _budget(h, extra_pass, extra_fail, attainable, combined_note, extra_test)

    # A zero test budget means Eq. 8 already meets the target, even if Eq. 15 does not.
    if extra_test == 0:
        return finish(0, 0, True)
    if t <= 0:
        return finish(
            0,
            0,
            False,
            f"test-set noise alone exceeds a half-width of {h:g}; more calibration labels "
            "cannot reach it, so score more test items",
        )
    need0, need1 = m0, m1
    if a == 0 and b > 0:
        need1 = math.ceil(b / t)
    elif b == 0 and a > 0:
        need0 = math.ceil(a / t)
    elif a > 0 and b > 0:
        s = math.sqrt(a) + math.sqrt(b)
        need0, need1 = math.ceil(math.sqrt(a) * s / t), math.ceil(math.sqrt(b) * s / t)
        if need1 <= m1:
            need0 = math.ceil(a / (t - b / m1))
        elif need0 <= m0:
            need1 = math.ceil(b / (t - a / m0))
    extra0, extra1 = max(0, need0 - m0), max(0, need1 - m1)
    # Top up the plan until Eq. 8 meets the target, adding one label at a time to the class
    # contributing more variance.
    for _ in range(_MAX_BUDGET_STEPS):
        parts = _eq8_parts(p, n, q0, m0 + extra0, q1, m1 + extra1, level)
        if parts is not None and parts[1] <= h:
            return finish(extra1, extra0, True, "")
        add_to_fail = m0 + extra0 <= m1 + extra1 if parts is None else parts[2] >= parts[3]
        if add_to_fail:
            extra0 += 1
        else:
            extra1 += 1
    return finish(
        0,
        0,
        False,
        f"a half-width of {h:g} needs more than {_MAX_BUDGET_STEPS} extra labels beyond the "
        "planning estimate; choose a wider target",
    )


class CorrectedPassRate(BaseModel):
    """A judge's pass rate corrected for its measured error rates.

    ``corrected`` is the headline estimate; its interval is the adjusted Wald interval, or the
    bootstrap interval when one was requested. ``corrected_analytic`` is always the analytic
    version. ``raw_pass_rate`` is the judge's uncorrected pass rate on the test set,
    ``sensitivity`` and ``specificity`` are measured on the calibration set. ``reliable`` is
    false when a correction was applied and Youden's J is below ``min_youden``; ``clipped``
    says the estimate was cut back to [0, 1]. Undefined numbers are ``nan`` (``null`` in JSON).

    Examples
    --------
    >>> r = corrected_pass_rate(90, 10, 20, 80, test_pass=1200, n_test=2000)
    >>> round(r.corrected.value, 3), round(r.raw_pass_rate.value, 3)
    (0.571, 0.6)
    """

    corrected: Estimate
    corrected_analytic: Estimate
    raw_pass_rate: Estimate
    sensitivity: Estimate
    specificity: Estimate
    youden_j: float
    n_test: int
    n_calibration: int
    m_pass: int
    m_fail: int
    test_is_calibration: bool
    reliable: bool
    clipped: bool
    min_youden: float
    level: float
    warnings: list[str]

    def labels_needed(self, target_half_width: float) -> LabelBudget:
        """Return the extra human labels needed for a target adjusted Wald half-width.

        See :func:`label_budget` for the derivation.

        Examples
        --------
        >>> r = corrected_pass_rate(90, 10, 20, 80, test_pass=1200, n_test=2000)
        >>> r.labels_needed(0.05).attainable
        True
        """
        if self.test_is_calibration:
            return LabelBudget(
                target_half_width=target_half_width,
                extra_pass=0,
                extra_fail=0,
                extra_total=0,
                attainable=False,
                note=(
                    "there is no separate test set, so the corrected rate is the human pass "
                    "rate and a label budget for a correction does not apply; give a separate "
                    "test set of judge verdicts"
                ),
            )
        budget = label_budget(
            self.raw_pass_rate.value,
            self.n_test,
            self.specificity.value,
            self.m_fail,
            self.sensitivity.value,
            self.m_pass,
            target_half_width,
            self.level,
        )
        if self.corrected.method == "bootstrap" and budget.attainable and budget.extra_test == 0:
            half = (self.corrected.ci_high - self.corrected.ci_low) / 2
            if half > target_half_width and not math.isclose(half, target_half_width):
                basis = "This budget uses the adjusted Wald half-width before clipping."
                budget.note = (
                    f"{basis} {budget.note}".rstrip()
                    + " The reported bootstrap half-width exceeds the target."
                )
        return budget


def _wilson(successes: int, n: int, method: str, level: float) -> Estimate:
    low, high = wilson_interval(successes, n, level)
    return Estimate(
        value=successes / n,
        ci_low=float(low),
        ci_high=float(high),
        method=method,
        n=n,
        ci_level=level,
    )


def corrected_pass_rate(
    tp: int,
    fn: int,
    fp: int,
    tn: int,
    test_pass: int | None = None,
    n_test: int | None = None,
    *,
    level: float = 0.95,
    bootstrap: int = 0,
    seed: int = 0,
    min_youden: float = 0.2,
) -> CorrectedPassRate:
    """Correct a judge's pass rate from counts.

    ``tp``, ``fn``, ``fp`` and ``tn`` are the calibration counts: human pass and judge pass,
    human pass and judge fail, human fail and judge pass, human fail and judge fail.
    ``test_pass`` of ``n_test`` test items passed according to the judge. Leave both out when
    the test set is the calibration set: the corrected rate is then just the human pass rate
    (with a Wilson interval), because the judge's rate on the very items used to measure its
    errors adds nothing.

    The interval is Lee et al.'s adjusted Wald interval (Eq. 8); with ``bootstrap > 0`` it is
    a percentile bootstrap that resamples calibration and test items independently. Guard
    rails never raise: a low Youden's J sets ``reliable`` to false and adds a warning.

    References
    ----------
    Lee et al., arXiv 2511.21140. Rogan and Gladen (1978).

    Examples
    --------
    >>> r = corrected_pass_rate(90, 10, 20, 80, test_pass=1200, n_test=2000)
    >>> (round(r.corrected.ci_low, 3), round(r.corrected.ci_high, 3))
    (0.496, 0.65)
    """
    for name, count in (("tp", tp), ("fn", fn), ("fp", fp), ("tn", tn)):
        if count < 0:
            raise InputError(f"{name}={count!r} must not be negative")
    if (test_pass is None) != (n_test is None):
        raise InputError("test_pass and n_test must be given together, or both left out")
    if bootstrap < 0:
        raise InputError(f"bootstrap={bootstrap!r} must be 0 (analytic interval) or more")
    _check_level(level)
    m1, m0 = tp + fn, fp + tn
    if m1 == 0:
        raise InputError(
            "the calibration set has no human-pass items, so sensitivity cannot be measured; "
            "label more human-pass items"
        )
    if m0 == 0:
        raise InputError(
            "the calibration set has no human-fail items, so specificity cannot be measured; "
            "label more human-fail items"
        )
    same_set = test_pass is None or n_test is None
    if test_pass is None or n_test is None:
        test_pass, n_test = tp + fp, m0 + m1
    _check_count(n_test, "n_test")
    if not 0 <= test_pass <= n_test:
        raise InputError(f"test_pass={test_pass!r} must be between 0 and n_test={n_test!r}")

    q1, q0 = tp / m1, tn / m0
    p = test_pass / n_test
    j = youden_j(q0, q1)
    reliable, reason = reliability(j, min_youden)
    if same_set:
        reliable, reason = True, None  # a human rate; the judge's errors are not used
    warnings: list[str] = []
    clipped = False
    dropped = 0
    method = "adjusted-wald (Lee et al. 2025, Eq. 8)"
    if same_set:
        analytic = _wilson(m1, m0 + m1, "wilson (test set is the calibration set)", level)
        corrected = analytic
        warnings.append(
            "The test set is the calibration set, so the corrected pass rate is the human pass "
            "rate; give a separate test set of judge verdicts to correct the pass rate of "
            "other items."
        )
        if bootstrap:
            warnings.append(
                "bootstrap was ignored: with no separate test set the estimate is a plain "
                "proportion."
            )
    else:
        value, clipped = rogan_gladen(p, q0, q1)
        low, high = adjusted_wald_interval(p, n_test, q0, m0, q1, m1, level)
        analytic = Estimate(
            value=value, ci_low=low, ci_high=high, method=method, n=n_test, ci_level=level
        )
        corrected = analytic
        if bootstrap:
            b_low, b_high, dropped = bootstrap_corrected(
                tp, fn, fp, tn, test_pass, n_test, level, bootstrap, np.random.default_rng(seed)
            )
            corrected = Estimate(
                value=value,
                ci_low=b_low,
                ci_high=b_high,
                method="bootstrap",
                n=n_test,
                ci_level=level,
            )
        if bootstrap and dropped:
            warnings.append(
                f"{dropped} of {bootstrap} bootstrap draws were undefined (a calibration class "
                "was empty or Youden's J was not positive) and left out, so the bootstrap "
                "interval is unreliable; use the analytic interval or collect more labels."
            )
        if clipped:
            warnings.append(
                f"The corrected pass rate was clipped to {value:g}: the raw estimate fell "
                "outside 0 to 1. When the true pass rate is near 0 or 1 this happens often "
                "from sampling noise alone; if it is not, the test pass rate is inconsistent "
                "with the judge's measured error rates, so check that the calibration and "
                "test items do not come from different populations."
            )
        if clipped and low == high:
            warnings.append(
                f"The interval has zero width because the estimate was clipped to {value:g}; "
                "that does not mean the pass rate is known exactly. Score more test items and "
                "label more calibration items."
            )
    if reason is not None:
        warnings.append(reason)
    return CorrectedPassRate(
        corrected=corrected,
        corrected_analytic=analytic,
        raw_pass_rate=_wilson(test_pass, n_test, "wilson", level),
        sensitivity=_wilson(tp, m1, "wilson", level),
        specificity=_wilson(tn, m0, "wilson", level),
        youden_j=j,
        n_test=n_test,
        n_calibration=m0 + m1,
        m_pass=m1,
        m_fail=m0,
        test_is_calibration=same_set,
        reliable=reliable,
        clipped=clipped,
        min_youden=min_youden,
        level=level,
        warnings=warnings,
    )
