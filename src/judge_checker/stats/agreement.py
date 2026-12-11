"""Binary agreement between a judge and human labels."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, Field
from scipy.stats import norm

from judge_checker.errors import InputError
from judge_checker.models import Estimate
from judge_checker.stats.intervals import wilson_interval


class ConfusionMatrix(BaseModel):
    """Counts of judge verdicts against human labels (human pass is the positive class).

    Examples
    --------
    >>> cm = ConfusionMatrix(tp=40, fn=10, fp=20, tn=30)
    >>> cm.n, cm.n_human_pass, cm.n_judge_pass
    (100, 50, 60)
    """

    tp: int = Field(ge=0)
    fn: int = Field(ge=0)
    fp: int = Field(ge=0)
    tn: int = Field(ge=0)
    n_excluded: int = Field(default=0, ge=0)

    @property
    def n(self) -> int:
        """Items used."""
        return self.tp + self.fn + self.fp + self.tn

    @property
    def n_human_pass(self) -> int:
        """Items humans marked pass."""
        return self.tp + self.fn

    @property
    def n_human_fail(self) -> int:
        """Items humans marked fail."""
        return self.fp + self.tn

    @property
    def n_judge_pass(self) -> int:
        """Items the judge marked pass."""
        return self.tp + self.fp


def _as_vector(values: ArrayLike, what: str) -> NDArray[np.float64]:
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{what} labels must be numbers 0/1 (nan for missing): {exc}") from exc
    if arr.ndim != 1:
        raise InputError(f"{what} labels must be a 1-D array, got {arr.ndim} dimensions")
    bad = ~(np.isnan(arr) | (arr == 0) | (arr == 1))
    if bad.any():
        index = int(np.flatnonzero(bad)[0])
        raise InputError(
            f"{what} label at index {index} is {arr[index]!r}; expected 0, 1 or nan (missing)"
        )
    return arr


def confusion_matrix(human: ArrayLike, judge: ArrayLike) -> ConfusionMatrix:
    """Cross-tabulate binary judge verdicts against human labels.

    Items whose human label is ``nan`` are excluded and counted in ``n_excluded``. Every
    item must have a judge verdict.

    Parameters
    ----------
    human, judge
        1-D arrays of ``1`` (pass), ``0`` (fail); ``human`` may contain ``nan``.

    Raises
    ------
    InputError
        For mismatched lengths, values other than 0/1/nan, a missing judge verdict, or no
        human-labelled items.

    Examples
    --------
    >>> cm = confusion_matrix([1, 1, 0, 0, float("nan")], [1, 0, 0, 0, 1])
    >>> (cm.tp, cm.fn, cm.fp, cm.tn, cm.n_excluded)
    (1, 1, 0, 2, 1)
    """
    h = _as_vector(human, "human")
    j = _as_vector(judge, "judge")
    if h.shape != j.shape:
        raise InputError(
            f"human has {h.shape[0]} labels but judge has {j.shape[0]} verdicts; "
            "they must line up item by item"
        )
    if np.isnan(j).any():
        index = int(np.flatnonzero(np.isnan(j))[0])
        raise InputError(
            f"judge verdict at index {index} is missing; the judge must answer every item"
        )
    keep = ~np.isnan(h)
    if not keep.any():
        raise InputError("all human labels are missing; there is nothing to compare the judge with")
    hk, jk = h[keep] == 1, j[keep] == 1
    return ConfusionMatrix(
        tp=int((hk & jk).sum()),
        fn=int((hk & ~jk).sum()),
        fp=int((~hk & jk).sum()),
        tn=int((~hk & ~jk).sum()),
        n_excluded=int((~keep).sum()),
    )


def _ratio(num: NDArray[np.float64], den: NDArray[np.float64]) -> NDArray[np.float64]:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def agreement_statistics(
    tp: ArrayLike, fn: ArrayLike, fp: ArrayLike, tn: ArrayLike
) -> dict[str, NDArray[np.float64]]:
    """Point estimates from 2x2 tables of counts, vectorised over arrays of tables.

    Rows are humans (pass, fail), columns the judge (pass, fail). ``sensitivity`` is
    P(judge pass | human pass), ``specificity`` is P(judge fail | human fail),
    ``false_pass_rate`` is P(judge pass | human fail) and ``false_fail_rate`` is
    P(judge fail | human pass). Statistics with an empty denominator, and kappa when chance
    agreement is 1, are ``nan``.

    Examples
    --------
    >>> s = agreement_statistics(40, 10, 20, 30)
    >>> round(float(s["cohen_kappa"]), 3), round(float(s["sensitivity"]), 3)
    (0.4, 0.8)
    """
    a, b, c, d = (np.asarray(x, dtype=np.float64) for x in (tp, fn, fp, tn))
    n = a + b + c + d
    observed = _ratio(a + d, n)
    human_pass, judge_pass = _ratio(a + b, n), _ratio(a + c, n)
    chance = human_pass * judge_pass + (1 - human_pass) * (1 - judge_pass)
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = np.where(chance < 1, (observed - chance) / (1 - chance), np.nan)
    return {
        "percent_agreement": observed,
        "cohen_kappa": kappa,
        "sensitivity": _ratio(a, a + b),
        "specificity": _ratio(d, c + d),
        "false_pass_rate": _ratio(c, c + d),
        "false_fail_rate": _ratio(b, a + b),
    }


def kappa_standard_error(tp: float, fn: float, fp: float, tn: float) -> float:
    """Large-sample standard error of Cohen's kappa for a 2x2 table.

    Implements the estimator of Fleiss, Cohen & Everitt (1969), "Large sample standard
    errors of kappa and weighted kappa", Psychological Bulletin 72(5), the same one
    ``statsmodels.stats.inter_rater.cohens_kappa`` reports as ``std_kappa``. Returns ``nan``
    when kappa is undefined.

    Examples
    --------
    >>> round(kappa_standard_error(40, 10, 20, 30), 4)
    0.0898
    """
    n = tp + fn + fp + tn
    kappa = float(agreement_statistics(tp, fn, fp, tn)["cohen_kappa"])
    if n == 0 or math.isnan(kappa):
        return math.nan
    p = np.array([[tp, fn], [fp, tn]], dtype=np.float64) / n
    rows, cols = p.sum(axis=1), p.sum(axis=0)
    chance = float((rows * cols).sum())
    term_a = float((np.diag(p) * (1 - (rows + cols) * (1 - kappa)) ** 2).sum())
    pair = p * (cols[:, None] + rows[None, :]) ** 2
    term_b = (1 - kappa) ** 2 * float(pair.sum() - np.trace(pair))
    term_c = (kappa - chance * (1 - kappa)) ** 2
    variance = (term_a + term_b - term_c) / (1 - chance) ** 2 / n
    return math.sqrt(max(variance, 0.0))


class BinaryAgreement(BaseModel):
    """Agreement between a judge and human labels on a binary scale.

    Every statistic is an :class:`~judge_checker.models.Estimate`. ``warnings`` holds plain
    sentences about anything that makes a statistic undefined or less trustworthy.
    """

    confusion: ConfusionMatrix
    percent_agreement: Estimate
    cohen_kappa: Estimate
    sensitivity: Estimate
    specificity: Estimate
    false_pass_rate: Estimate
    false_fail_rate: Estimate
    warnings: list[str] = Field(default_factory=list)


def _estimate(value: float, low: float, high: float, method: str, n: int, level: float) -> Estimate:
    return Estimate(value=value, ci_low=low, ci_high=high, method=method, n=n, ci_level=level)


def binary_agreement(human: ArrayLike, judge: ArrayLike, *, ci: float = 0.95) -> BinaryAgreement:
    """Agreement statistics for a judge against human labels, with confidence intervals.

    Percent agreement, sensitivity, specificity, false-pass and false-fail rates use Wilson
    intervals; Cohen's kappa uses the Fleiss-Cohen-Everitt (1969) standard error, clipped
    to ``[-1, 1]``. Percent agreement is reported but is not chance-corrected.

    Parameters
    ----------
    human, judge
        1-D arrays of 1 (pass) and 0 (fail); ``human`` may hold ``nan`` for missing labels,
        which are excluded and counted.
    ci
        Confidence level, default 0.95.

    Examples
    --------
    >>> human = [1] * 50 + [0] * 50
    >>> judge = [1] * 40 + [0] * 10 + [1] * 20 + [0] * 30
    >>> res = binary_agreement(human, judge)
    >>> round(res.cohen_kappa.value, 2), res.sensitivity.n
    (0.4, 50)
    """
    cm = confusion_matrix(human, judge)
    stats = {k: float(v) for k, v in agreement_statistics(cm.tp, cm.fn, cm.fp, cm.tn).items()}
    z = float(norm.ppf(1 - (1 - ci) / 2))

    def wilson(name: str, successes: int, n: int, method: str) -> Estimate:
        low, high = wilson_interval(successes, n, ci)
        return _estimate(stats[name], float(low), float(high), method, n, ci)

    se = kappa_standard_error(cm.tp, cm.fn, cm.fp, cm.tn)
    kappa = stats["cohen_kappa"]
    if math.isnan(kappa) or math.isnan(se):
        k_low = k_high = math.nan
    else:
        k_low, k_high = max(-1.0, kappa - z * se), min(1.0, kappa + z * se)

    warnings: list[str] = []
    if cm.n_excluded:
        warnings.append(f"{cm.n_excluded} items with a missing human label were excluded.")
    if cm.n_human_pass == 0:
        warnings.append(
            "Humans marked no items pass, so sensitivity and false-fail rate are undefined."
        )
    if cm.n_human_fail == 0:
        warnings.append(
            "Humans marked no items fail, so specificity and false-pass rate are undefined."
        )
    if cm.n_judge_pass in (0, cm.n):
        warnings.append("The judge gave the same verdict on every item.")
    if math.isnan(kappa):
        warnings.append(
            "Cohen's kappa is undefined because humans and judge both used a single class."
        )

    return BinaryAgreement(
        confusion=cm,
        percent_agreement=wilson(
            "percent_agreement",
            cm.tp + cm.tn,
            cm.n,
            "percent agreement (not chance-corrected); Wilson interval",
        ),
        cohen_kappa=_estimate(
            kappa,
            k_low,
            k_high,
            "Cohen's kappa; Fleiss-Cohen-Everitt (1969) standard error",
            cm.n,
            ci,
        ),
        sensitivity=wilson(
            "sensitivity",
            cm.tp,
            cm.n_human_pass,
            "sensitivity P(judge pass | human pass); Wilson interval",
        ),
        specificity=wilson(
            "specificity",
            cm.tn,
            cm.n_human_fail,
            "specificity P(judge fail | human fail); Wilson interval",
        ),
        false_pass_rate=wilson(
            "false_pass_rate",
            cm.fp,
            cm.n_human_fail,
            "false-pass rate P(judge pass | human fail); Wilson interval",
        ),
        false_fail_rate=wilson(
            "false_fail_rate",
            cm.fn,
            cm.n_human_pass,
            "false-fail rate P(judge fail | human pass); Wilson interval",
        ),
        warnings=warnings,
    )
