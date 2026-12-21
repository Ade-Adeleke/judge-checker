"""Agreement between a judge and humans on ordinal and nominal scales."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, Field, model_validator
from scipy.stats import norm

from judge_checker.errors import InputError
from judge_checker.models import Estimate
from judge_checker.stats.agreement import _check_options
from judge_checker.stats.bootstrap import bootstrap_cells, percentile_interval
from judge_checker.stats.intervals import wilson_interval

MAX_LEVELS = 101
"""Most levels one scale may have (enough for 0 to 100 scores)."""

_BOOTSTRAP_CELLS = 2_000_000  # table cells per bootstrap batch, to bound memory


def _check_level_count(k: float) -> None:
    if k > MAX_LEVELS:
        raise InputError(
            f"the scale has more than {MAX_LEVELS} levels ({k:g}); check for a mistyped "
            "value, or group the scores into fewer levels"
        )


def _vector(values: ArrayLike, what: str) -> NDArray[np.float64]:
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{what} labels must be numbers (nan for missing): {exc}") from exc
    if arr.ndim != 1:
        raise InputError(f"{what} labels must be a 1-D array, got {arr.ndim} dimensions")
    return arr


def contingency_table(
    human: ArrayLike,
    judge: ArrayLike,
    levels: ArrayLike,
    ids: Sequence[str] | None = None,
) -> tuple[NDArray[np.int64], int]:
    """Cross-tabulate judge verdicts against human labels over a fixed set of levels.

    Parameters
    ----------
    ids
        Item ids, used only to name the item in an out-of-scale error.
    human, judge
        1-D arrays of level values; ``human`` may contain ``nan`` (missing, excluded and
        counted). Every item needs a judge value.
    levels
        The category values in strictly ascending order (for a nominal scale, the codes).

    Returns
    -------
    table, n_excluded
        ``table[i, j]`` counts items with human level ``i`` and judge level ``j``.

    Raises
    ------
    InputError
        For mismatched lengths, a missing judge value, a value outside ``levels``, unsorted
        ``levels``, or no human-labelled items.

    Examples
    --------
    >>> table, excluded = contingency_table([1, 1, 2, float("nan")], [1, 2, 2, 1], [1, 2])
    >>> table.tolist(), excluded
    ([[1, 1], [0, 1]], 1)
    """
    h = _vector(human, "human")
    j = _vector(judge, "judge")
    lv = _vector(levels, "level")
    if lv.size == 0 or np.any(np.diff(lv) <= 0):
        raise InputError("levels must be given in strictly ascending order")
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
    k = lv.size
    _check_level_count(k)

    def index_of(values: NDArray[np.float64], what: str) -> NDArray[np.intp]:
        pos = np.clip(np.searchsorted(lv, values), 0, k - 1)
        bad = (lv[pos] != values) & ~np.isnan(values)
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            allowed = ", ".join(f"{x:g}" for x in lv[:12]) + (", ..." if k > 12 else "")
            where = f"item {ids[i]!r}" if ids is not None else f"position {i}"
            raise InputError(
                f"{what} value {values[i]:g} for {where} is not on the scale "
                f"({allowed}); check the value, or declare the scale with levels "
                "(--levels on the command line)"
            )
        return pos

    index_of(j, "judge")
    hi, ji = index_of(h, "human")[keep], index_of(j, "judge")[keep]
    table = np.bincount(hi * k + ji, minlength=k * k).reshape(k, k).astype(np.int64)
    return table, int((~keep).sum())


def quadratic_weights(levels: ArrayLike) -> NDArray[np.float64]:
    """Quadratic disagreement weights ``(v_i - v_j)^2 / (v_max - v_min)^2``.

    The weights use the level *values*, so a scale with an unused level is still correct.

    Examples
    --------
    >>> quadratic_weights([1, 2, 3]).tolist()
    [[0.0, 0.25, 1.0], [0.25, 0.0, 0.25], [1.0, 0.25, 0.0]]
    """
    v = np.asarray(levels, dtype=np.float64)
    span = float(np.max(v) - np.min(v))
    if span == 0:
        return np.zeros((v.size, v.size))
    return np.asarray((v[:, None] - v[None, :]) ** 2 / span**2)


def _disagreement(weights: ArrayLike | None, k: int) -> NDArray[np.float64]:
    if weights is None:
        return np.asarray(1.0 - np.eye(k))
    return np.asarray(weights, dtype=np.float64)


def kappa_statistic(tables: ArrayLike, weights: ArrayLike | None = None) -> NDArray[np.float64]:
    """Cohen's kappa, optionally weighted, from ``k x k`` count tables (vectorised).

    ``kappa = 1 - sum(w * observed) / sum(w * expected)`` with proportions and disagreement
    weights ``w`` (default 0 on the diagonal and 1 elsewhere, which is unweighted kappa;
    pass :func:`quadratic_weights` for quadratic weighted kappa). Tables may have leading
    axes; ``nan`` is returned for an empty table or when expected disagreement is 0.

    References
    ----------
    Cohen (1960); Cohen (1968), "Weighted kappa", Psychological Bulletin 70.

    Examples
    --------
    >>> float(kappa_statistic([[5, 1, 0], [1, 4, 1], [0, 1, 5]], quadratic_weights([1, 2, 3])))
    0.8333333333333334
    """
    t = np.asarray(tables, dtype=np.float64)
    w = _disagreement(weights, t.shape[-1])
    n = t.sum(axis=(-2, -1))
    with np.errstate(divide="ignore", invalid="ignore"):
        p = t / n[..., None, None]
        expected = p.sum(axis=-1)[..., :, None] * p.sum(axis=-2)[..., None, :]
        den = (w * expected).sum(axis=(-2, -1))
        kappa = 1.0 - (w * p).sum(axis=(-2, -1)) / den
    return np.asarray(np.where((n > 0) & (den > 0), kappa, np.nan))


def kappa_standard_error_table(table: ArrayLike, weights: ArrayLike | None = None) -> float:
    """Large-sample standard error of (weighted) kappa for one ``k x k`` table.

    The Fleiss, Cohen & Everitt (1969) estimator, as in the weighted branch of
    ``statsmodels.stats.inter_rater.cohens_kappa``. With agreement weights ``a = 1 - w``,
    row term ``sum_j c_j a_ij`` and column term ``sum_i r_i a_ij``,
    ``var = (sum p_ij (a_ij - (row_i + col_j)(1 - kappa))^2 - (kappa - p_ae (1 - kappa))^2)
    / ((1 - p_ae)^2 n)`` where ``p_ae = sum a_ij r_i c_j``. Returns ``nan`` when kappa is
    undefined.

    References
    ----------
    Fleiss, J. L., Cohen, J. and Everitt, B. S. (1969), "Large sample standard errors of
    kappa and weighted kappa", Psychological Bulletin 72(5).

    Examples
    --------
    >>> round(kappa_standard_error_table([[40, 10], [20, 30]]), 4)
    0.0898
    """
    t = np.asarray(table, dtype=np.float64)
    w = _disagreement(weights, t.shape[-1])
    kappa = float(kappa_statistic(t, w))
    n = float(t.sum())
    if n == 0 or np.isnan(kappa):
        return float("nan")
    p = t / n
    r, c = p.sum(axis=1), p.sum(axis=0)
    a = 1.0 - w
    row = (c[None, :] * a).sum(axis=1)
    col = (r[:, None] * a).sum(axis=0)
    p_ae = float((a * r[:, None] * c[None, :]).sum())
    term = float((p * (a - (row[:, None] + col[None, :]) * (1 - kappa)) ** 2).sum())
    var = (term - (kappa - p_ae * (1 - kappa)) ** 2) / ((1 - p_ae) ** 2 * n)
    return float(np.sqrt(max(var, 0.0)))


def krippendorff_alpha_from_tables(
    tables: ArrayLike,
    levels: ArrayLike,
    level_of_measurement: Literal["nominal", "ordinal", "interval"],
) -> NDArray[np.float64]:
    """Krippendorff's alpha for two raters from ``k x k`` count tables (vectorised).

    Each table counts items by (rater 1 value, rater 2 value), both rated; items missing a
    rating are simply absent from the table (Krippendorff's alpha ignores unpaired values).
    With the coincidence matrix ``o = t + t.T``, value totals ``n_c`` and ``n = sum(o)``,
    ``alpha = 1 - (n - 1) * sum(o * d2) / sum(n_c n_k * d2)``, where ``d2`` is ``0/1`` for
    ``nominal``, ``(v_c - v_k)^2`` for ``interval`` and
    ``(sum_{g=c..k} n_g - (n_c + n_k) / 2)^2`` for ``ordinal``. ``levels`` must be ascending.
    The result is ``nan`` with fewer than 2 paired items or when expected disagreement is 0
    (a single category).

    References
    ----------
    Krippendorff, K. (2011), "Computing Krippendorff's Alpha-Reliability", Annenberg School
    for Communication Departmental Papers.

    Examples
    --------
    >>> round(float(krippendorff_alpha_from_tables([[5, 1], [1, 5]], [1, 2], "nominal")), 3)
    0.681
    """
    t = np.asarray(tables, dtype=np.float64)
    return krippendorff_alpha_from_coincidence(
        t + np.swapaxes(t, -1, -2), levels, level_of_measurement
    )


def krippendorff_alpha_from_coincidence(
    coincidence: ArrayLike,
    levels: ArrayLike,
    level_of_measurement: Literal["nominal", "ordinal", "interval"],
) -> NDArray[np.float64]:
    """Krippendorff's alpha from coincidence matrices ``o`` of shape ``(..., k, k)``.

    This is the form that handles any number of raters and missing ratings: ``o[c, k]``
    counts the value pairs (c, k) within units, each unit's pairs weighted by
    ``1 / (m_u - 1)`` (see :func:`~judge_checker.stats.humans.coincidence_from_counts`).
    The formula is the one described in :func:`krippendorff_alpha_from_tables`; the result
    is ``nan`` when ``sum(o) < 4`` or expected disagreement is 0.

    Examples
    --------
    >>> o = [[10, 2], [2, 10]]
    >>> round(float(krippendorff_alpha_from_coincidence(o, [1, 2], "nominal")), 3)
    0.681
    """
    o = np.asarray(coincidence, dtype=np.float64)
    v = np.asarray(levels, dtype=np.float64)
    k = o.shape[-1]
    n_c = o.sum(axis=-1)
    n = n_c.sum(axis=-1)
    if level_of_measurement == "nominal":
        d2 = np.broadcast_to(1.0 - np.eye(k), o.shape)
    elif level_of_measurement == "interval":
        d2 = np.broadcast_to((v[:, None] - v[None, :]) ** 2, o.shape)
    else:
        idx = np.arange(k)
        lo, hi = np.minimum(idx[:, None], idx[None, :]), np.maximum(idx[:, None], idx[None, :])
        cum = np.cumsum(n_c, axis=-1)
        pair_sum = n_c[..., :, None] + n_c[..., None, :]
        d2 = (cum[..., hi] - cum[..., lo] + n_c[..., lo] - pair_sum / 2) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = (n_c[..., :, None] * n_c[..., None, :] * d2).sum(axis=(-2, -1))
        alpha = 1.0 - (n - 1) * (o * d2).sum(axis=(-2, -1)) / expected
    return np.asarray(np.where((n >= 4) & (expected > 0), alpha, np.nan))


class CategoricalAgreement(BaseModel):
    """Agreement between a judge and humans on an ordinal or nominal scale.

    ``confusion`` has human levels as rows and judge levels as columns. ``weighted_kappa``
    (quadratic weights) is present for ordinal scales only. ``warnings`` holds plain sentences
    about anything undefined or less trustworthy.

    Examples
    --------
    >>> res = categorical_agreement([1, 2, 3, 3, 2, 1], [1, 2, 3, 2, 2, 1], scale="ordinal",
    ...                             bootstrap=100)
    >>> res.levels, res.confusion[2]
    (['1', '2', '3'], [0, 1, 1])
    """

    scale: Literal["ordinal", "nominal"]
    levels: list[str]
    confusion: list[list[int]]
    n_excluded: int = Field(ge=0)
    percent_agreement: Estimate
    cohen_kappa: Estimate
    weighted_kappa: Estimate | None = None
    krippendorff_alpha: Estimate
    alpha_level: Literal["nominal", "ordinal", "interval"]
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _square_confusion(self) -> CategoricalAgreement:
        n = len(self.levels)
        if len(self.confusion) != n or any(len(row) != n for row in self.confusion):
            raise ValueError(
                f"confusion must be a {n} by {n} matrix, one row and one column per level"
            )
        return self


def _level_text(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def infer_levels(
    human: NDArray[np.float64], judge: NDArray[np.float64], scale: str
) -> NDArray[np.float64]:
    """Levels implied by the values seen: every whole number between min and max (ordinal).

    For a nominal scale it is the distinct values seen. Raises ``InputError`` for a
    non-whole ordinal value, no values at all, or more than ``MAX_LEVELS`` levels.

    Examples
    --------
    >>> infer_levels(np.array([1.0, 4.0, np.nan]), np.array([2.0, 2.0, 2.0]), "ordinal").tolist()
    [1.0, 2.0, 3.0, 4.0]
    """
    seen = np.concatenate([human, judge])
    seen = seen[~np.isnan(seen)]
    if seen.size == 0:
        raise InputError("all human labels are missing; there is nothing to compare the judge with")
    if scale == "ordinal":
        if not np.all(seen == np.round(seen)):
            bad = float(seen[seen != np.round(seen)][0])
            raise InputError(
                f"ordinal value {bad:g} is not a whole number; ordinal labels must be whole "
                "numbers such as 1 to 5"
            )
        _check_level_count(float(np.max(seen) - np.min(seen)) + 1)
        return np.arange(np.min(seen), np.max(seen) + 1, dtype=np.float64)
    unique: NDArray[np.float64] = np.asarray(np.unique(seen), dtype=np.float64)
    _check_level_count(unique.size)
    return unique


def _normal_interval(kappa: float, se: float, level: float) -> tuple[float, float]:
    if math.isnan(kappa) or math.isnan(se):
        return math.nan, math.nan
    z = float(norm.ppf(1 - (1 - level) / 2))
    return max(-1.0, kappa - z * se), min(1.0, kappa + z * se)


def categorical_agreement(
    human: ArrayLike,
    judge: ArrayLike,
    *,
    scale: Literal["ordinal", "nominal"],
    levels: Sequence[float] | None = None,
    names: Sequence[str] | None = None,
    ids: Sequence[str] | None = None,
    ci: float = 0.95,
    bootstrap: int = 1000,
    seed: int = 0,
) -> CategoricalAgreement:
    """Agreement statistics for a judge against humans on an ordinal or nominal scale.

    Reports percent agreement (Wilson interval, not chance-corrected), Cohen's kappa and, for
    ordinal scales, quadratic weighted kappa (normal intervals from the Fleiss-Cohen-Everitt
    standard error), and Krippendorff's alpha (percentile bootstrap over items, since there is
    no standard analytic interval). Human ``nan`` labels are excluded and counted.

    Parameters
    ----------
    human, judge
        1-D arrays of level values (ordinal: whole numbers; nominal: category codes).
    scale
        ``"ordinal"`` (numeric distance matters) or ``"nominal"``.
    levels
        All values on the scale, ascending. Default: ordinal, every whole number from the
        smallest to the largest value seen; nominal, the distinct values seen.
    names
        Display names for the levels (default: the values as text).
    ids
        Item ids, used to name the item in an out-of-scale error.
    ci, bootstrap, seed
        Confidence level; bootstrap resamples for alpha (0, or 100 to 1,000,000; 0 leaves the
        alpha interval undefined); seed.

    Raises
    ------
    InputError
        For invalid labels, levels or options.

    Examples
    --------
    >>> human = [1, 2, 3, 3, 2, 1, 2, 3]
    >>> judge = [1, 2, 3, 2, 2, 1, 3, 3]
    >>> res = categorical_agreement(human, judge, scale="ordinal", bootstrap=100)
    >>> round(res.weighted_kappa.value, 2), res.levels
    (0.79, ['1', '2', '3'])
    """
    _check_options(ci, bootstrap, seed)
    h = _vector(human, "human")
    j = _vector(judge, "judge")
    lv = infer_levels(h, j, scale) if levels is None else np.asarray(levels, dtype=np.float64)
    level_names = list(names) if names is not None else [_level_text(x) for x in lv]
    if len(level_names) != lv.size:
        raise InputError(f"names has {len(level_names)} entries but there are {lv.size} levels")
    table, excluded = contingency_table(h, j, lv, ids)
    n = int(table.sum())
    ordinal = scale == "ordinal"
    weights = quadratic_weights(lv) if ordinal else None
    alpha_level: Literal["nominal", "ordinal"] = "ordinal" if ordinal else "nominal"

    kappa = float(kappa_statistic(table))
    wkappa = float(kappa_statistic(table, weights)) if ordinal else math.nan
    alpha = float(krippendorff_alpha_from_tables(table, lv, alpha_level))
    single_class_rater = bool(
        (table.sum(axis=1) > 0).sum() == 1 or (table.sum(axis=0) > 0).sum() == 1
    )

    def kappa_estimate(value: float, w: NDArray[np.float64] | None, method: str) -> Estimate:
        if single_class_rater and not math.isnan(value):
            low = high = math.nan
        else:
            low, high = _normal_interval(value, kappa_standard_error_table(table, w), ci)
        return Estimate(value=value, ci_low=low, ci_high=high, method=method, n=n, ci_level=ci)

    low_a, high_a = wilson_interval(int(np.trace(table)), n, ci)
    percent = Estimate(
        value=float(np.trace(table)) / n,
        ci_low=float(low_a),
        ci_high=float(high_a),
        method="percent agreement (not chance-corrected); Wilson interval",
        n=n,
        ci_level=ci,
    )
    kappa_method = "Cohen's kappa; Fleiss-Cohen-Everitt (1969) standard error"
    warnings: list[str] = []
    a_low, a_high = math.nan, math.nan
    alpha_method = f"Krippendorff's alpha ({alpha_level}); no interval (bootstrap=0)"
    if bootstrap:
        rng = np.random.default_rng(seed)
        batch = max(1, _BOOTSTRAP_CELLS // (lv.size * lv.size))
        replicates = np.concatenate(
            [
                krippendorff_alpha_from_tables(
                    bootstrap_cells(table, min(batch, bootstrap - done), rng), lv, alpha_level
                )
                for done in range(0, bootstrap, batch)
            ]
        )
        a_low, a_high, dropped = percentile_interval(replicates, ci)
        alpha_method = (
            f"Krippendorff's alpha ({alpha_level}); bootstrap percentile interval over "
            f"{bootstrap} item resamples"
        )
        if dropped and not math.isnan(alpha):
            warnings.append(
                f"{dropped} of {bootstrap} bootstrap resamples left Krippendorff's alpha "
                "undefined and were dropped from its interval."
            )
    elif not math.isnan(alpha):
        warnings.append("There is no analytic interval for alpha; use bootstrap for one.")

    if excluded:
        noun = (
            "item with a missing human label was"
            if excluded == 1
            else "items with a missing human label were"
        )
        warnings.append(f"{excluded} {noun} excluded.")
    if math.isnan(kappa):
        warnings.append(
            "Cohen's kappa is undefined because humans and judge each used a single category."
        )
    elif single_class_rater:
        if ordinal:
            text = (
                "Cohen's kappa and weighted kappa are 0 by construction because humans or the "
                "judge used a single category, so their intervals are undefined."
            )
        else:
            text = (
                "Cohen's kappa is 0 by construction because humans or the judge used a single "
                "category, so its interval is undefined."
            )
        warnings.append(text)
    if math.isnan(alpha):
        warnings.append(
            "Krippendorff's alpha is undefined (a single category, or fewer than 2 rated items)."
        )

    return CategoricalAgreement(
        scale=scale,
        levels=level_names,
        confusion=table.tolist(),
        n_excluded=excluded,
        percent_agreement=percent,
        cohen_kappa=kappa_estimate(kappa, None, kappa_method),
        weighted_kappa=(
            kappa_estimate(
                wkappa,
                weights,
                "quadratic weighted kappa; Fleiss-Cohen-Everitt (1969) standard error",
            )
            if ordinal
            else None
        ),
        krippendorff_alpha=Estimate(
            value=alpha, ci_low=a_low, ci_high=a_high, method=alpha_method, n=n, ci_level=ci
        ),
        alpha_level=alpha_level,
        warnings=warnings,
    )
