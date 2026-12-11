"""Agreement between a judge and humans on ordinal and nominal scales."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from judge_checker.errors import InputError


def _vector(values: ArrayLike, what: str) -> NDArray[np.float64]:
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{what} labels must be numbers (nan for missing): {exc}") from exc
    if arr.ndim != 1:
        raise InputError(f"{what} labels must be a 1-D array, got {arr.ndim} dimensions")
    return arr


def contingency_table(
    human: ArrayLike, judge: ArrayLike, levels: ArrayLike
) -> tuple[NDArray[np.int64], int]:
    """Cross-tabulate judge verdicts against human labels over a fixed set of levels.

    Parameters
    ----------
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

    def index_of(values: NDArray[np.float64], what: str) -> NDArray[np.intp]:
        pos = np.clip(np.searchsorted(lv, values), 0, k - 1)
        bad = lv[pos] != values
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            allowed = ", ".join(f"{x:g}" for x in lv[:12]) + (", ..." if k > 12 else "")
            raise InputError(
                f"{what} value {values[i]:g} is not one of the levels ({allowed}); "
                "check the scale or declare it with levels"
            )
        return pos

    hi, ji = index_of(h[keep], "human"), index_of(j[keep], "judge")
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
    span = float(v.max() - v.min())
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
