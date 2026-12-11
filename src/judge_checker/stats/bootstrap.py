"""Seeded item-level bootstrap for statistics of a 2x2 table."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def bootstrap_tables(
    tp: int, fn: int, fp: int, tn: int, n_boot: int, rng: np.random.Generator
) -> NDArray[np.int64]:
    """Draw ``n_boot`` bootstrap resamples of a 2x2 table, as rows ``(tp, fn, fp, tn)``.

    Resampling ``n`` items with replacement and counting how many land in each cell is
    exactly a multinomial draw with the observed cell proportions, so this resamples
    *items* (not individual labels) in O(``n_boot``) instead of O(``n_boot`` x ``n``).

    References
    ----------
    Efron, B. and Tibshirani, R. (1993), *An Introduction to the Bootstrap*, Chapman & Hall.

    Examples
    --------
    >>> t = bootstrap_tables(40, 10, 20, 30, 3, np.random.default_rng(0))
    >>> t.shape, bool((t.sum(axis=1) == 100).all())
    ((3, 4), True)
    """
    counts = np.array([tp, fn, fp, tn], dtype=np.float64)
    n = int(counts.sum())
    return rng.multinomial(n, counts / n, size=n_boot).astype(np.int64)


def percentile_interval(samples: ArrayLike, level: float = 0.95) -> tuple[float, float, int]:
    """Percentile interval of bootstrap replicates, ignoring ``nan``.

    Returns ``(low, high, n_dropped)`` where ``n_dropped`` counts the ``nan`` replicates
    (resamples in which the statistic was undefined). If every replicate is ``nan`` the
    interval is ``(nan, nan)``.

    Examples
    --------
    >>> percentile_interval([1.0, 2.0, 3.0, float("nan")], level=0.5)
    (1.5, 2.5, 1)
    """
    values = np.asarray(samples, dtype=np.float64)
    keep = values[~np.isnan(values)]
    dropped = int(values.size - keep.size)
    if keep.size == 0:
        return float("nan"), float("nan"), dropped
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(keep, [tail, 100 - tail])
    return float(low), float(high), dropped


def bootstrap_cells(counts: ArrayLike, n_boot: int, rng: np.random.Generator) -> NDArray[np.int64]:
    """Draw ``n_boot`` bootstrap resamples of a ``k x k`` table, shape ``(n_boot, k, k)``.

    Resampling the ``n`` items with replacement is a multinomial draw over the cells with the
    observed proportions (see :func:`bootstrap_tables`), so this is exact item resampling.

    Examples
    --------
    >>> t = bootstrap_cells([[3, 1], [1, 5]], 4, np.random.default_rng(0))
    >>> t.shape, bool((t.sum(axis=(1, 2)) == 10).all())
    ((4, 2, 2), True)
    """
    table = np.asarray(counts, dtype=np.float64)
    n = int(table.sum())
    draws = rng.multinomial(n, table.ravel() / n, size=n_boot)
    return draws.reshape(n_boot, *table.shape).astype(np.int64)
