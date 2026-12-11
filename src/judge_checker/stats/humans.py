"""Agreement among several human annotators, and one consensus label per item."""

from __future__ import annotations

import math
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from judge_checker.errors import InputError


class Consensus(NamedTuple):
    """One consensus label per item, and why some items have none.

    ``labels`` is ``nan`` where there is no consensus. The three counts are disjoint:
    ``n_unlabelled`` items have no label at all, ``n_below_min`` have labels but fewer than
    ``min_labels``, and ``n_no_consensus`` are tied (majority) or disagree (unanimous).
    """

    labels: NDArray[np.float64]
    n_votes: NDArray[np.int64]
    n_unlabelled: int
    n_below_min: int
    n_no_consensus: int


def combine_labels(
    matrix: ArrayLike,
    *,
    rule: Literal["majority", "unanimous"] = "majority",
    min_labels: int = 1,
) -> Consensus:
    """Combine an items x annotators label matrix into one label per item.

    ``"majority"`` takes the single most-voted label; a tie for most votes means no
    consensus (ties are counted and excluded, never broken at random). ``"unanimous"``
    needs every annotator who labelled the item to give the same label. Items with fewer
    than ``min_labels`` labels have no consensus either. Missing labels are ``nan``.

    Examples
    --------
    >>> c = combine_labels([[1, 1, 0], [1, 0, float("nan")], [float("nan")] * 3])
    >>> c.labels.tolist()[0], c.n_no_consensus, c.n_unlabelled
    (1.0, 1, 1)
    """
    if rule not in ("majority", "unanimous"):
        raise InputError(f"unknown rule {rule!r}; use 'majority' or 'unanimous'")
    if isinstance(min_labels, bool) or not isinstance(min_labels, int) or min_labels < 1:
        raise InputError(f"min_labels={min_labels!r} must be a whole number of 1 or more")
    m = np.asarray(matrix, dtype=np.float64)
    if m.ndim != 2:
        raise InputError("labels must be a 2-D items x annotators matrix")
    values = np.asarray(np.unique(m[~np.isnan(m)]), dtype=np.float64)
    counts = (m[:, :, None] == values[None, None, :]).sum(axis=1)
    votes = counts.sum(axis=1).astype(np.int64)
    unlabelled = votes == 0
    below = ~unlabelled & (votes < min_labels)
    if rule == "majority":
        top = counts.max(axis=1, initial=0)
        agreed = (counts == top[:, None]).sum(axis=1) == 1
    else:
        agreed = (counts > 0).sum(axis=1) == 1
    settled = ~unlabelled & ~below
    ok = settled & agreed
    labels = np.full(m.shape[0], np.nan)
    if values.size:
        labels[ok] = values[counts[ok].argmax(axis=1)]
    return Consensus(
        labels=labels,
        n_votes=votes,
        n_unlabelled=int(unlabelled.sum()),
        n_below_min=int(below.sum()),
        n_no_consensus=int((settled & ~agreed).sum()),
    )


def level_index(matrix: ArrayLike, levels: ArrayLike) -> NDArray[np.int64]:
    """Position of each label in ``levels`` (ascending); ``-1`` where the label is missing.

    Examples
    --------
    >>> level_index([[1, float("nan")], [3, 2]], [1, 2, 3]).tolist()
    [[0, -1], [2, 1]]
    """
    m = np.asarray(matrix, dtype=np.float64)
    lv = np.asarray(levels, dtype=np.float64)
    pos = np.clip(np.searchsorted(lv, m), 0, lv.size - 1)
    present = ~np.isnan(m)
    bad = present & (lv[pos] != m)
    if bad.any():
        item, annotator = (int(x) for x in np.argwhere(bad)[0])
        raise InputError(
            f"label {m[item, annotator]:g} (item position {item}, annotator column "
            f"{annotator}) is not on the scale; check the value or declare the scale"
        )
    return np.asarray(np.where(present, pos, -1), dtype=np.int64)


def rating_counts(index: NDArray[np.int64], k: int) -> NDArray[np.int64]:
    """Items x ``k`` counts of how many annotators chose each level (``-1`` is ignored).

    Examples
    --------
    >>> rating_counts(np.array([[0, 0, 1], [1, -1, 1]]), 2).tolist()
    [[2, 1], [0, 2]]
    """
    return np.asarray(
        (index[:, :, None] == np.arange(k)[None, None, :]).sum(axis=1), dtype=np.int64
    )


def fleiss_kappa(counts: ArrayLike) -> float:
    """Fleiss' (1971) kappa for items x categories rating counts.

    Every item must have the same number of ratings (at least 2). Returns ``nan`` when
    expected agreement is 1 (everyone always used one category).

    References
    ----------
    Fleiss, J. L. (1971). Measuring nominal scale agreement among many raters.
    Psychological Bulletin, 76(5), 378-382.

    Examples
    --------
    >>> round(fleiss_kappa([[2, 0], [2, 0], [1, 1], [0, 2]]), 3)
    0.467
    """
    c = np.asarray(counts, dtype=np.float64)
    if c.ndim != 2 or c.shape[0] == 0:
        raise InputError("counts must be a non-empty items x categories table")
    m = c.sum(axis=1)
    if not np.all(m == m[0]):
        raise InputError("every item must have the same number of ratings for Fleiss' kappa")
    n_raters = float(m[0])
    if n_raters < 2:
        raise InputError("Fleiss' kappa needs at least 2 ratings per item")
    p_i = ((c**2).sum(axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_j = c.sum(axis=0) / (c.shape[0] * n_raters)
    p_e = float((p_j**2).sum())
    if p_e >= 1.0:
        return math.nan
    return float((p_i.mean() - p_e) / (1.0 - p_e))


def coincidence_from_counts(counts: ArrayLike) -> NDArray[np.float64]:
    """Krippendorff coincidence matrix from items x levels rating counts.

    Units with fewer than 2 ratings are not pairable and contribute nothing. Each unit with
    ``m`` ratings adds ``(n_c n_k - [c = k] n_c) / (m - 1)`` to cell ``(c, k)``.

    Examples
    --------
    >>> coincidence_from_counts([[2, 0], [1, 1], [1, 0]]).tolist()
    [[2.0, 1.0], [1.0, 0.0]]
    """
    c = np.asarray(counts, dtype=np.float64)
    m = c.sum(axis=1)
    w = np.where(m >= 2, 1.0 / np.maximum(m - 1, 1.0), 0.0)
    weighted = c * w[:, None]
    o = weighted.T @ c
    o[np.diag_indices_from(o)] -= weighted.sum(axis=0)
    return np.asarray(o, dtype=np.float64)
