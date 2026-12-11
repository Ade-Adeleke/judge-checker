"""Agreement among several human annotators, and one consensus label per item."""

from __future__ import annotations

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
