"""Binary agreement between a judge and human labels."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, Field

from judge_checker.errors import InputError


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
