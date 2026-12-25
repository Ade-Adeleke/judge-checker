"""Agreement among several human annotators, and one consensus label per item."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, Field
from scipy import sparse

from judge_checker.errors import InputError
from judge_checker.models import Estimate
from judge_checker.stats.agreement import _check_options
from judge_checker.stats.bootstrap import percentile_interval
from judge_checker.stats.categorical import (
    kappa_statistic,
    krippendorff_alpha_from_coincidence,
    quadratic_weights,
)


class Consensus(NamedTuple):
    """One consensus label per item, and why some items have none.

    ``labels`` is ``nan`` where there is no consensus. The three counts are disjoint:
    ``n_unlabelled`` items have no label at all, ``n_below_min`` have labels but fewer than
    ``min_labels``, and ``n_no_consensus`` are tied (majority) or disagree (unanimous).

    Examples
    --------
    >>> c = combine_labels([[1, 1, 0], [1, 0, float("nan")]])
    >>> c.labels.tolist()[0], c.n_no_consensus
    (1.0, 1)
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
        raise InputError(
            f"unknown rule {rule!r}; use 'majority' or 'unanimous' (command line: --combine)"
        )
    if isinstance(min_labels, bool) or not isinstance(min_labels, int) or min_labels < 1:
        raise InputError(
            f"min_labels={min_labels!r} must be a whole number of 1 or more "
            "(command line: --min-labels)"
        )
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


class AnnotatorKappa(BaseModel):
    """One annotator's kappa against the consensus of the other annotators.

    Examples
    --------
    >>> from judge_checker import Estimate
    >>> k = Estimate(value=0.8, ci_low=0.6, ci_high=0.9, method="m", n=50, ci_level=0.95)
    >>> AnnotatorKappa(annotator="ann1", kappa=k).kappa.value
    0.8
    """

    annotator: str
    kappa: Estimate


class HumanAgreement(BaseModel):
    """How well the human annotators agree with each other.

    ``fleiss_kappa`` uses the items labelled by every annotator; ``krippendorff_alpha`` uses
    every item with two or more labels. The ``ceiling`` is the mean over annotators of their
    kappa against the consensus of the others (``ceiling_kappa`` names the kappa: Cohen's, or
    quadratic weighted for ordinal scales). Those leave-one-out consensuses drop the items where
    the other annotators tie, so the ceiling is not directly comparable with the judge's kappa
    against the full consensus. ``judge_like_for_like`` puts the judge on the same footing: its
    kappa against each leave-one-out consensus (on the items that annotator labelled), averaged
    only where the human kappa is defined. It is present when the judge's verdicts were supplied.
    All intervals are seeded item-level percentile bootstraps over ``n_resamples`` resamples.

    Examples
    --------
    >>> m = [[1, 1, 1], [0, 0, 0], [1, 1, 0], [0, 0, 1]] * 5
    >>> r = human_agreement(m, ["a", "b", "c"], kind="binary", levels=[0, 1], bootstrap=100)
    >>> r.annotators, r.ceiling_kappa
    (['a', 'b', 'c'], 'cohen_kappa')
    """

    annotators: list[str]
    rule: Literal["majority", "unanimous"]
    min_labels: int = Field(ge=1)
    fleiss_kappa: Estimate
    krippendorff_alpha: Estimate
    alpha_level: Literal["nominal", "ordinal"]
    ceiling: Estimate
    ceiling_kappa: Literal["cohen_kappa", "weighted_kappa"]
    judge_like_for_like: Estimate | None = None
    per_annotator: list[AnnotatorKappa]
    n_resamples: int = Field(ge=100)
    warnings: list[str] = Field(default_factory=list)


_BATCH_CELLS = 2_000_000  # weight-matrix cells per bootstrap batch, to bound memory


def human_agreement(
    matrix: ArrayLike,
    annotators: Sequence[str],
    *,
    kind: Literal["binary", "ordinal", "nominal"],
    levels: Sequence[float],
    rule: Literal["majority", "unanimous"] = "majority",
    min_labels: int = 1,
    judge: ArrayLike | None = None,
    ci: float = 0.95,
    bootstrap: int = 1000,
    seed: int = 0,
) -> HumanAgreement:
    """Fleiss' kappa, Krippendorff's alpha and the human ceiling for 2+ annotators.

    ``matrix`` is items x annotators (``nan`` missing) holding values on ``levels`` (ascending).
    Items with the same pattern of labels are grouped, so a seeded item bootstrap is one
    multinomial draw over patterns (exactly item resampling) and each resample is a sparse
    product, which keeps 100k items fast. The interval method is the percentile bootstrap;
    ``bootstrap`` must be 100 or more because no analytic interval is used.

    References
    ----------
    Fleiss (1971), Psychological Bulletin 76; Krippendorff (2011), "Computing Krippendorff's
    Alpha-Reliability"; leave-one-annotator-out ceiling as in the brief, section 4.1.

    Examples
    --------
    >>> m = [[1, 1, 1], [0, 0, 0], [1, 1, 0], [0, 0, 1]] * 5
    >>> r = human_agreement(m, ["a", "b", "c"], kind="binary", levels=[0, 1], bootstrap=100)
    >>> round(r.fleiss_kappa.value, 2)
    0.33
    """
    _check_options(ci, bootstrap, seed)
    if bootstrap == 0:
        raise InputError(
            "bootstrap=0 is not supported for human agreement, which has no analytic "
            "interval; use 100 or more resamples (validate uses 1000 by default)"
        )
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 2:
        raise InputError("human agreement needs labels from at least 2 annotators")
    if len(annotators) != values.shape[1]:
        raise InputError(
            f"{len(annotators)} annotator names for {values.shape[1]} label columns; "
            "names and columns must line up"
        )
    combine_labels(values[:0], rule=rule, min_labels=min_labels)  # validate options early
    lv = np.asarray(levels, dtype=np.float64)
    k = int(lv.size)
    m = values.shape[1]
    idx = level_index(values, lv)
    if judge is not None:
        verdicts = np.asarray(judge, dtype=np.float64)
        if verdicts.shape != (values.shape[0],) or np.isnan(verdicts).any():
            raise InputError(
                "judge must have one verdict per item, none missing, to compare with the ceiling"
            )
        idx = np.hstack([idx, level_index(verdicts[:, None], lv)])
    unique_rows, unique_counts = np.unique(idx, axis=0, return_counts=True)
    pat = np.asarray(unique_rows, dtype=np.int64)
    jpat = pat[:, m] if judge is not None else None
    pat = pat[:, :m]
    cnt = np.asarray(unique_counts, dtype=np.float64)
    n_items = float(cnt.sum())
    n_pat = pat.shape[0]
    pat_values = np.where(pat >= 0, lv[np.clip(pat, 0, None)], np.nan)
    votes = (pat >= 0).sum(axis=1)

    ordinal = kind == "ordinal"
    alpha_level: Literal["nominal", "ordinal"] = "ordinal" if ordinal else "nominal"
    weights = quadratic_weights(lv) if ordinal else None
    kappa_name: Literal["cohen_kappa", "weighted_kappa"] = (
        "weighted_kappa" if ordinal else "cohen_kappa"
    )
    kappa_text = "quadratic weighted kappa" if ordinal else "Cohen's kappa"

    # Fleiss: complete patterns
    rc = rating_counts(pat, k).astype(np.float64)
    complete = (votes == m).astype(np.float64)
    p_i = ((rc**2).sum(axis=1) - m) / (m * (m - 1))

    # Alpha: sparse coincidence contributions per pattern
    rows, cols, data = [], [], []
    for a in range(m):
        for b in range(m):
            if a == b:
                continue
            ok = np.flatnonzero((pat[:, a] >= 0) & (pat[:, b] >= 0))
            rows.append(ok)
            cols.append(pat[ok, a] * k + pat[ok, b])
            data.append(1.0 / (votes[ok] - 1))
    coincidence = sparse.csr_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_pat, k * k),
    )

    # Ceiling: each annotator against the consensus of the others
    cell_ind: list[sparse.csr_matrix] = []
    judge_ind: list[sparse.csr_matrix] = []
    for a in range(m):
        cons = combine_labels(
            np.delete(pat_values, a, axis=1), rule=rule, min_labels=min_labels
        ).labels
        cons_idx = level_index(cons[:, None], lv)[:, 0]
        ok = np.flatnonzero((pat[:, a] >= 0) & (cons_idx >= 0))
        cell_ind.append(
            sparse.csr_matrix(
                (np.ones(ok.size), (ok, pat[ok, a] * k + cons_idx[ok])), shape=(n_pat, k * k)
            )
        )
        if jpat is not None:
            judge_ind.append(
                sparse.csr_matrix(
                    (np.ones(ok.size), (ok, cons_idx[ok] * k + jpat[ok])), shape=(n_pat, k * k)
                )
            )
    used_any = np.zeros(n_pat, dtype=bool)
    for s_a in cell_ind:
        used_any |= np.asarray(s_a.sum(axis=1)).ravel() > 0

    def table_kappa(tables: NDArray[np.float64]) -> NDArray[np.float64]:
        """Kappa per table, undefined (not 0) when either side used a single category."""
        kappa = kappa_statistic(tables, weights)
        single = ((tables.sum(axis=2) > 0).sum(axis=1) == 1) | (
            (tables.sum(axis=1) > 0).sum(axis=1) == 1
        )
        return np.asarray(np.where(single, np.nan, kappa))

    def statistics(
        w: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        with np.errstate(divide="ignore", invalid="ignore"):
            comp = w * complete
            n_c = comp.sum(axis=1)
            p_bar = comp @ p_i / n_c
            p_j = comp @ rc / (n_c[:, None] * m)
            p_e = (p_j**2).sum(axis=1)
            fleiss = np.where((n_c > 0) & (p_e < 1), (p_bar - p_e) / (1 - p_e), np.nan)
        o = np.asarray((coincidence.T @ w.T).T).reshape(-1, k, k)
        alpha = np.asarray(krippendorff_alpha_from_coincidence(o, lv, alpha_level))
        kappas = np.stack(
            [table_kappa(np.asarray((s_a.T @ w.T).T).reshape(-1, k, k)) for s_a in cell_ind]
        )
        if judge_ind:
            judge_kappas = np.stack(
                [table_kappa(np.asarray((s_j.T @ w.T).T).reshape(-1, k, k)) for s_j in judge_ind]
            )
            judge_kappas[np.isnan(kappas)] = np.nan
        else:
            judge_kappas = np.empty((0, w.shape[0]))
        return np.asarray(fleiss), alpha, kappas, judge_kappas

    def mean_defined(kappas: NDArray[np.float64]) -> NDArray[np.float64]:
        defined = ~np.isnan(kappas)
        total = np.where(defined, kappas, 0.0).sum(axis=0)
        count = defined.sum(axis=0)
        return np.asarray(np.where(count > 0, total / np.maximum(count, 1), np.nan))

    point_f, point_a, point_k, point_j = (x[..., 0] for x in statistics(cnt[None, :]))
    point_ceiling = float(mean_defined(point_k[:, None])[0])

    rng = np.random.default_rng(seed)
    probs = cnt / n_items
    batch = max(1, _BATCH_CELLS // max(n_pat, k * k))
    parts = []
    for done in range(0, bootstrap, batch):
        size = min(batch, bootstrap - done)
        parts.append(statistics(rng.multinomial(int(n_items), probs, size=size).astype(float)))
    rep_f = np.concatenate([p[0] for p in parts])
    rep_a = np.concatenate([p[1] for p in parts])
    rep_k = np.concatenate([p[2] for p in parts], axis=1)
    rep_c = mean_defined(rep_k)
    rep_j = np.concatenate([p[3] for p in parts], axis=1)

    warnings: list[str] = []
    suffix = f"bootstrap percentile interval over {bootstrap} item resamples"

    def estimate(value: float, reps: NDArray[np.float64], n: int, method: str, label: str
                 ) -> Estimate:  # fmt: skip
        if math.isnan(value):
            low = high = math.nan
        else:
            low, high, dropped = percentile_interval(reps, ci)
            if dropped:
                warnings.append(
                    f"{dropped} of {bootstrap} bootstrap resamples left {label} undefined and "
                    "were dropped from its interval."
                )
        return Estimate(
            value=value, ci_low=low, ci_high=high, method=f"{method}; {suffix}", n=n, ci_level=ci
        )

    n_complete = int(cnt[complete > 0].sum())
    n_labelled = int(cnt[votes > 0].sum())
    n_pairable = int(cnt[votes >= 2].sum())
    fleiss_est = estimate(
        float(point_f), rep_f, n_complete, "Fleiss' kappa (Fleiss 1971)", "Fleiss' kappa"
    )
    if math.isnan(float(point_f)):
        why = (
            f"no item was labelled by all {m} annotators"
            if n_complete == 0
            else "everyone used a single category"
        )
        warnings.append(f"Fleiss' kappa is undefined: {why}.")
    elif n_complete < n_labelled:
        warnings.append(
            f"Fleiss' kappa uses only the {n_complete} items labelled by every annotator "
            f"(of {n_labelled} items with any label)."
        )
    alpha_est = estimate(
        float(point_a), rep_a, n_pairable, f"Krippendorff's alpha ({alpha_level})", "alpha"
    )
    if math.isnan(float(point_a)):
        warnings.append(
            "Krippendorff's alpha is undefined (a single category, or fewer than 2 items with "
            "2 or more labels)."
        )

    per_annotator: list[AnnotatorKappa] = []
    for a, name in enumerate(annotators):
        table = np.asarray(cell_ind[a].T @ cnt).reshape(k, k)
        n_a = int(table.sum())
        value = float(point_k[a])
        est = estimate(
            value,
            rep_k[a],
            n_a,
            f"{kappa_text} against the {rule} of the other annotators",
            f"{name}'s kappa",
        )
        if math.isnan(value):
            hint = (
                f" With min_labels={min_labels} (--min-labels) the others' consensus needs at "
                f"least {min_labels} labels per item; try a smaller value."
                if min_labels > 1
                else ""
            )
            warnings.append(
                f"{name}: kappa is undefined (no item to compare with the other annotators, or "
                f"they or the others used a single category) and is left out of the ceiling.{hint}"
            )
        per_annotator.append(AnnotatorKappa(annotator=str(name), kappa=est))
    n_defined = int((~np.isnan(point_k)).sum())
    if 0 < n_defined < m:
        warnings.append(f"The human ceiling averages {n_defined} of {m} annotators.")
    ceiling = estimate(
        point_ceiling,
        rep_c,
        int(cnt[used_any].sum()),
        f"Human ceiling: mean leave-one-annotator-out {kappa_text}",
        "the ceiling",
    )
    like_for_like = None
    if judge is not None:
        like_for_like = estimate(
            float(mean_defined(point_j[:, None])[0]),
            mean_defined(rep_j),
            int(cnt[used_any].sum()),
            f"Judge {kappa_text} against the same leave-one-annotator-out consensuses",
            "the judge's like-for-like kappa",
        )
    return HumanAgreement(
        annotators=[str(x) for x in annotators],
        rule=rule,
        min_labels=min_labels,
        fleiss_kappa=fleiss_est,
        krippendorff_alpha=alpha_est,
        alpha_level=alpha_level,
        ceiling=ceiling,
        ceiling_kappa=kappa_name,
        judge_like_for_like=like_for_like,
        per_annotator=per_annotator,
        n_resamples=bootstrap,
        warnings=warnings,
    )
