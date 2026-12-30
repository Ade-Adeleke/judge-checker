"""Paired statistical comparison of two judges on the same human-labelled items."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Annotated, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, Field, field_validator
from scipy.sparse import csr_matrix
from scipy.stats import binomtest

from judge_checker.card import GateResult
from judge_checker.errors import InputError
from judge_checker.models import Estimate
from judge_checker.stats.agreement import (
    BinaryAgreement,
    _as_vector,
    _check_options,
    agreement_statistics,
    binary_agreement,
)
from judge_checker.stats.bootstrap import percentile_interval
from judge_checker.stats.categorical import (
    _BOOTSTRAP_CELLS,
    CategoricalAgreement,
    _level_text,
    _normal_interval,
    _vector,
    categorical_agreement,
    contingency_table,
    infer_levels,
    kappa_standard_error_table,
    kappa_statistic,
    krippendorff_alpha_from_tables,
    quadratic_weights,
)
from judge_checker.stats.intervals import wilson_interval

__all__ = [
    "ComparisonCard",
    "InterJudgeAgreement",
    "PairedBinaryComparison",
    "PairedCategoricalComparison",
    "PairedCorrectness",
    "PairedMetricDiff",
    "PairedProportionDiff",
    "compare_binary",
    "compare_categorical",
    "mcnemar_exact",
    "newcombe_paired_interval",
]


class PairedCorrectness(BaseModel):
    """Counts of exact match with human labels for two judges on the same items.

    Examples
    --------
    >>> pc = PairedCorrectness(both_right=30, only_a_right=5, only_b_right=12, both_wrong=3)
    >>> pc.n, pc.n_discordant
    (50, 17)
    """

    both_right: int = Field(ge=0)
    only_a_right: int = Field(ge=0)
    only_b_right: int = Field(ge=0)
    both_wrong: int = Field(ge=0)
    n_excluded: int = Field(default=0, ge=0)

    @property
    def n(self) -> int:
        """Items used in the paired comparison.

        Examples
        --------
        >>> PairedCorrectness(both_right=10, only_a_right=2, only_b_right=4, both_wrong=4).n
        20
        """
        return self.both_right + self.only_a_right + self.only_b_right + self.both_wrong

    @property
    def n_discordant(self) -> int:
        """Items where one judge matched the human label and the other did not.

        Examples
        --------
        >>> pc = PairedCorrectness(both_right=10, only_a_right=2, only_b_right=4, both_wrong=4)
        >>> pc.n_discordant
        6
        """
        return self.only_a_right + self.only_b_right


class PairedProportionDiff(BaseModel):
    """Paired comparison of one proportion between Judge A and Judge B (difference is B - A).

    ``p_value`` is the exact two-sided McNemar p-value for the discordant counts ``only_a``
    and ``only_b`` (``nan``, or ``null`` in JSON, when the stratum has no items).

    Examples
    --------
    >>> res = compare_binary([1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], bootstrap=0)
    >>> res.percent_agreement.difference.value, res.percent_agreement.only_b
    (0.25, 1)
    """

    judge_a: Estimate
    judge_b: Estimate
    difference: Estimate
    only_a: int = Field(ge=0)
    only_b: int = Field(ge=0)
    p_value: float

    @field_validator("p_value", mode="before")
    @classmethod
    def _null_is_nan(cls, v: object) -> object:
        return float("nan") if v is None else v


class PairedMetricDiff(BaseModel):
    """Paired comparison of one agreement statistic (difference is Judge B minus Judge A).

    Examples
    --------
    >>> res = compare_binary([1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], bootstrap=0)
    >>> round(res.cohen_kappa.difference.value, 2)
    0.5
    """

    judge_a: Estimate
    judge_b: Estimate
    difference: Estimate


class InterJudgeAgreement(BaseModel):
    """How closely Judge A and Judge B agree with each other on the same items.

    Examples
    --------
    >>> res = compare_binary([1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], bootstrap=0)
    >>> res.inter_judge.percent_agreement.value
    0.75
    """

    percent_agreement: Estimate
    cohen_kappa: Estimate
    weighted_kappa: Estimate | None = None


class PairedBinaryComparison(BaseModel):
    """Paired comparison of two binary judges against the same human labels.

    Every difference is Judge B minus Judge A. Proportion differences use Newcombe's (1998)
    Method 10 paired Wilson score interval and exact two-sided McNemar tests; the kappa
    difference uses a seeded paired item-level bootstrap percentile interval.

    Examples
    --------
    >>> human = [1, 1, 1, 1, 0, 0, 0, 0]
    >>> a = [1, 0, 1, 0, 0, 1, 0, 0]
    >>> b = [1, 1, 1, 1, 0, 0, 0, 0]
    >>> res = compare_binary(human, a, b, bootstrap=100, seed=0)
    >>> res.paired_correctness.only_b_right, round(res.cohen_kappa.difference.value, 2)
    (3, 0.75)
    """

    scale: Literal["binary"] = "binary"
    paired_correctness: PairedCorrectness
    judge_a: BinaryAgreement
    judge_b: BinaryAgreement
    percent_agreement: PairedProportionDiff
    cohen_kappa: PairedMetricDiff
    sensitivity: PairedProportionDiff
    specificity: PairedProportionDiff
    false_pass_rate: PairedProportionDiff
    false_fail_rate: PairedProportionDiff
    inter_judge: InterJudgeAgreement
    warnings: list[str] = Field(default_factory=list)


class PairedCategoricalComparison(BaseModel):
    """Paired comparison of two ordinal or nominal judges against the same human labels.

    Every difference is Judge B minus Judge A. Percent agreement uses Newcombe's (1998)
    Method 10 paired Wilson score interval and an exact two-sided McNemar test; differences in
    Cohen's kappa, quadratic weighted kappa (ordinal only) and Krippendorff's alpha use a
    seeded paired item-level bootstrap percentile interval over the shared item triples.

    Examples
    --------
    >>> human = [1, 2, 3, 1, 2, 3]
    >>> a = [1, 1, 3, 2, 2, 2]
    >>> b = [1, 2, 3, 1, 2, 3]
    >>> res = compare_categorical(human, a, b, scale="ordinal", bootstrap=100, seed=0)
    >>> res.paired_correctness.only_b_right, res.weighted_kappa.difference.value > 0
    (3, True)
    """

    scale: Literal["ordinal", "nominal"]
    levels: list[str]
    paired_correctness: PairedCorrectness
    judge_a: CategoricalAgreement
    judge_b: CategoricalAgreement
    percent_agreement: PairedProportionDiff
    cohen_kappa: PairedMetricDiff
    weighted_kappa: PairedMetricDiff | None = None
    krippendorff_alpha: PairedMetricDiff
    alpha_level: Literal["nominal", "ordinal"]
    inter_judge: InterJudgeAgreement
    warnings: list[str] = Field(default_factory=list)


ComparisonBody = Annotated[
    PairedBinaryComparison | PairedCategoricalComparison,
    Field(discriminator="scale"),
]


class ComparisonCard(BaseModel):
    """Versioned result of comparing two judges on the same human-labelled items.

    All differences are Judge B minus Judge A. The card holds no timestamps and no absolute
    paths, so the same inputs and seed always give the same bytes.

    Examples
    --------
    >>> from judge_checker import compare_judges
    >>> card = compare_judges(
    ...     "examples/labels.jsonl", "examples/verdicts.jsonl", "examples/verdicts.jsonl",
    ...     bootstrap=0,
    ... )
    >>> card.card_type, card.comparison.percent_agreement.difference.value
    ('comparison', 0.0)
    """

    schema_version: str = "1"
    judge_checker_version: str
    card_type: Literal["comparison"] = "comparison"
    label_kind: Literal["binary", "ordinal", "nominal", "pairwise"] = "binary"
    judge_a_id: str
    judge_b_id: str
    labels_file: str
    verdicts_a_file: str
    verdicts_b_file: str
    annotator: str
    n_items_labelled: int = Field(ge=0)
    ci_level: float
    bootstrap_resamples: int = Field(ge=0)
    seed: int
    comparison: ComparisonBody
    gates: list[GateResult] = Field(default_factory=list)

    @property
    def gates_passed(self) -> bool:
        """True when there are no gates or every gate passed.

        Examples
        --------
        >>> from judge_checker import compare_judges
        >>> card = compare_judges(
        ...     "examples/labels.jsonl", "examples/verdicts.jsonl", "examples/verdicts.jsonl",
        ...     bootstrap=0,
        ... )
        >>> card.gates_passed
        True
        """
        return all(g.passed for g in self.gates)

    def to_json(self, indent: int | None = 2) -> str:
        """Render the comparison card as strict JSON (undefined numbers become ``null``).

        Examples
        --------
        >>> import json
        >>> from judge_checker import compare_judges
        >>> card = compare_judges(
        ...     "examples/labels.jsonl", "examples/verdicts.jsonl", "examples/verdicts.jsonl",
        ...     bootstrap=0,
        ... )
        >>> json.loads(card.to_json())["card_type"]
        'comparison'
        """
        return self.model_dump_json(indent=indent) + "\n"

    def to_markdown(self) -> str:
        """Render the comparison card as Markdown.

        Examples
        --------
        >>> from judge_checker import compare_judges
        >>> card = compare_judges(
        ...     "examples/labels.jsonl", "examples/verdicts.jsonl", "examples/verdicts.jsonl",
        ...     bootstrap=0,
        ... )
        >>> card.to_markdown().splitlines()[0]
        '# Judge comparison: judge_a vs judge_b'
        """
        from judge_checker.report.markdown import render_comparison

        return render_comparison(self)

    def to_html(self) -> str:
        """Render the comparison card as one self-contained, printable HTML page (html extra).

        Examples
        --------
        >>> from judge_checker import compare_judges
        >>> card = compare_judges(
        ...     "examples/labels.jsonl", "examples/verdicts.jsonl", "examples/verdicts.jsonl",
        ...     bootstrap=0,
        ... )
        >>> card.to_html().splitlines()[0]
        '<!doctype html>'
        """
        from judge_checker.report.html import _render_html

        return _render_html(self)


def _check_nonneg_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise InputError(f"{name}={value!r} must be a non-negative whole number")
    return int(value)


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Exact two-sided McNemar test p-value from discordant pair counts.

    Conditional on ``n = only_a + only_b`` discordant items, under equal marginal rates
    ``only_b ~ Binomial(n, 0.5)``. Returns ``1.0`` when there are no discordant pairs.

    Parameters
    ----------
    only_a
        Items where only Judge A had the positive event (e.g. only Judge A was right).
    only_b
        Items where only Judge B had the positive event (e.g. only Judge B was right).

    Raises
    ------
    InputError
        If either count is negative or not a whole number.

    References
    ----------
    McNemar, Q. (1947), "Note on the sampling error of the difference between correlated
    proportions or percentages", Psychometrika 12(2), 153-157.
    Dietterich, T. G. (1998), "Approximate statistical tests for comparing supervised
    classification learning algorithms", Neural Computation 10(7), 1895-1923.

    Examples
    --------
    >>> round(mcnemar_exact(2, 12), 4)
    0.0129
    >>> mcnemar_exact(0, 0)
    1.0
    """
    a = _check_nonneg_int(only_a, "only_a")
    b = _check_nonneg_int(only_b, "only_b")
    total = a + b
    if total == 0:
        return 1.0
    return float(binomtest(min(a, b), total, 0.5, alternative="two-sided").pvalue)


def newcombe_paired_interval(
    both_positive: int,
    only_a: int,
    only_b: int,
    both_negative: int,
    *,
    level: float = 0.95,
) -> tuple[float, float]:
    """Newcombe (1998) Method 10 paired Wilson score confidence interval for ``p_B - p_A``.

    Given the four paired cell counts on ``n = both_positive + only_a + only_b + both_negative``
    items, where ``p_A = (both_positive + only_a) / n`` and
    ``p_B = (both_positive + only_b) / n``, combines the marginal Wilson score intervals using
    the sample phi correlation with Newcombe's ``n / 2`` attenuation when ``phi > 0``.
    Returns ``(nan, nan)`` when ``n == 0``.

    Parameters
    ----------
    both_positive, only_a, only_b, both_negative
        Non-negative paired cell counts.
    level
        Confidence level in ``(0, 1)``, default 0.95.

    Raises
    ------
    InputError
        If any count is negative or not a whole number, or ``level`` is not in ``(0, 1)``.

    References
    ----------
    Newcombe, R. G. (1998), "Improved confidence intervals for the difference between binomial
    proportions based on paired data", Statistics in Medicine 17(22), 2635-2650, Method 10.

    Examples
    --------
    >>> low, high = newcombe_paired_interval(20, 2, 12, 16)
    >>> round(low, 4), round(high, 4)
    (0.0562, 0.3292)
    """
    e = _check_nonneg_int(both_positive, "both_positive")
    f = _check_nonneg_int(only_a, "only_a")
    g = _check_nonneg_int(only_b, "only_b")
    h = _check_nonneg_int(both_negative, "both_negative")
    if not isinstance(level, (int, float)) or isinstance(level, bool) or not 0 < level < 1:
        raise InputError(f"level={level!r} must be between 0 and 1, for example 0.95")
    n = e + f + g + h
    if n == 0:
        return math.nan, math.nan

    l_a_arr, u_a_arr = wilson_interval(e + f, n, level)
    l_b_arr, u_b_arr = wilson_interval(e + g, n, level)
    p_a = (e + f) / n
    p_b = (e + g) / n
    l_a, u_a = float(l_a_arr), float(u_a_arr)
    l_b, u_b = float(l_b_arr), float(u_b_arr)

    dl_a, du_a = p_a - l_a, u_a - p_a
    dl_b, du_b = p_b - l_b, u_b - p_b

    # Compute products in float64 to avoid int64 overflow at large n (e.g. 100k items).
    denom = float(e + g) * float(f + h) * float(e + f) * float(g + h)
    if denom == 0.0:
        phi = 0.0
    else:
        num = float(e) * float(h) - float(f) * float(g)
        adj = max(num - n / 2.0, 0.0) if num > 0.0 else num
        phi = adj / math.sqrt(denom)

    delta = p_b - p_a
    half_low = math.sqrt(max(0.0, dl_b**2 - 2.0 * phi * dl_b * du_a + du_a**2))
    half_high = math.sqrt(max(0.0, du_b**2 - 2.0 * phi * du_b * dl_a + dl_a**2))
    return max(-1.0, delta - half_low), min(1.0, delta + half_high)


def _paired_proportion_diff(
    est_a: Estimate,
    est_b: Estimate,
    event_a: NDArray[np.bool_],
    event_b: NDArray[np.bool_],
    *,
    label: str,
    level: float,
) -> PairedProportionDiff:
    n = int(event_a.size)
    both_pos = int(np.sum(event_a & event_b))
    only_a = int(np.sum(event_a & ~event_b))
    only_b = int(np.sum(~event_a & event_b))
    both_neg = int(np.sum(~event_a & ~event_b))
    if n == 0:
        diff = math.nan
        low, high = math.nan, math.nan
        p_val = math.nan
    else:
        diff = float(est_b.value - est_a.value)
        low, high = newcombe_paired_interval(both_pos, only_a, only_b, both_neg, level=level)
        p_val = mcnemar_exact(only_a, only_b)
    return PairedProportionDiff(
        judge_a=est_a,
        judge_b=est_b,
        difference=Estimate(
            value=diff,
            ci_low=low,
            ci_high=high,
            method=f"{label} difference (B - A); Newcombe (1998) Method 10 paired Wilson interval",
            n=n,
            ci_level=level,
        ),
        only_a=only_a,
        only_b=only_b,
        p_value=p_val,
    )


def _paired_metric_diff(
    est_a: Estimate,
    est_b: Estimate,
    samples: NDArray[np.float64] | None,
    *,
    label: str,
    n: int,
    ci: float,
    bootstrap: int,
    warnings: list[str],
) -> PairedMetricDiff:
    diff = (
        math.nan
        if math.isnan(est_a.value) or math.isnan(est_b.value)
        else float(est_b.value - est_a.value)
    )
    if bootstrap and samples is not None and not math.isnan(diff):
        low, high, dropped = percentile_interval(samples, ci)
        method = (
            f"{label} difference (B - A); paired bootstrap percentile interval over "
            f"{bootstrap} item resamples"
        )
        if dropped:
            warnings.append(
                f"{dropped} of {bootstrap} bootstrap resamples left {label} difference undefined "
                "and were dropped from its interval."
            )
    else:
        low, high = math.nan, math.nan
        method = (
            f"{label} difference (B - A); no interval (bootstrap=0)"
            if not bootstrap
            else f"{label} difference (B - A); paired bootstrap percentile interval over "
            f"{bootstrap} item resamples"
        )
    return PairedMetricDiff(
        judge_a=est_a,
        judge_b=est_b,
        difference=Estimate(
            value=diff,
            ci_low=low,
            ci_high=high,
            method=method,
            n=n,
            ci_level=ci,
        ),
    )


def _check_three_vectors(
    h: NDArray[np.float64], a: NDArray[np.float64], b: NDArray[np.float64]
) -> NDArray[np.bool_]:
    if not (h.shape == a.shape == b.shape):
        raise InputError(
            f"human ({h.shape[0]}), judge_a ({a.shape[0]}) and judge_b ({b.shape[0]}) must have "
            "the same length so they line up item by item"
        )
    for name, vec in (("judge_a", a), ("judge_b", b)):
        if np.isnan(vec).any():
            index = int(np.flatnonzero(np.isnan(vec))[0])
            raise InputError(
                f"{name} verdict at index {index} is missing; both judges must answer every item"
            )
    keep: NDArray[np.bool_] = ~np.isnan(h)
    if not keep.any():
        raise InputError(
            "all human labels are missing; there is nothing to compare the judges with"
        )
    return keep


def _binary_paired_bootstrap_kappa(
    hk: NDArray[np.int64],
    ak: NDArray[np.int64],
    bk: NDArray[np.int64],
    bootstrap: int,
    seed: int,
) -> NDArray[np.float64]:
    """Draw exact item-level paired bootstrap replicates of ``kappa_B - kappa_A``."""
    n = int(hk.size)
    # 8 cells indexed by (h << 2) | (a << 1) | b:
    # 0:(0,0,0), 1:(0,0,1), 2:(0,1,0), 3:(0,1,1), 4:(1,0,0), 5:(1,0,1), 6:(1,1,0), 7:(1,1,1)
    codes = (hk << 2) | (ak << 1) | bk
    counts = np.bincount(codes, minlength=8).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n, counts / n, size=bootstrap).astype(np.int64)
    tp_a = draws[:, 6] + draws[:, 7]
    fn_a = draws[:, 4] + draws[:, 5]
    fp_a = draws[:, 2] + draws[:, 3]
    tn_a = draws[:, 0] + draws[:, 1]
    tp_b = draws[:, 5] + draws[:, 7]
    fn_b = draws[:, 4] + draws[:, 6]
    fp_b = draws[:, 1] + draws[:, 3]
    tn_b = draws[:, 0] + draws[:, 2]
    ka = agreement_statistics(tp_a, fn_a, fp_a, tn_a)["cohen_kappa"]
    kb = agreement_statistics(tp_b, fn_b, fp_b, tn_b)["cohen_kappa"]
    return np.asarray(kb - ka, dtype=np.float64)


def compare_binary(
    human: ArrayLike,
    judge_a: ArrayLike,
    judge_b: ArrayLike,
    *,
    ci: float = 0.95,
    bootstrap: int = 1000,
    seed: int = 0,
) -> PairedBinaryComparison:
    """Compare two binary judges evaluated on the same human-labelled items.

    Every difference is Judge B minus Judge A. Proportion differences (percent agreement,
    sensitivity, specificity, false-pass rate, false-fail rate) use Newcombe's (1998)
    Method 10 paired Wilson score interval and exact two-sided McNemar tests. The Cohen's
    kappa difference uses a seeded paired item-level percentile bootstrap over the 8 joint
    ``(human, judge_a, judge_b)`` cells (set ``bootstrap=0`` to omit its interval).

    Parameters
    ----------
    human, judge_a, judge_b
        1-D arrays of 1 (pass) and 0 (fail); ``human`` may contain ``nan`` for missing labels,
        which are excluded and counted.
    ci
        Confidence level, default 0.95.
    bootstrap
        Paired bootstrap resamples for the Cohen's kappa difference (0, or 100 to 1,000,000;
        default 1000).
    seed
        Seed for the bootstrap random generator.

    Raises
    ------
    InputError
        For invalid labels, mismatched lengths, missing judge verdicts, or invalid options.

    References
    ----------
    McNemar, Q. (1947), Psychometrika 12(2); Dietterich, T. G. (1998), Neural Computation
    10(7); Newcombe, R. G. (1998), Statistics in Medicine 17(22), Method 10; Efron, B. and
    Tibshirani, R. (1993), *An Introduction to the Bootstrap*.

    Examples
    --------
    >>> human = [1, 1, 1, 1, 0, 0, 0, 0]
    >>> a = [1, 0, 1, 0, 0, 1, 0, 0]
    >>> b = [1, 1, 1, 1, 0, 0, 0, 0]
    >>> res = compare_binary(human, a, b, bootstrap=100, seed=0)
    >>> res.percent_agreement.difference.value, res.paired_correctness.only_b_right
    (0.375, 3)
    """
    _check_options(ci, bootstrap, seed)
    h = _as_vector(human, "human")
    a = _as_vector(judge_a, "judge_a")
    b = _as_vector(judge_b, "judge_b")
    keep = _check_three_vectors(h, a, b)
    n_excluded = int((~keep).sum())

    res_a = binary_agreement(h, a, ci=ci, bootstrap=0, seed=seed)
    res_b = binary_agreement(h, b, ci=ci, bootstrap=0, seed=seed)

    hk = (h[keep] == 1).astype(np.int64)
    ak = (a[keep] == 1).astype(np.int64)
    bk = (b[keep] == 1).astype(np.int64)
    n = int(hk.size)

    right_a = ak == hk
    right_b = bk == hk
    paired = PairedCorrectness(
        both_right=int(np.sum(right_a & right_b)),
        only_a_right=int(np.sum(right_a & ~right_b)),
        only_b_right=int(np.sum(~right_a & right_b)),
        both_wrong=int(np.sum(~right_a & ~right_b)),
        n_excluded=n_excluded,
    )

    pos = hk == 1
    neg = hk == 0
    pa_pos, pb_pos = ak[pos] == 1, bk[pos] == 1
    pa_neg, pb_neg = ak[neg] == 0, bk[neg] == 0

    pct_diff = _paired_proportion_diff(
        res_a.percent_agreement,
        res_b.percent_agreement,
        right_a,
        right_b,
        label="percent agreement",
        level=ci,
    )
    sens_diff = _paired_proportion_diff(
        res_a.sensitivity, res_b.sensitivity, pa_pos, pb_pos, label="sensitivity", level=ci
    )
    spec_diff = _paired_proportion_diff(
        res_a.specificity, res_b.specificity, pa_neg, pb_neg, label="specificity", level=ci
    )
    fpr_diff = _paired_proportion_diff(
        res_a.false_pass_rate,
        res_b.false_pass_rate,
        ~pa_neg,
        ~pb_neg,
        label="false-pass rate",
        level=ci,
    )
    fnr_diff = _paired_proportion_diff(
        res_a.false_fail_rate,
        res_b.false_fail_rate,
        ~pa_pos,
        ~pb_pos,
        label="false-fail rate",
        level=ci,
    )

    warnings: list[str] = []
    delta_kappa_samples = (
        _binary_paired_bootstrap_kappa(hk, ak, bk, bootstrap, seed) if bootstrap else None
    )
    kappa_diff = _paired_metric_diff(
        res_a.cohen_kappa,
        res_b.cohen_kappa,
        delta_kappa_samples,
        label="Cohen's kappa",
        n=n,
        ci=ci,
        bootstrap=bootstrap,
        warnings=warnings,
    )

    ab = binary_agreement(a[keep], b[keep], ci=ci, bootstrap=0, seed=seed)
    inter = InterJudgeAgreement(
        percent_agreement=ab.percent_agreement,
        cohen_kappa=ab.cohen_kappa,
    )

    if n_excluded:
        noun = (
            "item with a missing human label was"
            if n_excluded == 1
            else "items with a missing human label were"
        )
        warnings.append(f"{n_excluded} {noun} excluded.")
    if paired.n_discordant == 0:
        warnings.append(
            "Both judges agreed on correctness for every item (0 discordant pairs), so "
            "McNemar's p-value is 1.0."
        )
    if not pos.any():
        warnings.append(
            "Humans marked no items pass, so sensitivity and false-fail rate differences are "
            "undefined."
        )
    if not neg.any():
        warnings.append(
            "Humans marked no items fail, so specificity and false-pass rate differences are "
            "undefined."
        )
    if ak.min() == ak.max():
        warnings.append("Judge A gave the same verdict on every item.")
    if bk.min() == bk.max():
        warnings.append("Judge B gave the same verdict on every item.")
    if math.isnan(kappa_diff.difference.value):
        warnings.append(
            "Cohen's kappa difference is undefined because at least one judge's kappa is undefined."
        )
    elif not bootstrap:
        warnings.append(
            "There is no analytic interval for Cohen's kappa difference; use bootstrap for one."
        )

    return PairedBinaryComparison(
        paired_correctness=paired,
        judge_a=res_a,
        judge_b=res_b,
        percent_agreement=pct_diff,
        cohen_kappa=kappa_diff,
        sensitivity=sens_diff,
        specificity=spec_diff,
        false_pass_rate=fpr_diff,
        false_fail_rate=fnr_diff,
        inter_judge=inter,
        warnings=warnings,
    )


def _categorical_paired_bootstrap(
    hi: NDArray[np.intp],
    ai: NDArray[np.intp],
    bi: NDArray[np.intp],
    lv: NDArray[np.float64],
    weights: NDArray[np.float64] | None,
    alpha_level: Literal["nominal", "ordinal"],
    bootstrap: int,
    seed: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, NDArray[np.float64]]:
    """Draw exact paired item-level bootstrap replicates of delta kappa, wkappa and alpha."""
    k = int(lv.size)
    n = int(hi.size)
    codes = (hi.astype(np.int64) * k + ai.astype(np.int64)) * k + bi.astype(np.int64)
    uniq, counts = np.unique(codes, return_counts=True)
    u = int(uniq.size)
    u_h = uniq // (k * k)
    u_a = (uniq // k) % k
    u_b = uniq % k
    pair_a = u_h * k + u_a
    pair_b = u_h * k + u_b

    ones = np.ones(u, dtype=np.float64)
    rows = np.arange(u, dtype=np.int64)
    map_a = csr_matrix((ones, (pair_a, rows)), shape=(k * k, u))
    map_b = csr_matrix((ones, (pair_b, rows)), shape=(k * k, u))
    probs = counts.astype(np.float64) / n

    rng = np.random.default_rng(seed)
    batch = max(1, min(bootstrap, _BOOTSTRAP_CELLS // max(u, k * k)))
    dk_parts: list[NDArray[np.float64]] = []
    dwk_parts: list[NDArray[np.float64]] = []
    da_parts: list[NDArray[np.float64]] = []
    for done in range(0, bootstrap, batch):
        m = min(batch, bootstrap - done)
        w = rng.multinomial(n, probs, size=m).astype(np.float64)
        tables_a = np.asarray((map_a @ w.T).T, dtype=np.float64).reshape(m, k, k)
        tables_b = np.asarray((map_b @ w.T).T, dtype=np.float64).reshape(m, k, k)
        dk_parts.append(kappa_statistic(tables_b) - kappa_statistic(tables_a))
        if weights is not None:
            dwk_parts.append(
                kappa_statistic(tables_b, weights) - kappa_statistic(tables_a, weights)
            )
        da_parts.append(
            krippendorff_alpha_from_tables(tables_b, lv, alpha_level)
            - krippendorff_alpha_from_tables(tables_a, lv, alpha_level)
        )
    dk = np.concatenate(dk_parts)
    dwk = np.concatenate(dwk_parts) if weights is not None else None
    da = np.concatenate(da_parts)
    return dk, dwk, da


def _inter_judge_categorical(
    a_kept: NDArray[np.float64],
    b_kept: NDArray[np.float64],
    lv: NDArray[np.float64],
    weights: NDArray[np.float64] | None,
    ci: float,
) -> InterJudgeAgreement:
    table_ab, _ = contingency_table(a_kept, b_kept, lv)
    n = int(table_ab.sum())
    low_p, high_p = wilson_interval(int(np.trace(table_ab)), n, ci)
    pct = Estimate(
        value=float(np.trace(table_ab)) / n,
        ci_low=float(low_p),
        ci_high=float(high_p),
        method="percent agreement (not chance-corrected); Wilson interval",
        n=n,
        ci_level=ci,
    )
    single_class = bool(
        (table_ab.sum(axis=1) > 0).sum() == 1 or (table_ab.sum(axis=0) > 0).sum() == 1
    )

    def make_kappa(w: NDArray[np.float64] | None, method: str) -> Estimate:
        val = float(kappa_statistic(table_ab, w))
        if single_class and not math.isnan(val):
            low, high = math.nan, math.nan
        else:
            low, high = _normal_interval(val, kappa_standard_error_table(table_ab, w), ci)
        return Estimate(value=val, ci_low=low, ci_high=high, method=method, n=n, ci_level=ci)

    return InterJudgeAgreement(
        percent_agreement=pct,
        cohen_kappa=make_kappa(None, "Cohen's kappa; Fleiss-Cohen-Everitt (1969) standard error"),
        weighted_kappa=(
            make_kappa(
                weights,
                "quadratic weighted kappa; Fleiss-Cohen-Everitt (1969) standard error",
            )
            if weights is not None
            else None
        ),
    )


def compare_categorical(
    human: ArrayLike,
    judge_a: ArrayLike,
    judge_b: ArrayLike,
    *,
    scale: Literal["ordinal", "nominal"],
    levels: Sequence[float] | None = None,
    names: Sequence[str] | None = None,
    ids: Sequence[str] | None = None,
    ci: float = 0.95,
    bootstrap: int = 1000,
    seed: int = 0,
) -> PairedCategoricalComparison:
    """Compare two ordinal or nominal judges evaluated on the same human-labelled items.

    Every difference is Judge B minus Judge A. Percent agreement uses Newcombe's (1998)
    Method 10 paired Wilson score interval and an exact two-sided McNemar test on exact
    matches with the human label. Differences in Cohen's kappa, quadratic weighted kappa
    (ordinal only) and Krippendorff's alpha use a seeded paired item-level bootstrap over
    the observed ``(human, judge_a, judge_b)`` triples.

    Parameters
    ----------
    human, judge_a, judge_b
        1-D arrays of level values (ordinal: whole numbers; nominal: category codes).
    scale
        ``"ordinal"`` or ``"nominal"``.
    levels
        All values on the scale in ascending order. Default: inferred jointly across human,
        ``judge_a`` and ``judge_b``.
    names
        Display names for the levels (default: the values as text).
    ids
        Item ids, used only to name the item in an out-of-scale error.
    ci, bootstrap, seed
        Confidence level, paired bootstrap resamples (0, or 100 to 1,000,000; default 1000),
        and random seed.

    Raises
    ------
    InputError
        For invalid labels, scale, levels, names, or options.

    Examples
    --------
    >>> human = [1, 2, 3, 1, 2, 3, 2, 3]
    >>> a = [1, 1, 3, 2, 2, 2, 2, 3]
    >>> b = [1, 2, 3, 1, 2, 3, 2, 3]
    >>> res = compare_categorical(human, a, b, scale="ordinal", bootstrap=100, seed=0)
    >>> res.levels, res.weighted_kappa.difference.value > 0
    (['1', '2', '3'], True)
    """
    _check_options(ci, bootstrap, seed)
    if scale not in ("ordinal", "nominal"):
        raise InputError(f"unknown scale {scale!r}; use 'ordinal' or 'nominal'")
    h = _vector(human, "human")
    a = _vector(judge_a, "judge_a")
    b = _vector(judge_b, "judge_b")
    keep = _check_three_vectors(h, a, b)
    n_excluded = int((~keep).sum())

    if levels is None:
        lv = infer_levels(h, np.concatenate([a, b]), scale)
    else:
        lv = np.asarray(levels, dtype=np.float64)
    level_names = list(names) if names is not None else [_level_text(x) for x in lv]
    if len(level_names) != lv.size:
        raise InputError(f"names has {len(level_names)} entries but there are {lv.size} levels")

    # Validate both judges against the shared level grid before computing agreements.
    contingency_table(h, a, lv, ids)
    contingency_table(h, b, lv, ids)

    res_a = categorical_agreement(
        h,
        a,
        scale=scale,
        levels=lv.tolist(),
        names=level_names,
        ids=ids,
        ci=ci,
        bootstrap=bootstrap,
        seed=seed,
    )
    res_b = categorical_agreement(
        h,
        b,
        scale=scale,
        levels=lv.tolist(),
        names=level_names,
        ids=ids,
        ci=ci,
        bootstrap=bootstrap,
        seed=seed,
    )

    hk, ak, bk = h[keep], a[keep], b[keep]
    n = int(hk.size)
    hi = np.searchsorted(lv, hk)
    ai = np.searchsorted(lv, ak)
    bi = np.searchsorted(lv, bk)

    right_a = ai == hi
    right_b = bi == hi
    paired = PairedCorrectness(
        both_right=int(np.sum(right_a & right_b)),
        only_a_right=int(np.sum(right_a & ~right_b)),
        only_b_right=int(np.sum(~right_a & right_b)),
        both_wrong=int(np.sum(~right_a & ~right_b)),
        n_excluded=n_excluded,
    )

    pct_diff = _paired_proportion_diff(
        res_a.percent_agreement,
        res_b.percent_agreement,
        right_a,
        right_b,
        label="percent agreement",
        level=ci,
    )

    ordinal = scale == "ordinal"
    weights = quadratic_weights(lv) if ordinal else None
    alpha_level: Literal["nominal", "ordinal"] = "ordinal" if ordinal else "nominal"

    warnings: list[str] = []
    dk_s: NDArray[np.float64] | None
    dwk_s: NDArray[np.float64] | None
    da_s: NDArray[np.float64] | None
    if bootstrap:
        dk_s, dwk_s, da_s = _categorical_paired_bootstrap(
            hi, ai, bi, lv, weights, alpha_level, bootstrap, seed
        )
    else:
        dk_s = dwk_s = da_s = None

    kappa_diff = _paired_metric_diff(
        res_a.cohen_kappa,
        res_b.cohen_kappa,
        dk_s,
        label="Cohen's kappa",
        n=n,
        ci=ci,
        bootstrap=bootstrap,
        warnings=warnings,
    )
    wkappa_diff: PairedMetricDiff | None = None
    if ordinal and res_a.weighted_kappa is not None and res_b.weighted_kappa is not None:
        wkappa_diff = _paired_metric_diff(
            res_a.weighted_kappa,
            res_b.weighted_kappa,
            dwk_s,
            label="quadratic weighted kappa",
            n=n,
            ci=ci,
            bootstrap=bootstrap,
            warnings=warnings,
        )
    alpha_diff = _paired_metric_diff(
        res_a.krippendorff_alpha,
        res_b.krippendorff_alpha,
        da_s,
        label=f"Krippendorff's alpha ({alpha_level})",
        n=n,
        ci=ci,
        bootstrap=bootstrap,
        warnings=warnings,
    )

    inter = _inter_judge_categorical(ak, bk, lv, weights, ci)

    if n_excluded:
        noun = (
            "item with a missing human label was"
            if n_excluded == 1
            else "items with a missing human label were"
        )
        warnings.append(f"{n_excluded} {noun} excluded.")
    if paired.n_discordant == 0:
        warnings.append(
            "Both judges agreed on exact match with human labels for every item (0 discordant "
            "pairs), so McNemar's p-value is 1.0."
        )
    if np.unique(ai).size == 1:
        warnings.append("Judge A used a single category on every item.")
    if np.unique(bi).size == 1:
        warnings.append("Judge B used a single category on every item.")
    if math.isnan(kappa_diff.difference.value):
        warnings.append(
            "Cohen's kappa difference is undefined because at least one judge's kappa is undefined."
        )
    if math.isnan(alpha_diff.difference.value):
        warnings.append(
            "Krippendorff's alpha difference is undefined because at least one judge's alpha is "
            "undefined."
        )
    if not bootstrap and not (
        math.isnan(kappa_diff.difference.value) and math.isnan(alpha_diff.difference.value)
    ):
        warnings.append(
            "There are no analytic intervals for kappa or alpha differences; use bootstrap for "
            "them."
        )

    return PairedCategoricalComparison(
        scale=scale,
        levels=level_names,
        paired_correctness=paired,
        judge_a=res_a,
        judge_b=res_b,
        percent_agreement=pct_diff,
        cohen_kappa=kappa_diff,
        weighted_kappa=wkappa_diff,
        krippendorff_alpha=alpha_diff,
        alpha_level=alpha_level,
        inter_judge=inter,
        warnings=warnings,
    )
