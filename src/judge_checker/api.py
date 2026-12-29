"""The high-level Python API."""

from __future__ import annotations

import math
import os
import tempfile
import zlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from judge_checker._version import __version__
from judge_checker.card import GateResult, JudgeCard
from judge_checker.errors import InputError, JudgeError
from judge_checker.io import (
    align_verdicts,
    category_names,
    load_items,
    load_labels,
    load_verdicts,
    parse_label,
)
from judge_checker.judges.base import Judge
from judge_checker.judges.cache import VerdictCache
from judge_checker.judges.llm import LLMJudge
from judge_checker.judges.runner import RunResult, _Stopped, plan_calls, run_judge, save_verdicts
from judge_checker.models import Item, LabelSet, Verdict
from judge_checker.probes import (
    LengthProbe,
    PositionProbe,
    Probe,
    ProbeContext,
    ProbeResult,
    ProbeSetup,
    SelfPreferenceProbe,
)
from judge_checker.probes.gates import probe_gates
from judge_checker.stats.agreement import BinaryAgreement, _is_int, binary_agreement
from judge_checker.stats.categorical import (
    CategoricalAgreement,
    categorical_agreement,
    infer_levels,
)
from judge_checker.stats.compare import (
    ComparisonCard,
    PairedBinaryComparison,
    PairedCategoricalComparison,
    compare_binary,
    compare_categorical,
)
from judge_checker.stats.consistency import Consistency, consistency
from judge_checker.stats.correction import CorrectedPassRate, corrected_pass_rate
from judge_checker.stats.humans import combine_labels, human_agreement

_GATE_TOLERANCE = 1e-9

__all__ = [
    "check_consistency",
    "compare_judges",
    "correct_pass_rate",
    "estimate",
    "probe",
    "validate",
]


def _pick_judge(
    all_verdicts: list[Verdict], judge_id: str | None, file_name: str
) -> tuple[str, list[Verdict]]:
    """Return the chosen judge's id and its verdicts from a verdicts file."""
    judges = sorted({v.judge_id for v in all_verdicts})
    if judge_id is None:
        if len(judges) > 1:
            raise InputError(
                f"{file_name} has verdicts from several judges ({', '.join(judges)}); "
                "choose one with judge_id= (command line: --judge-id)"
            )
        return judges[0], all_verdicts
    if judge_id in judges:
        return judge_id, [v for v in all_verdicts if v.judge_id == judge_id]
    if judges == ["judge"]:  # no judge_id column: the argument just names the judge
        return judge_id, all_verdicts
    raise InputError(f"judge {judge_id!r} not found in {file_name}; available: {', '.join(judges)}")


def validate(
    labels: str | os.PathLike[str],
    verdicts: str | os.PathLike[str],
    *,
    scale: Literal["binary", "ordinal", "nominal", "pairwise"] = "binary",
    levels: tuple[int, int] | None = None,
    annotator: str | None = None,
    combine: Literal["majority", "unanimous"] = "majority",
    min_labels: int = 1,
    judge_id: str | None = None,
    ci: float = 0.95,
    bootstrap: int | None = None,
    seed: int = 0,
    fail_under_kappa: float | None = None,
) -> JudgeCard:
    """Check a judge's existing verdicts against human labels and return a judge card.

    No LLM calls are made. Labels and verdicts are matched by ``id``.

    Parameters
    ----------
    labels, verdicts
        JSONL or CSV files (see :func:`~judge_checker.load_labels` and
        :func:`~judge_checker.load_verdicts`).
    scale
        ``"binary"`` (pass/fail, default), ``"ordinal"`` (whole-number scores such as 1 to 5),
        ``"nominal"`` (unordered categories) or ``"pairwise"`` (``A``, ``B`` or ``tie``, scored
        as three nominal categories).
    levels
        Ordinal only: the scale as ``(min, max)``. Default: the whole numbers from the smallest
        to the largest score seen in the labels and verdicts.
    annotator
        Compare with this one annotator. Default: with one annotator in the file, theirs; with
        several, the consensus of all of them (see ``combine``). The card also reports how
        well the annotators agree with each other when there are several.
    combine, min_labels
        How several annotators become one label per item. ``"majority"`` (default) takes the
        single most-voted label and ``"unanimous"`` needs everyone who labelled the item to
        agree; ties and disagreements are excluded and counted in the card's warnings. Items
        with fewer than ``min_labels`` labels (default 1) are excluded too.
    judge_id
        Which judge to validate when the verdicts file has a ``judge_id`` column with several
        judges; if there is no such column it just names the judge (default ``"judge"``).
    ci, bootstrap, seed
        Confidence level, bootstrap resamples and seed. ``bootstrap=None`` means 0 (analytic
        intervals) for binary and 1000 for ordinal and nominal, where it is the number of
        resamples for Krippendorff's alpha; see :func:`~judge_checker.binary_agreement` and
        :func:`~judge_checker.stats.categorical.categorical_agreement`.
    fail_under_kappa
        If given, add a gate that passes when kappa is at least this value: quadratic weighted
        kappa for an ordinal scale, Cohen's kappa otherwise (a kappa that cannot be computed
        fails the gate). The comparison allows 1e-9 of rounding error.

    Raises
    ------
    InputError
        For any problem with the files or arguments, with a message saying how to fix it.

    Examples
    --------
    >>> card = validate("examples/labels.jsonl", "examples/verdicts.jsonl")
    >>> round(card.agreement.cohen_kappa.value, 2)
    0.68
    """
    combine_labels(np.empty((0, 1)), rule=combine, min_labels=min_labels)  # validate early
    if fail_under_kappa is not None and not (-1.0 <= fail_under_kappa <= 1.0):
        raise InputError(
            f"fail_under_kappa={fail_under_kappa!r} is not a kappa value; use a number from -1 to 1"
        )
    if scale not in ("binary", "ordinal", "nominal", "pairwise"):
        raise InputError(f"unknown scale {scale!r}; use binary, ordinal, nominal or pairwise")
    if levels is not None:
        if scale != "ordinal":
            raise InputError(f"levels only applies to scale='ordinal', not {scale!r}")
        if len(levels) != 2 or not levels[0] < levels[1]:
            raise InputError(f"levels={levels!r} must be (min, max) with min below max")
    if bootstrap is None:
        bootstrap = 0 if scale == "binary" else 1000
    label_set = load_labels(labels, kind=scale)
    all_verdicts = load_verdicts(verdicts, kind=scale)
    judge_id, verdict_list = _pick_judge(all_verdicts, judge_id, Path(verdicts).name)

    many = len(label_set.annotators) > 1
    consensus = None
    if annotator is None and not many:
        column = 0
    elif annotator is None:
        column = -1
    elif annotator in label_set.annotators:
        column = label_set.annotators.index(annotator)
    else:
        raise InputError(
            f"annotator {annotator!r} not found in {Path(labels).name}; "
            f"available: {', '.join(label_set.annotators)}"
        )

    judge = align_verdicts(label_set, verdict_list)
    all_judge = judge
    ids = label_set.ids
    if column >= 0:
        human = label_set.matrix[:, column]
        annotator_text = label_set.annotators[column]
        tie_warnings: list[str] = []
    else:
        consensus = combine_labels(label_set.matrix, rule=combine, min_labels=min_labels)
        human = consensus.labels
        if np.isnan(human).all():
            if consensus.n_below_min:
                advice = "lower the minimum number of labels (--min-labels)"
            elif combine == "unanimous":
                advice = "use the majority rule instead of unanimous (--combine majority)"
            else:
                advice = "the annotators disagree on every labelled item, so check the labels"
            raise InputError(
                f"no item has a consensus label ({consensus.n_no_consensus} tied or "
                f"disagreeing, {consensus.n_below_min} with fewer than {min_labels} labels, "
                f"{consensus.n_unlabelled} unlabelled); {advice}"
            )
        dropped = (consensus.n_votes > 0) & np.isnan(human)
        keep = ~dropped
        human, judge = human[keep], judge[keep]
        ids = [i for i, k in zip(label_set.ids, keep, strict=True) if k]
        annotator_text = (
            f"consensus ({combine} of {len(label_set.annotators)} annotators: "
            f"{', '.join(label_set.annotators)})"
        )
        tie_warnings = []
        if consensus.n_no_consensus:
            n = consensus.n_no_consensus
            tie_warnings.append(
                f"{n} item where the annotators tied or disagreed was excluded."
                if n == 1
                else f"{n} items where the annotators tied or disagreed were excluded."
            )
        if consensus.n_below_min:
            n = consensus.n_below_min
            tie_warnings.append(
                f"{n} item with fewer than {min_labels} labels was excluded."
                if n == 1
                else f"{n} items with fewer than {min_labels} labels were excluded."
            )
    agreement: BinaryAgreement | CategoricalAgreement
    if scale == "binary":
        agreement = binary_agreement(human, judge, ci=ci, bootstrap=bootstrap, seed=seed)
        gated, gate_name = agreement.cohen_kappa, "cohen_kappa"
    else:
        if scale == "ordinal":
            if levels is not None and not all(
                isinstance(x, int) and not isinstance(x, bool) for x in levels
            ):
                raise InputError(
                    f"levels must be two whole numbers such as (1, 5), got {tuple(levels)!r}"
                )
            scale_levels = None if levels is None else list(range(levels[0], levels[1] + 1))
            names = None
        else:
            names = category_names(label_set, verdict_list)
            scale_levels = list(range(len(names)))
        agreement = categorical_agreement(
            human,
            judge,
            scale="ordinal" if scale == "ordinal" else "nominal",
            levels=scale_levels,
            names=names,
            ids=ids,
            ci=ci,
            bootstrap=bootstrap,
            seed=seed,
        )
        if names is not None:
            judge_only = names[len(label_set.categories) :]
            if judge_only:
                shown = ", ".join(repr(c) for c in judge_only[:5])
                more = f" and {len(judge_only) - 5} more" if len(judge_only) > 5 else ""
                agreement.warnings.append(
                    f"The judge used categories no human used: {shown}{more}. If these are "
                    "spelling or formatting differences (for example '1.0' and '1', or "
                    "capital letters), make the labels match."
                )
        if scale == "ordinal" and agreement.weighted_kappa is not None:
            gated, gate_name = agreement.weighted_kappa, "weighted_kappa"
        else:
            gated, gate_name = agreement.cohen_kappa, "cohen_kappa"
    agreement.warnings.extend(tie_warnings)
    if not many and (combine != "majority" or min_labels != 1):
        agreement.warnings.append(
            "combine and min_labels have no effect: the labels file has one annotator."
        )
    humans = None
    if many:
        if scale == "binary":
            human_levels: list[float] = [0.0, 1.0]
        elif scale == "ordinal":
            # Leave-one-out comparisons can use items dropped from the main consensus.
            human_levels = infer_levels(label_set.matrix.ravel(), all_judge, "ordinal").tolist()
            if levels is not None:
                # Enforce the declared bounds without bootstrapping unused outer levels.
                human_levels = [x for x in human_levels if levels[0] <= x <= levels[1]]
        else:
            human_levels = [float(c) for c in range(len(names or []))]
        humans = human_agreement(
            label_set.matrix,
            label_set.annotators,
            kind="nominal" if scale == "pairwise" else scale,
            levels=human_levels,
            rule=combine,
            min_labels=min_labels,
            judge=all_judge,
            ci=ci,
            bootstrap=bootstrap or 1000,
            seed=seed,
        )
    gates: list[GateResult] = []
    if fail_under_kappa is not None:
        kappa = gated.value
        gates.append(
            GateResult(
                name=f"{gate_name} >= {fail_under_kappa!r}",
                threshold=fail_under_kappa,
                value=kappa,
                passed=not math.isnan(kappa) and kappa >= fail_under_kappa - _GATE_TOLERANCE,
            )
        )
    interval_method: Literal["analytic", "bootstrap", "mixed"]
    if not bootstrap:
        interval_method = "mixed" if humans is not None else "analytic"
    else:
        interval_method = "bootstrap" if scale == "binary" else "mixed"
    return JudgeCard(
        judge_checker_version=__version__,
        label_kind=scale,
        judge_id=judge_id,
        labels_file=Path(labels).name,
        verdicts_file=Path(verdicts).name,
        annotator=annotator_text,
        n_items_labelled=label_set.n_items,
        ci_level=ci,
        interval_method=interval_method,
        bootstrap_resamples=bootstrap,
        seed=seed,
        agreement=agreement,
        human_agreement=humans,
        gates=gates,
    )


def _human_labels(
    label_set: LabelSet,
    file_name: str,
    annotator: str | None,
    combine: Literal["majority", "unanimous"],
    min_labels: int,
) -> tuple[NDArray[np.float64], list[str]]:
    """Return one human label per item (``nan`` where there is none) and warnings about it."""
    warnings: list[str] = []
    if annotator is None and len(label_set.annotators) == 1:
        human = label_set.matrix[:, 0]
        unlabelled = int(np.sum(np.isnan(human)))
    elif annotator is not None:
        if annotator not in label_set.annotators:
            raise InputError(
                f"annotator {annotator!r} not found in {file_name}; "
                f"available: {', '.join(label_set.annotators)}"
            )
        human = label_set.matrix[:, label_set.annotators.index(annotator)]
        unlabelled = int(np.sum(np.isnan(human)))
    else:
        consensus = combine_labels(label_set.matrix, rule=combine, min_labels=min_labels)
        human = consensus.labels
        unlabelled = int(np.sum(consensus.n_votes == 0))
        if consensus.n_no_consensus:
            n = consensus.n_no_consensus
            warnings.append(
                f"{n} item where the annotators tied or disagreed was excluded."
                if n == 1
                else f"{n} items where the annotators tied or disagreed were excluded."
            )
        if consensus.n_below_min:
            n = consensus.n_below_min
            warnings.append(
                f"{n} item with fewer than {min_labels} labels was excluded."
                if n == 1
                else f"{n} items with fewer than {min_labels} labels were excluded."
            )
    if unlabelled:
        warnings.append(
            f"{unlabelled} calibration items have no human label and were left out."
            if unlabelled != 1
            else "1 calibration item has no human label and was left out."
        )
    return human, warnings


def correct_pass_rate(
    labels: str | os.PathLike[str],
    verdicts: str | os.PathLike[str],
    test: str | os.PathLike[str] | None = None,
    *,
    scale: Literal["binary", "ordinal", "nominal", "pairwise"] = "binary",
    annotator: str | None = None,
    combine: Literal["majority", "unanimous"] = "majority",
    min_labels: int = 1,
    judge_id: str | None = None,
    ci: float = 0.95,
    bootstrap: int = 0,
    seed: int = 0,
    min_youden: float = 0.2,
) -> CorrectedPassRate:
    """Correct a judge's pass rate on a test set using its errors on human-labelled items.

    ``labels`` and ``verdicts`` are the calibration set: human labels and the judge's verdicts
    on the same items (matched by ``id``). ``test`` holds the judge's verdicts on other items
    (columns ``id`` and ``judge_label``; no human labels needed). The result is the pass rate
    those items would have if the judge made no errors, with an interval that covers both the
    test-set and the calibration-set uncertainty. Leave ``test`` out and the test set is the
    calibration set, so the "corrected" rate is just the human pass rate (the result says so).

    Only binary pass/fail labels are supported; correction for ordinal and pairwise labels is
    planned after v1.0. Several annotators are combined into a consensus as in
    :func:`validate` (``annotator``, ``combine``, ``min_labels``). Items without a human label
    are left out and counted in ``warnings``. See
    :func:`~judge_checker.stats.correction.corrected_pass_rate` for the statistics, the
    ``bootstrap`` option and the ``min_youden`` guard rail, and
    :meth:`~judge_checker.CorrectedPassRate.labels_needed` for how many more labels would
    tighten the interval.

    Raises
    ------
    InputError
        For unreadable files, a calibration set with no human-pass or no human-fail items,
        several judges without ``judge_id``, duplicate test ids, or an unsupported scale.

    References
    ----------
    Lee et al., "How to Correctly Report LLM-as-a-Judge Evaluations", arXiv 2511.21140.

    Examples
    --------
    >>> result = correct_pass_rate(
    ...     "examples/corrected_labels.jsonl",
    ...     "examples/corrected_verdicts.jsonl",
    ...     "examples/corrected_test_verdicts.jsonl",
    ... )
    >>> round(result.raw_pass_rate.value, 3) > round(result.corrected.value, 3)
    True
    """
    if scale != "binary":
        raise InputError(
            f"scale={scale!r}: correction supports only binary pass/fail labels "
            "(ordinal and pairwise correction is planned after v1.0); use scale='binary'"
        )
    combine_labels(np.empty((0, 1)), rule=combine, min_labels=min_labels)  # validate early
    if not 0.0 < ci < 1.0:
        raise InputError(f"ci={ci!r} must be between 0 and 1, for example 0.95")
    label_set = load_labels(labels, kind="binary")
    calibration_judge, verdict_list = _pick_judge(
        load_verdicts(verdicts, kind="binary"), judge_id, Path(verdicts).name
    )
    human, warnings = _human_labels(label_set, Path(labels).name, annotator, combine, min_labels)
    judge = align_verdicts(label_set, verdict_list)
    keep = ~np.isnan(human)
    if not keep.any():
        raise InputError(
            f"no item in {Path(labels).name} has a usable human label; check the label column"
        )
    h, j = human[keep], judge[keep]
    calibration_ids = {i for i, k in zip(label_set.ids, keep, strict=True) if k}
    counts = {
        "tp": int(np.sum((h == 1) & (j == 1))),
        "fn": int(np.sum((h == 1) & (j == 0))),
        "fp": int(np.sum((h == 0) & (j == 1))),
        "tn": int(np.sum((h == 0) & (j == 0))),
    }
    test_pass: int | None = None
    n_test: int | None = None
    if test is not None:
        test_name = Path(test).name
        all_test = load_verdicts(test, kind="binary")
        test_judges = sorted({v.judge_id for v in all_test})
        if judge_id is None and calibration_judge != "judge" and test_judges != ["judge"]:
            # The calibration verdicts name their judge, so the test verdicts must be its own.
            if calibration_judge not in test_judges:
                raise InputError(
                    f"{test_name} has verdicts from {', '.join(test_judges)} but the calibration "
                    f"verdicts are from judge {calibration_judge!r}; the test verdicts must "
                    "come from the same judge (or pass judge_id= to choose one)"
                )
            test_verdicts = [v for v in all_test if v.judge_id == calibration_judge]
        else:
            _, test_verdicts = _pick_judge(all_test, judge_id, test_name)
        first = [v for v in test_verdicts if v.sample_index == 0]
        if not first:
            raise InputError(
                f"{test_name} has no sample_index 0 verdicts to correct; the first run of each "
                "item is used, so give each item a verdict with sample_index 0 (or none)"
            )
        no_first = len({v.item_id for v in test_verdicts} - {v.item_id for v in first})
        if no_first:
            warnings.append(
                f"{no_first} test item has no sample_index 0 verdict and was left out."
                if no_first == 1
                else f"{no_first} test items have no sample_index 0 verdict and were left out."
            )
        n_test = len(first)
        test_pass = sum(1 for v in first if v.label == 1)
        overlap = len({v.item_id for v in first} & calibration_ids)
        if overlap:
            warnings.append(
                f"{overlap} of the {len(first)} test items "
                f"{'is also a calibration item' if overlap == 1 else 'are also calibration items'}"
                "; the interval assumes the two sets are independent, so use separate items."
            )
    result = corrected_pass_rate(
        counts["tp"],
        counts["fn"],
        counts["fp"],
        counts["tn"],
        test_pass,
        n_test,
        level=ci,
        bootstrap=bootstrap,
        seed=seed,
        min_youden=min_youden,
    )
    result.warnings = [*warnings, *result.warnings]
    return result


def check_consistency(
    verdicts: str | os.PathLike[str] | Sequence[Verdict],
    *,
    kind: Literal["binary", "ordinal", "nominal", "pairwise"] = "binary",
    judge_id: str | None = None,
    ci: float = 0.95,
    bootstrap: int = 1000,
    seed: int = 0,
) -> Consistency:
    """Measure how repeatable a judge is from several verdicts per item.

    ``verdicts`` is a list of :class:`Verdict` (for example ``run_judge(...).verdicts``) or the
    path of a verdicts file with a ``sample_index`` column. Returns the flip rate and Fleiss'
    kappa across runs with intervals (see :func:`judge_checker.stats.consistency.consistency`).

    Raises
    ------
    InputError
        For a ``ci`` outside (0, 1), a file with several judges and no ``judge_id``, or too
        few runs or items.

    Examples
    --------
    >>> from judge_checker import Verdict
    >>> v = [Verdict(item_id=i, label=l, sample_index=s, judge_id="j")
    ...      for i, ls in {"a": [1, 1], "b": [1, 0], "c": [0, 0]}.items()
    ...      for s, l in enumerate(ls)]
    >>> check_consistency(v, bootstrap=0).flip_rate.value
    0.3333333333333333
    """
    if not 0.0 < ci < 1.0:
        raise InputError(f"ci={ci!r} must be between 0 and 1, for example ci=0.95")
    if isinstance(verdicts, str | os.PathLike):
        name = Path(verdicts).name
        loaded = load_verdicts(verdicts, kind=kind)
        judge_id, chosen = _pick_judge(loaded, judge_id, name)
    else:
        chosen = [
            v.model_copy(
                update={
                    "label": parse_label(
                        kind, v.label, where=f"item {v.item_id!r} (sample {v.sample_index})"
                    )
                }
            )
            for v in verdicts
        ]
    return consistency(chosen, level=ci, bootstrap=bootstrap, seed=seed, judge_id=judge_id)


def _calls(judge: Judge, before: int | None, result_calls: int) -> int:
    after = getattr(judge, "calls_made", None)
    if isinstance(after, int) and not isinstance(after, bool) and before is not None:
        return after - before
    return result_calls


def _live_scale(
    judge: Judge,
    scale: Literal["binary", "ordinal", "nominal", "pairwise"] | None,
    *,
    ci: float,
    runs: int,
    fail_over_flip_rate: float | None,
    test: str | os.PathLike[str] | None,
    target_half_width: float,
) -> Literal["binary", "ordinal", "nominal", "pairwise"]:
    """Check the arguments of a live run before any call and return the scale to use."""
    if not 0.0 < ci < 1.0:
        raise InputError(f"ci={ci!r} must be between 0 and 1, for example ci=0.95")
    judge_kind = getattr(judge, "kind", None)
    if scale is None:
        scale = (
            judge_kind if judge_kind in ("binary", "ordinal", "nominal", "pairwise") else "binary"
        )
    elif judge_kind is not None and judge_kind != scale:
        raise InputError(
            f"the judge {judge.id!r} gives {judge_kind} labels but scale={scale!r}; "
            f"use scale={judge_kind!r} or change the judge's kind"
        )
    if test is not None and scale != "binary":
        raise InputError(
            f"scale={scale!r}: the corrected pass rate supports only binary pass/fail labels; "
            "leave out the test set or use scale='binary'"
        )
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
        raise InputError(f"runs={runs!r} must be a whole number of at least 1")
    if fail_over_flip_rate is not None:
        if runs < 2:
            raise InputError(
                "fail_over_flip_rate needs runs of 2 or more: the flip rate compares runs"
            )
        if not 0.0 <= fail_over_flip_rate <= 1.0:
            raise InputError(
                f"fail_over_flip_rate={fail_over_flip_rate!r} must be a share from 0 to 1"
            )
    if not 0.0 < target_half_width < 1.0:
        raise InputError(
            f"target_half_width={target_half_width!r} must be between 0 and 1, for example 0.05"
        )
    return scale


def _load_live_labels(
    labels: str | os.PathLike[str], scale: Literal["binary", "ordinal", "nominal", "pairwise"]
) -> LabelSet:
    """Load the labels file for a live run; it must carry item text for the judge."""
    label_set = load_labels(labels, kind=scale)
    if not label_set.items:
        raise InputError(
            f"{Path(labels).name} has no item text for the judge to read; it needs an 'output' "
            "column (and usually 'input'), one row per item"
        )
    return label_set


def _live_run(
    labels: str | os.PathLike[str],
    label_set: LabelSet,
    judge: Judge,
    test_items: list[Item] | None,
    *,
    runs: int,
    scale: Literal["binary", "ordinal", "nominal", "pairwise"],
    annotator: str | None,
    combine: Literal["majority", "unanimous"],
    min_labels: int,
    ci: float,
    bootstrap: int | None,
    seed: int,
    min_youden: float,
    target_half_width: float,
    max_calls: int | None,
    cache: VerdictCache | None | Literal["default"],
    fail_under_kappa: float | None,
    fail_over_flip_rate: float | None,
    out_verdicts: str | os.PathLike[str] | None,
) -> tuple[JudgeCard, RunResult, int]:
    """Run the judge on the labelled (and test) items; return the card, that run, its calls."""
    before = getattr(judge, "calls_made", None)
    calibration = run_judge(
        judge, label_set.items, runs=runs, kind=scale, cache=cache, max_calls=max_calls
    )
    spent = _calls(judge, before if isinstance(before, int) else None, calibration.n_calls)
    test_run = None
    if test_items is not None:
        remaining = None if max_calls is None else max(max_calls - spent, 0)
        try:
            test_run = run_judge(
                judge, test_items, runs=1, kind=scale, cache=cache, max_calls=remaining
            )
        except _Stopped as stop:  # name the cap the caller set, and count both runs
            raise stop.after(spent, len(calibration.verdicts), max_calls) from None

    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(out_verdicts) if out_verdicts is not None else Path(scratch)
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise InputError(f"cannot write verdicts to {folder}: {error}") from error
        calibration_path = folder / "calibration_verdicts.jsonl"
        save_verdicts(calibration.verdicts, calibration_path)
        card = validate(
            labels,
            calibration_path,
            scale=scale,
            annotator=annotator,
            combine=combine,
            min_labels=min_labels,
            judge_id=judge.id,
            ci=ci,
            bootstrap=bootstrap,
            seed=seed,
            fail_under_kappa=fail_under_kappa,
        )
        if test_run is not None:
            test_path = folder / "test_verdicts.jsonl"
            save_verdicts(test_run.verdicts, test_path)
            corrected = correct_pass_rate(
                labels,
                calibration_path,
                test_path,
                annotator=annotator,
                combine=combine,
                min_labels=min_labels,
                judge_id=judge.id,
                ci=ci,
                bootstrap=bootstrap or 0,
                seed=seed,
                min_youden=min_youden,
            )
            card.corrected_pass_rate = corrected
            card.label_budget = corrected.labels_needed(target_half_width)
    if runs > 1:
        card.consistency = check_consistency(
            calibration.verdicts, kind=scale, ci=ci, bootstrap=bootstrap or 1000, seed=seed
        )
        if fail_over_flip_rate is not None:
            flip = card.consistency.flip_rate.value
            card.gates.append(
                GateResult(
                    name=f"flip_rate <= {fail_over_flip_rate!r}",
                    threshold=fail_over_flip_rate,
                    value=flip,
                    passed=not math.isnan(flip) and flip <= fail_over_flip_rate + _GATE_TOLERANCE,
                )
            )
    if isinstance(judge, LLMJudge):
        settings: dict[str, Any] = {
            "model": judge.model,
            "temperature": judge.temperature,
            "seed": judge.seed,
        }
        card.judge_settings = settings
    card.verdicts_file = f"live run of {judge.id}"
    return card, calibration, spent


def estimate(
    labels: str | os.PathLike[str],
    judge: Judge,
    test: str | os.PathLike[str] | None = None,
    *,
    runs: int = 1,
    scale: Literal["binary", "ordinal", "nominal", "pairwise"] | None = None,
    annotator: str | None = None,
    combine: Literal["majority", "unanimous"] = "majority",
    min_labels: int = 1,
    ci: float = 0.95,
    bootstrap: int | None = None,
    seed: int = 0,
    min_youden: float = 0.2,
    target_half_width: float = 0.05,
    max_calls: int | None = None,
    cache: VerdictCache | None | Literal["default"] = "default",
    fail_under_kappa: float | None = None,
    fail_over_flip_rate: float | None = None,
    out_verdicts: str | os.PathLike[str] | None = None,
) -> JudgeCard:
    """Run ``judge`` on the labelled items (and ``test`` items) and return one judge card.

    ``scale`` defaults to the judge's ``kind``; a different ``scale`` is an error, raised before
    any call. The judge scores every item in ``labels`` (which needs an ``output`` column)
    ``runs`` times; run 0 is compared with the human labels exactly as :func:`validate` does.
    With ``test`` (a file of items with ``id`` and ``output``, no labels) the judge also scores
    those once and the card gains the corrected pass rate and the label budget for
    ``target_half_width`` (binary labels only), computed as :func:`correct_pass_rate` does. With
    ``runs`` of 2 or more the card gains the consistency section, and ``fail_over_flip_rate``
    adds a gate on the flip rate.

    ``max_calls`` caps the judge calls across both sets together (cached verdicts are
    free); ``cache`` is as for :func:`~judge_checker.run_judge`. ``out_verdicts`` names a
    folder to keep the verdicts in (``calibration_verdicts.jsonl``, ``test_verdicts.jsonl``)
    so they can be reused with ``validate`` and ``correct_pass_rate``.

    Raises
    ------
    InputError
        For problems with the files or arguments.
    JudgeError
        If the judge fails on an item or the call cap is reached.

    Examples
    --------
    >>> from judge_checker import CallableJudge
    >>> judge = CallableJudge(lambda item: "pass", id="always-pass")
    >>> card = estimate("examples/corrected_labels.jsonl", judge, cache=None)
    >>> card.agreement.percent_agreement.value > 0.5
    True
    """
    scale = _live_scale(
        judge,
        scale,
        ci=ci,
        runs=runs,
        fail_over_flip_rate=fail_over_flip_rate,
        test=test,
        target_half_width=target_half_width,
    )
    label_set = _load_live_labels(labels, scale)
    test_items = load_items(test) if test is not None else None
    card, _, _ = _live_run(
        labels,
        label_set,
        judge,
        test_items,
        runs=runs,
        scale=scale,
        annotator=annotator,
        combine=combine,
        min_labels=min_labels,
        ci=ci,
        bootstrap=bootstrap,
        seed=seed,
        min_youden=min_youden,
        target_half_width=target_half_width,
        max_calls=max_calls,
        cache=cache,
        fail_under_kappa=fail_under_kappa,
        fail_over_flip_rate=fail_over_flip_rate,
        out_verdicts=out_verdicts,
    )
    return card


_BUILT_IN_PROBES = ("position", "length", "self-preference")


def _resolve_probes(
    probes: Sequence[str | Probe] | None,
    *,
    scale: str,
    items: list[Item],
    pad: float,
    generator_field: str,
    judge_family: str | None,
) -> list[Probe]:
    """Turn names into built-in probes (with the options), and check the list."""
    if probes is None:
        names: list[str | Probe] = ["position"] if scale == "pairwise" else []
        names.append("length")
        if scale in ("binary", "ordinal") and any(
            item.metadata.get(generator_field) is not None for item in items
        ):
            names.append("self-preference")
    else:
        names = list(probes)
        if not names:
            raise InputError(
                "give at least one probe: position, length or self-preference (or leave "
                "probes out to run every probe that applies)"
            )
    resolved: list[Probe] = []
    for entry in names:
        if isinstance(entry, str):
            if entry == "position":
                resolved.append(PositionProbe())
            elif entry == "length":
                resolved.append(LengthProbe(pad=pad))
            elif entry == "self-preference":
                resolved.append(
                    SelfPreferenceProbe(field=generator_field, judge_family=judge_family)
                )
            else:
                raise InputError(
                    f"unknown probe {entry!r}; use {', '.join(_BUILT_IN_PROBES)} or a Probe object"
                )
        elif isinstance(entry, Probe) and isinstance(getattr(entry, "name", None), str):
            resolved.append(entry)
        else:
            raise InputError(
                f"{entry!r} is not a probe: give a name ({', '.join(_BUILT_IN_PROBES)}) or an "
                "object with name, check, perturb and measure (the Probe protocol)"
            )
    seen: set[str] = set()
    for p in resolved:
        if p.name in seen:
            raise InputError(f"the probe {p.name!r} is listed twice; give each probe once")
        seen.add(p.name)
    return resolved


def probe(
    labels: str | os.PathLike[str],
    judge: Judge,
    *,
    probes: Sequence[str | Probe] | None = None,
    pad: float = 0.25,
    generator_field: str = "generator",
    judge_family: str | None = None,
    runs: int = 1,
    scale: Literal["binary", "ordinal", "nominal", "pairwise"] | None = None,
    annotator: str | None = None,
    combine: Literal["majority", "unanimous"] = "majority",
    min_labels: int = 1,
    ci: float = 0.95,
    bootstrap: int | None = None,
    seed: int = 0,
    max_calls: int | None = None,
    cache: VerdictCache | None | Literal["default"] = "default",
    fail_under_kappa: float | None = None,
    fail_over_bias: float | None = None,
    on_plan: Callable[[str, int, int], None] | None = None,
) -> JudgeCard:
    """Run bias probes on a judge and return the judge card with a ``probes`` section.

    The judge first scores every item in ``labels`` (``runs`` times), giving the card exactly
    as :func:`estimate` does without a test set. Each probe then perturbs the items (seeded),
    the judge scores the perturbed copies through the same cache and call cap, and the probe
    compares the verdicts. ``probes`` takes names (``position``, ``length``,
    ``self-preference``, built with ``pad``, ``generator_field`` and ``judge_family``) or
    :class:`~judge_checker.probes.Probe` objects. Left out, it runs position (pairwise judges),
    length, and self-preference when an item has the ``generator_field``. With ``runs`` of 2
    or more the card's consistency section gives the noise floor. ``fail_over_bias`` adds a
    gate per probe on the absolute headline. ``on_plan(what, total, cached)`` is called for the
    labelled items and each probe that calls the judge, before the first call. Bootstrap-based
    probe intervals use ``bootstrap`` resamples (1000 when ``None``; 0 for none).

    Raises
    ------
    InputError
        For problems with the files, the arguments or the probes, before any judge call.
    JudgeError
        If the judge fails on an item or the call cap is reached (the message names the cap).

    Examples
    --------
    >>> from judge_checker import CallableJudge
    >>> judge = CallableJudge(lambda item: "pass" if len(item.output) > 30 else "fail", id="len")
    >>> card = probe("examples/corrected_labels.jsonl", judge, probes=["length"], cache=None)
    >>> card.probes[0].direction.startswith("more passes when padded")
    True
    """
    scale = _live_scale(
        judge,
        scale,
        ci=ci,
        runs=runs,
        fail_over_flip_rate=None,
        test=None,
        target_half_width=0.05,
    )
    if fail_over_bias is not None and (
        isinstance(fail_over_bias, bool)
        or not isinstance(fail_over_bias, int | float)
        or fail_over_bias < 0
    ):
        raise InputError(f"fail_over_bias={fail_over_bias!r} must be a number of 0 or more")
    if not _is_int(seed) or seed < 0:
        raise InputError(f"seed={seed!r} is not valid; use a whole number of 0 or more")
    if not isinstance(generator_field, str) or not generator_field.strip():
        raise InputError(
            f"generator_field={generator_field!r} must name the column with each answer's "
            "model, such as generator"
        )
    label_set = _load_live_labels(labels, scale)
    items = list(label_set.items)
    resolved = _resolve_probes(
        probes,
        scale=scale,
        items=items,
        pad=pad,
        generator_field=generator_field,
        judge_family=judge_family,
    )
    model = getattr(judge, "model", None)
    model = model if isinstance(model, str) else None
    setup = ProbeSetup(judge_id=judge.id, kind=scale, items=items, model=model)
    for p in resolved:
        p.check(setup)
    # Seed each probe by its name, so it changes the items the same way alone or with others
    # (and a probe run on its own reuses the verdicts cached by a fuller run).
    perturbed = [
        list(p.perturb(items, np.random.default_rng([seed, zlib.crc32(p.name.encode())])))
        for p in resolved
    ]
    if on_plan is not None:
        on_plan("labelled items", *plan_calls(judge, items, runs=runs, cache=cache))
        for p, changed in zip(resolved, perturbed, strict=True):
            if changed:
                on_plan(f"{p.name} probe", *plan_calls(judge, changed, runs=1, cache=cache))

    card, calibration, spent = _live_run(
        labels,
        label_set,
        judge,
        None,
        runs=runs,
        scale=scale,
        annotator=annotator,
        combine=combine,
        min_labels=min_labels,
        ci=ci,
        bootstrap=bootstrap,
        seed=seed,
        min_youden=0.2,
        target_half_width=0.05,
        max_calls=max_calls,
        cache=cache,
        fail_under_kappa=fail_under_kappa,
        fail_over_flip_rate=None,
        out_verdicts=None,
    )
    saved = len(calibration.verdicts)
    baseline: dict[str, int | str] = {
        v.item_id: v.label  # type: ignore[misc]
        for v in calibration.verdicts
        if v.sample_index == 0
    }
    human_by_label_id, _ = _human_labels(
        label_set, Path(labels).name, annotator, combine, min_labels
    )
    row = {item_id: n for n, item_id in enumerate(label_set.ids)}
    ids = [item.id for item in items]
    human = np.array([human_by_label_id[row[i]] for i in ids], dtype=np.float64)
    results: list[ProbeResult] = []
    for p, changed in zip(resolved, perturbed, strict=True):
        labels_after: dict[str, int | str] = {}
        if changed:
            remaining = None if max_calls is None else max(max_calls - spent, 0)
            before = getattr(judge, "calls_made", None)
            try:
                run = run_judge(
                    judge, changed, runs=1, kind=scale, cache=cache, max_calls=remaining
                )
            except _Stopped as stop:  # name the cap the caller set, and count every run
                raise stop.after(spent, saved, max_calls) from None
            except JudgeError as error:  # say which probe's changed copy it was
                raise JudgeError(f"{p.name} probe (on a perturbed copy): {error}") from error
            spent += _calls(judge, before if isinstance(before, int) else None, run.n_calls)
            saved += len(run.verdicts)
            labels_after = {v.item_id: v.label for v in run.verdicts}  # type: ignore[misc]
        context = ProbeContext(
            kind=scale,
            ids=ids,
            items=items,
            human=human,
            baseline=baseline,
            perturbed_items={item.id: item for item in changed},
            perturbed=labels_after,
            ci=ci,
            bootstrap=1000 if bootstrap is None else bootstrap,
            seed=seed,
            model=model,
        )
        results.append(p.measure(context))
    card.probes = results
    if fail_over_bias is not None:
        card.gates.extend(probe_gates(results, float(fail_over_bias)))
    return card


def _resolve_comparison_verdicts(
    verdicts_a: str | os.PathLike[str],
    verdicts_b: str | os.PathLike[str] | None,
    judge_a: str | None,
    judge_b: str | None,
    scale: str,
) -> tuple[str, str, list[Verdict], list[Verdict], str, str]:
    """Load and select verdicts for Judge A and Judge B from one or two files."""
    path_a = Path(verdicts_a)
    file_a = path_a.name
    all_a = load_verdicts(verdicts_a, kind=scale)
    if verdicts_b is None:
        judges = sorted({v.judge_id for v in all_a})
        if len(judges) < 2:
            raise InputError(
                f"{file_a} has verdicts from only one judge ({judges[0]}); give verdicts_b= "
                "(command line: --verdicts-a and --verdicts-b) or a file with two judges in "
                "judge_id"
            )
        if judge_a is None and judge_b is None:
            if len(judges) > 2:
                raise InputError(
                    f"{file_a} has verdicts from {len(judges)} judges ({', '.join(judges)}); "
                    "choose two with judge_a= and judge_b= (command line: --judge-a and --judge-b)"
                )
            judge_a, judge_b = judges[0], judges[1]
        elif judge_a is None or judge_b is None:
            raise InputError(
                f"choose both judge_a and judge_b from {file_a} (available: {', '.join(judges)})"
            )
        if judge_a == judge_b:
            raise InputError(
                f"judge_a and judge_b must be different judges, got {judge_a!r} for both"
            )
        id_a, list_a = _pick_judge(all_a, judge_a, file_a)
        id_b, list_b = _pick_judge(all_a, judge_b, file_a)
        return id_a, id_b, list_a, list_b, file_a, file_a

    path_b = Path(verdicts_b)
    file_b = path_b.name
    all_b = load_verdicts(verdicts_b, kind=scale)
    id_a, list_a = _pick_judge(all_a, judge_a, file_a)
    id_b, list_b = _pick_judge(all_b, judge_b, file_b)
    if judge_a is None and judge_b is None and id_a == id_b == "judge":
        if path_a.stem != path_b.stem:
            id_a, id_b = path_a.stem, path_b.stem
        else:
            id_a, id_b = "judge_a", "judge_b"
    return id_a, id_b, list_a, list_b, file_a, file_b


def compare_judges(
    labels: str | os.PathLike[str],
    verdicts_a: str | os.PathLike[str],
    verdicts_b: str | os.PathLike[str] | None = None,
    *,
    judge_a: str | None = None,
    judge_b: str | None = None,
    scale: Literal["binary", "ordinal", "nominal", "pairwise"] = "binary",
    levels: tuple[int, int] | None = None,
    annotator: str | None = None,
    combine: Literal["majority", "unanimous"] = "majority",
    min_labels: int = 1,
    ci: float = 0.95,
    bootstrap: int = 1000,
    seed: int = 0,
    fail_under_delta_kappa: float | None = None,
) -> ComparisonCard:
    """Compare two judges evaluated on the same human-labelled items.

    Every difference is Judge B minus Judge A (positive means Judge B is higher). Pass either
    two verdict files (``verdicts_a`` and ``verdicts_b``) or one verdicts file with a
    ``judge_id`` column containing both judges (leave ``verdicts_b=None``). No LLM calls are
    made.

    Parameters
    ----------
    labels
        Human labels file (JSONL or CSV; see :func:`~judge_checker.load_labels`).
    verdicts_a, verdicts_b
        Verdict files for Judge A and Judge B, or leave ``verdicts_b=None`` when
        ``verdicts_a`` holds both judges in its ``judge_id`` column.
    judge_a, judge_b
        Judge ids to select (or display names when a verdicts file has no ``judge_id`` column).
    scale
        ``"binary"`` (default), ``"ordinal"``, ``"nominal"`` or ``"pairwise"``.
    levels
        Ordinal only: ``(min, max)`` whole numbers. Default: inferred jointly from labels and
        both judges.
    annotator, combine, min_labels
        Multi-annotator handling, identical to :func:`validate`.
    ci, bootstrap, seed
        Confidence level, paired item-level bootstrap resamples for kappa (and alpha)
        differences (default 1000; 0 omits those intervals), and random seed.
    fail_under_delta_kappa
        If given, add a gate that passes when ``delta_kappa >= fail_under_delta_kappa``
        (quadratic weighted kappa difference for ordinal scales, Cohen's kappa difference
        otherwise). Useful as a regression gate when comparing candidate Judge B against
        baseline Judge A.

    Raises
    ------
    InputError
        For invalid files, missing/mismatched items, ambiguous judge ids, or invalid options.

    Examples
    --------
    >>> card = compare_judges(
    ...     "examples/labels.jsonl", "examples/verdicts.jsonl", "examples/verdicts.jsonl",
    ...     bootstrap=0,
    ... )
    >>> card.comparison.paired_correctness.n_discordant, card.gates_passed
    (0, True)
    """
    combine_labels(np.empty((0, 1)), rule=combine, min_labels=min_labels)
    if fail_under_delta_kappa is not None and not (-2.0 <= fail_under_delta_kappa <= 2.0):
        raise InputError(
            f"fail_under_delta_kappa={fail_under_delta_kappa!r} is not a kappa difference; "
            "use a number from -2 to 2"
        )
    if scale not in ("binary", "ordinal", "nominal", "pairwise"):
        raise InputError(f"unknown scale {scale!r}; use binary, ordinal, nominal or pairwise")
    if levels is not None:
        if scale != "ordinal":
            raise InputError(f"levels only applies to scale='ordinal', not {scale!r}")
        if len(levels) != 2 or not all(_is_int(x) for x in levels) or not levels[0] < levels[1]:
            raise InputError(
                f"levels={levels!r} must be two whole numbers (min, max) with min < max"
            )

    label_set = load_labels(labels, kind=scale)
    id_a, id_b, list_a, list_b, file_a, file_b = _resolve_comparison_verdicts(
        verdicts_a, verdicts_b, judge_a, judge_b, scale
    )

    many = len(label_set.annotators) > 1
    if annotator is None and not many:
        column = 0
    elif annotator is None:
        column = -1
    elif annotator in label_set.annotators:
        column = label_set.annotators.index(annotator)
    else:
        raise InputError(
            f"annotator {annotator!r} not found in {Path(labels).name}; "
            f"available: {', '.join(label_set.annotators)}"
        )

    vec_a = align_verdicts(label_set, list_a)
    vec_b = align_verdicts(label_set, list_b)

    unified_names: list[str] | None = None
    if scale in ("nominal", "pairwise"):
        unified_names = category_names(label_set, [*list_a, *list_b])
        if scale == "nominal":
            # Remap both judges onto one shared category code table so judge-only categories
            # from Judge A and Judge B never collide on the same integer code.
            code_map = {name: float(i) for i, name in enumerate(unified_names)}
            remap_a = np.array(
                [code_map[c] for c in category_names(label_set, list_a)], dtype=np.float64
            )
            remap_b = np.array(
                [code_map[c] for c in category_names(label_set, list_b)], dtype=np.float64
            )
            vec_a = remap_a[vec_a.astype(np.intp)]
            vec_b = remap_b[vec_b.astype(np.intp)]

    ids = label_set.ids
    tie_warnings: list[str] = []
    if column >= 0:
        human = label_set.matrix[:, column]
        annotator_text = label_set.annotators[column]
    else:
        consensus = combine_labels(label_set.matrix, rule=combine, min_labels=min_labels)
        human = consensus.labels
        if np.isnan(human).all():
            if consensus.n_below_min:
                advice = "lower the minimum number of labels (--min-labels)"
            elif combine == "unanimous":
                advice = "use the majority rule instead of unanimous (--combine majority)"
            else:
                advice = "the annotators disagree on every labelled item, so check the labels"
            raise InputError(
                f"no item has a consensus label ({consensus.n_no_consensus} tied or "
                f"disagreeing, {consensus.n_below_min} with fewer than {min_labels} labels, "
                f"{consensus.n_unlabelled} unlabelled); {advice}"
            )
        dropped = (consensus.n_votes > 0) & np.isnan(human)
        keep = ~dropped
        human, vec_a, vec_b = human[keep], vec_a[keep], vec_b[keep]
        ids = [i for i, k in zip(label_set.ids, keep, strict=True) if k]
        annotator_text = (
            f"consensus ({combine} of {len(label_set.annotators)} annotators: "
            f"{', '.join(label_set.annotators)})"
        )
        if consensus.n_no_consensus:
            n = consensus.n_no_consensus
            tie_warnings.append(
                f"{n} item where the annotators tied or disagreed was excluded."
                if n == 1
                else f"{n} items where the annotators tied or disagreed were excluded."
            )
        if consensus.n_below_min:
            n = consensus.n_below_min
            tie_warnings.append(
                f"{n} item with fewer than {min_labels} labels was excluded."
                if n == 1
                else f"{n} items with fewer than {min_labels} labels were excluded."
            )

    result: PairedBinaryComparison | PairedCategoricalComparison
    if scale == "binary":
        result = compare_binary(human, vec_a, vec_b, ci=ci, bootstrap=bootstrap, seed=seed)
        gated, gate_name = result.cohen_kappa.difference, "delta_cohen_kappa"
    else:
        if scale == "ordinal":
            scale_levels = None if levels is None else list(range(levels[0], levels[1] + 1))
            names = None
        else:
            assert unified_names is not None
            names = unified_names
            scale_levels = list(range(len(names)))
        result = compare_categorical(
            human,
            vec_a,
            vec_b,
            scale="ordinal" if scale == "ordinal" else "nominal",
            levels=scale_levels,
            names=names,
            ids=ids,
            ci=ci,
            bootstrap=bootstrap,
            seed=seed,
        )
        if names is not None:
            judge_only = names[len(label_set.categories) :]
            if judge_only:
                shown = ", ".join(repr(c) for c in judge_only[:5])
                more = f" and {len(judge_only) - 5} more" if len(judge_only) > 5 else ""
                result.warnings.append(
                    f"At least one judge used categories no human used: {shown}{more}. If these "
                    "are spelling or formatting differences (for example '1.0' and '1', or "
                    "capital letters), make the labels match."
                )
        if scale == "ordinal" and result.weighted_kappa is not None:
            gated, gate_name = result.weighted_kappa.difference, "delta_weighted_kappa"
        else:
            gated, gate_name = result.cohen_kappa.difference, "delta_cohen_kappa"

    result.warnings.extend(tie_warnings)
    if not many and (combine != "majority" or min_labels != 1):
        result.warnings.append(
            "combine and min_labels have no effect: the labels file has one annotator."
        )

    gates: list[GateResult] = []
    if fail_under_delta_kappa is not None:
        val = gated.value
        gates.append(
            GateResult(
                name=f"{gate_name} >= {fail_under_delta_kappa!r}",
                threshold=fail_under_delta_kappa,
                value=val,
                passed=not math.isnan(val) and val >= fail_under_delta_kappa - _GATE_TOLERANCE,
            )
        )

    return ComparisonCard(
        judge_checker_version=__version__,
        label_kind=scale,
        judge_a_id=id_a,
        judge_b_id=id_b,
        labels_file=Path(labels).name,
        verdicts_a_file=file_a,
        verdicts_b_file=file_b,
        annotator=annotator_text,
        n_items_labelled=label_set.n_items,
        ci_level=ci,
        bootstrap_resamples=bootstrap,
        seed=seed,
        comparison=result,
        gates=gates,
    )
