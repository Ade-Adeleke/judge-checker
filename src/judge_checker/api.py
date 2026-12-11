"""The high-level Python API."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Literal

import numpy as np

from judge_checker._version import __version__
from judge_checker.card import GateResult, JudgeCard
from judge_checker.errors import InputError
from judge_checker.io import align_verdicts, category_names, load_labels, load_verdicts
from judge_checker.stats.agreement import BinaryAgreement, binary_agreement
from judge_checker.stats.categorical import (
    CategoricalAgreement,
    categorical_agreement,
    infer_levels,
)
from judge_checker.stats.humans import combine_labels, human_agreement

_GATE_TOLERANCE = 1e-9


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
    judges = sorted({v.judge_id for v in all_verdicts})
    if judge_id is None:
        if len(judges) > 1:
            raise InputError(
                f"{Path(verdicts).name} has verdicts from several judges ({', '.join(judges)}); "
                "choose one with judge_id= (command line: --judge-id)"
            )
        judge_id = judges[0]
        verdict_list = all_verdicts
    elif judge_id in judges:
        verdict_list = [v for v in all_verdicts if v.judge_id == judge_id]
    elif judges == ["judge"]:  # no judge_id column: the argument just names the judge
        verdict_list = all_verdicts
    else:
        raise InputError(
            f"judge {judge_id!r} not found in {Path(verdicts).name}; available: {', '.join(judges)}"
        )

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
            human_levels = infer_levels(label_set.matrix.ravel(), judge, "ordinal").tolist()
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


__all__ = ["validate"]
