"""The high-level Python API."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Literal

from judge_checker._version import __version__
from judge_checker.card import GateResult, JudgeCard
from judge_checker.errors import InputError
from judge_checker.io import align_verdicts, category_names, load_labels, load_verdicts
from judge_checker.stats.agreement import BinaryAgreement, binary_agreement
from judge_checker.stats.categorical import CategoricalAgreement, categorical_agreement

_GATE_TOLERANCE = 1e-9


def validate(
    labels: str | os.PathLike[str],
    verdicts: str | os.PathLike[str],
    *,
    scale: Literal["binary", "ordinal", "nominal"] = "binary",
    levels: tuple[int, int] | None = None,
    annotator: str | None = None,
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
        ``"binary"`` (pass/fail, default), ``"ordinal"`` (whole-number scores such as 1 to 5)
        or ``"nominal"`` (unordered categories).
    levels
        Ordinal only: the scale as ``(min, max)``. Default: the whole numbers from the smallest
        to the largest score seen in the labels and verdicts.
    annotator
        Which annotator's labels to compare with. Required when the labels file has several
        annotators (combining them by majority vote comes in a later release).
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
    if fail_under_kappa is not None and not (-1.0 <= fail_under_kappa <= 1.0):
        raise InputError(
            f"fail_under_kappa={fail_under_kappa!r} is not a kappa value; use a number from -1 to 1"
        )
    if scale not in ("binary", "ordinal", "nominal"):
        raise InputError(f"unknown scale {scale!r}; use binary, ordinal or nominal")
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

    if annotator is None:
        if len(label_set.annotators) > 1:
            raise InputError(
                f"{Path(labels).name} has {len(label_set.annotators)} annotators "
                f"({', '.join(label_set.annotators)}); choose one with annotator= "
                "(command line: --annotator)"
            )
        column = 0
    elif annotator in label_set.annotators:
        column = label_set.annotators.index(annotator)
    else:
        raise InputError(
            f"annotator {annotator!r} not found in {Path(labels).name}; "
            f"available: {', '.join(label_set.annotators)}"
        )

    judge = align_verdicts(label_set, verdict_list)
    human = label_set.matrix[:, column]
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
            scale=scale,
            levels=scale_levels,
            names=names,
            ids=label_set.ids,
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
    return JudgeCard(
        judge_checker_version=__version__,
        label_kind=scale,
        judge_id=judge_id,
        labels_file=Path(labels).name,
        verdicts_file=Path(verdicts).name,
        annotator=label_set.annotators[column],
        n_items_labelled=label_set.n_items,
        ci_level=ci,
        interval_method=(
            "analytic" if not bootstrap else "bootstrap" if scale == "binary" else "mixed"
        ),
        bootstrap_resamples=bootstrap,
        seed=seed,
        agreement=agreement,
        gates=gates,
    )


__all__ = ["validate"]
