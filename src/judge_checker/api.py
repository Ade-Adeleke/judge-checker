"""The high-level Python API."""

from __future__ import annotations

import math
import os
from pathlib import Path

from judge_checker._version import __version__
from judge_checker.card import GateResult, JudgeCard
from judge_checker.errors import InputError
from judge_checker.io import align_verdicts, load_labels, load_verdicts
from judge_checker.stats.agreement import binary_agreement

_GATE_TOLERANCE = 1e-9


def validate(
    labels: str | os.PathLike[str],
    verdicts: str | os.PathLike[str],
    *,
    annotator: str | None = None,
    judge_id: str | None = None,
    ci: float = 0.95,
    bootstrap: int = 0,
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
    annotator
        Which annotator's labels to compare with. Required when the labels file has several
        annotators (combining them by majority vote comes in a later release).
    judge_id
        Name for the judge; defaults to the verdicts' ``judge_id`` column, else ``"judge"``.
    ci, bootstrap, seed
        Confidence level, number of bootstrap resamples (0 for analytic intervals) and seed;
        see :func:`~judge_checker.binary_agreement`.
    fail_under_kappa
        If given, add a gate that passes when Cohen's kappa is at least this value (a kappa
        that cannot be computed fails the gate). The comparison allows 1e-9 of rounding error.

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
    label_set = load_labels(labels)
    verdict_list = load_verdicts(verdicts, judge_id=judge_id or "judge")
    if judge_id is None:
        judges = sorted({v.judge_id for v in verdict_list})
        if len(judges) > 1:
            raise InputError(
                f"{Path(verdicts).name} names several judges ({', '.join(judges)}); validate one "
                "judge at a time, or pass judge_id= to treat them all as one"
            )
        judge_id = judges[0]

    if annotator is None:
        if len(label_set.annotators) > 1:
            raise InputError(
                f"{Path(labels).name} has {len(label_set.annotators)} annotators "
                f"({', '.join(label_set.annotators)}); pass annotator= to choose one"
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
    agreement = binary_agreement(
        label_set.matrix[:, column], judge, ci=ci, bootstrap=bootstrap, seed=seed
    )
    gates: list[GateResult] = []
    if fail_under_kappa is not None:
        kappa = agreement.cohen_kappa.value
        gates.append(
            GateResult(
                name=f"cohen_kappa >= {fail_under_kappa:g}",
                threshold=fail_under_kappa,
                value=kappa,
                passed=not math.isnan(kappa) and kappa >= fail_under_kappa - _GATE_TOLERANCE,
            )
        )
    return JudgeCard(
        judge_checker_version=__version__,
        judge_id=judge_id,
        labels_file=Path(labels).name,
        verdicts_file=Path(verdicts).name,
        annotator=label_set.annotators[column],
        n_items_labelled=label_set.n_items,
        ci_level=ci,
        interval_method="bootstrap" if bootstrap else "analytic",
        bootstrap_resamples=bootstrap,
        seed=seed,
        agreement=agreement,
        gates=gates,
    )


__all__ = ["validate"]
