"""Render a judge card as Markdown."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from judge_checker.models import Estimate
from judge_checker.stats.agreement import BinaryAgreement
from judge_checker.stats.categorical import CategoricalAgreement

if TYPE_CHECKING:
    from judge_checker.card import JudgeCard

_MAX_MATRIX_CATEGORIES = 12


def _text(value: str) -> str:
    """Make user-supplied text safe inside a Markdown line or table cell."""
    return " ".join(value.split()).replace("|", "\\|")


def _number(value: float) -> str:
    return "undefined" if math.isnan(value) else f"{value:.3f}"


def _interval(est: Estimate) -> str:
    if math.isnan(est.ci_low) or math.isnan(est.ci_high):
        return "undefined"
    return f"{est.ci_low:.3f} to {est.ci_high:.3f}"


def _binary_parts(
    a: BinaryAgreement,
) -> tuple[int, int, list[tuple[str, Estimate]], list[str]]:
    cm = a.confusion
    rows = [
        ("Percent agreement (not chance-corrected)", a.percent_agreement),
        ("Cohen's kappa", a.cohen_kappa),
        ("Sensitivity", a.sensitivity),
        ("Specificity", a.specificity),
        ("False-pass rate", a.false_pass_rate),
        ("False-fail rate", a.false_fail_rate),
    ]
    matrix = [
        "| | Judge pass | Judge fail |",
        "|---|---|---|",
        f"| Human pass | {cm.tp} | {cm.fn} |",
        f"| Human fail | {cm.fp} | {cm.tn} |",
    ]
    return cm.n, cm.n_excluded, rows, matrix


def _categorical_parts(
    a: CategoricalAgreement,
) -> tuple[int, int, list[tuple[str, Estimate]], list[str]]:
    rows = [
        ("Percent agreement (not chance-corrected)", a.percent_agreement),
        ("Cohen's kappa", a.cohen_kappa),
    ]
    if a.weighted_kappa is not None:
        rows.append(("Weighted kappa (quadratic)", a.weighted_kappa))
    rows.append((f"Krippendorff's alpha ({a.alpha_level})", a.krippendorff_alpha))
    k = len(a.levels)
    if k > _MAX_MATRIX_CATEGORIES:
        noun = "levels" if a.scale == "ordinal" else "categories"
        matrix = [f"Confusion matrix omitted: {k} {noun} (see JSON)."]
    else:
        names = [_text(name) for name in a.levels]
        matrix = [
            "| | " + " | ".join(f"Judge {name}" for name in names) + " |",
            "|---|" + "---|" * k,
        ]
        matrix += [
            f"| Human {name} | " + " | ".join(str(c) for c in row) + " |"
            for name, row in zip(names, a.confusion, strict=True)
        ]
    n = sum(sum(row) for row in a.confusion)
    return n, a.n_excluded, rows, matrix


def render_markdown(card: JudgeCard) -> str:
    """Render a judge card as a Markdown report (deterministic, ends with one newline).

    Examples
    --------
    >>> from judge_checker import validate
    >>> md = validate("examples/labels.jsonl", "examples/verdicts.jsonl").to_markdown()
    >>> md.splitlines()[0]
    '# Judge card: judge'
    """
    a = card.agreement
    if isinstance(a, BinaryAgreement):
        n_used, n_excluded, rows, matrix = _binary_parts(a)
    else:
        n_used, n_excluded, rows, matrix = _categorical_parts(a)
    level = f"{card.ci_level * 100:g}%"
    if card.bootstrap_resamples and card.label_kind == "binary":
        intervals = (
            f"{level} bootstrap percentile, {card.bootstrap_resamples} resamples, seed {card.seed}"
        )
    elif card.bootstrap_resamples:
        intervals = (
            f"{level} analytic for percent agreement (Wilson) and kappa "
            "(Fleiss-Cohen-Everitt); alpha bootstrap percentile, "
            f"{card.bootstrap_resamples} resamples, seed {card.seed}"
        )
    elif card.label_kind == "binary":
        intervals = f"{level} analytic (Wilson; Fleiss-Cohen-Everitt for kappa)"
    else:
        intervals = (
            f"{level} analytic (Wilson; Fleiss-Cohen-Everitt for kappa); alpha has no interval"
        )
    if card.human_agreement is not None:
        intervals += (
            f"; human agreement bootstrap percentile, {card.human_agreement.n_resamples} "
            f"resamples, seed {card.seed}"
        )
    reasons = []
    if n_excluded:
        reasons.append(f"{n_excluded} excluded: missing human label")
    no_consensus = card.n_items_labelled - n_used - n_excluded
    if no_consensus > 0:
        reasons.append(f"{no_consensus} excluded: no consensus label")
    excluded = f" ({'; '.join(reasons)})" if reasons else ""

    lines = [
        f"# Judge card: {_text(card.judge_id)}",
        "",
        f"- Labels: {_text(card.labels_file)} (annotator: {_text(card.annotator)})",
        f"- Verdicts: {_text(card.verdicts_file)}",
        f"- Items: {n_used} used of {card.n_items_labelled} labelled{excluded}",
        f"- Intervals: {intervals}",
        "",
        "## Agreement with human labels",
        "",
        f"| Statistic | Estimate | {level} CI | n |",
        "|---|---|---|---|",
    ]
    lines += [f"| {name} | {_number(e.value)} | {_interval(e)} | {e.n} |" for name, e in rows]
    lines += ["", "## Confusion matrix", ""] + matrix
    h = card.human_agreement
    human_rows: list[tuple[str, Estimate]] = []
    if h is not None:
        kappa_text = (
            "quadratic weighted kappa" if h.ceiling_kappa == "weighted_kappa" else "Cohen's kappa"
        )
        human_rows = [
            ("Fleiss' kappa", h.fleiss_kappa),
            (f"Krippendorff's alpha ({h.alpha_level})", h.krippendorff_alpha),
            (f"Human ceiling (mean leave-one-annotator-out {kappa_text})", h.ceiling),
        ]
        if h.judge_like_for_like is not None:
            human_rows.append(
                (
                    "Judge against the same leave-one-annotator-out consensuses",
                    h.judge_like_for_like,
                )
            )
        lines += [
            "",
            "## Human agreement",
            "",
            f"| Statistic | Estimate | {level} CI | n |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {name} | {_number(e.value)} | {_interval(e)} | {e.n} |" for name, e in human_rows
        ]
        lines += [
            "",
            f"| Annotator | Kappa against the others | {level} CI | n |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {_text(x.annotator)} | {_number(x.kappa.value)} | {_interval(x.kappa)} "
            f"| {x.kappa.n} |"
            for x in h.per_annotator
        ]
        judge_kappa = (
            a.weighted_kappa
            if isinstance(a, CategoricalAgreement) and a.weighted_kappa is not None
            else a.cohen_kappa
        )
        lines += [
            "",
            f"Judge kappa against the consensus: {_number(judge_kappa.value)}.",
        ]
        if h.judge_like_for_like is not None:
            lines += [
                "",
                "The ceiling averages each annotator against the consensus of the *others*, which "
                "leaves out items where the others tie. Judge against the same leave-one-annotator-"
                f"out consensuses: {_number(h.judge_like_for_like.value)} "
                f"({_interval(h.judge_like_for_like)}); human ceiling: {_number(h.ceiling.value)}.",
            ]
        if h.warnings:
            lines += [""] + [f"- {_text(w)}" for w in h.warnings]
    if a.warnings:
        lines += ["", "## Warnings", ""] + [f"- {_text(w)}" for w in a.warnings]
    if card.gates:
        lines += ["", "## Gates", ""]
        lines += [
            f"- {'PASS' if g.passed else 'FAIL'} {_text(g.name)} (observed {_number(g.value)})"
            for g in card.gates
        ]
    lines += ["", "## Methods", ""] + [
        f"- {name}: {_text(e.method)}" for name, e in rows + human_rows
    ]
    return "\n".join(lines) + "\n"
