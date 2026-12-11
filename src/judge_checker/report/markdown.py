"""Render a judge card as Markdown."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from judge_checker.models import Estimate

if TYPE_CHECKING:
    from judge_checker.card import JudgeCard


def _text(value: str) -> str:
    """Make user-supplied text safe inside a Markdown line or table cell."""
    return " ".join(value.split()).replace("|", "\\|")


def _number(value: float) -> str:
    return "undefined" if math.isnan(value) else f"{value:.3f}"


def _interval(est: Estimate) -> str:
    if math.isnan(est.ci_low) or math.isnan(est.ci_high):
        return "undefined"
    return f"{est.ci_low:.3f} to {est.ci_high:.3f}"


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
    cm = a.confusion
    level = f"{card.ci_level * 100:g}%"
    if card.interval_method == "bootstrap":
        intervals = (
            f"{level} bootstrap percentile, {card.bootstrap_resamples} resamples, seed {card.seed}"
        )
    else:
        intervals = f"{level} analytic (Wilson; Fleiss-Cohen-Everitt for kappa)"
    excluded = f" ({cm.n_excluded} excluded: missing human label)" if cm.n_excluded else ""
    rows: list[tuple[str, Estimate]] = [
        ("Percent agreement (not chance-corrected)", a.percent_agreement),
        ("Cohen's kappa", a.cohen_kappa),
        ("Sensitivity", a.sensitivity),
        ("Specificity", a.specificity),
        ("False-pass rate", a.false_pass_rate),
        ("False-fail rate", a.false_fail_rate),
    ]

    lines = [
        f"# Judge card: {_text(card.judge_id)}",
        "",
        f"- Labels: {_text(card.labels_file)} (annotator: {_text(card.annotator)})",
        f"- Verdicts: {_text(card.verdicts_file)}",
        f"- Items: {cm.n} used of {card.n_items_labelled} labelled{excluded}",
        f"- Intervals: {intervals}",
        "",
        "## Agreement with human labels",
        "",
        f"| Statistic | Estimate | {level} CI | n |",
        "|---|---|---|---|",
    ]
    lines += [f"| {name} | {_number(e.value)} | {_interval(e)} | {e.n} |" for name, e in rows]
    lines += [
        "",
        "## Confusion matrix",
        "",
        "| | Judge pass | Judge fail |",
        "|---|---|---|",
        f"| Human pass | {cm.tp} | {cm.fn} |",
        f"| Human fail | {cm.fp} | {cm.tn} |",
    ]
    if a.warnings:
        lines += ["", "## Warnings", ""] + [f"- {_text(w)}" for w in a.warnings]
    if card.gates:
        lines += ["", "## Gates", ""]
        lines += [
            f"- {'PASS' if g.passed else 'FAIL'} {_text(g.name)} (observed {_number(g.value)})"
            for g in card.gates
        ]
    lines += ["", "## Methods", ""] + [f"- {name}: {_text(e.method)}" for name, e in rows]
    return "\n".join(lines) + "\n"
