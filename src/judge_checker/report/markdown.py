"""Render a judge card as Markdown."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from judge_checker.models import Estimate
from judge_checker.stats.agreement import BinaryAgreement
from judge_checker.stats.categorical import CategoricalAgreement

if TYPE_CHECKING:
    from judge_checker.card import JudgeCard
    from judge_checker.stats.compare import ComparisonCard
    from judge_checker.stats.reliability import ReliabilityCard

_MAX_MATRIX_CATEGORIES = 12


def _text(value: str) -> str:
    """Make user-supplied text safe inside a Markdown line or table cell."""
    return " ".join(value.split()).replace("|", "\\|")


def _number(value: float) -> str:
    return "undefined" if math.isnan(value) else f"{value:.3f}"


def _p_value(value: float) -> str:
    return "undefined" if math.isnan(value) else f"{value:.3g}"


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


def _settings_lines(card: JudgeCard) -> list[str]:
    s = card.judge_settings
    if not s:
        return []
    seed = "none" if s.get("seed") is None else _text(str(s["seed"]))
    return [
        f"- Judge: model {_text(str(s.get('model')))}, temperature {s.get('temperature')}, "
        f"seed {seed}"
    ]


def _corrected_lines(card: JudgeCard, level: str) -> list[str]:
    c = card.corrected_pass_rate
    if c is None:
        return []
    rows = [
        ("Corrected pass rate", c.corrected),
        ("Judge's raw pass rate", c.raw_pass_rate),
        ("Sensitivity (judge passes what humans pass)", c.sensitivity),
        ("Specificity (judge fails what humans fail)", c.specificity),
    ]
    lines = [
        "",
        "## Corrected pass rate",
        "",
        f"| Statistic | Estimate | {level} CI | n |",
        "|---|---|---|---|",
    ]
    lines += [f"| {name} | {_number(e.value)} | {_interval(e)} | {e.n} |" for name, e in rows]
    lines += [
        "",
        f"- Youden's J: {_number(c.youden_j)} (minimum for a reliable estimate: "
        f"{_number(c.min_youden)})",
        f"- Reliable: {'yes' if c.reliable else 'no'}"
        + ("; the estimate was clipped to the range 0 to 1" if c.clipped else ""),
        f"- Corrected interval method: {_text(c.corrected.method)}",
    ]
    b = card.label_budget
    if b is not None:
        if b.attainable:
            lines.append(
                f"- Label budget: {b.extra_pass} more human-pass and {b.extra_fail} more "
                f"human-fail labels would bring the half-width to {_number(b.target_half_width)}"
            )
        else:
            lines.append(
                f"- Label budget: a half-width of {_number(b.target_half_width)} cannot be "
                "reached with more labels alone."
            )
        if b.extra_test is None:
            lines.append("- Test-set budget: no finite test-item estimate with calibration fixed.")
        else:
            lines.append(
                f"- Test-set budget: {b.extra_test} more unlabelled test items would bring "
                f"the half-width to {_number(b.target_half_width)} with calibration fixed"
            )
        if b.note:
            lines.append(f"- {_text(b.note)}")
    lines += [f"- {_text(w)}" for w in c.warnings]
    return lines


def _consistency_lines(card: JudgeCard, level: str) -> list[str]:
    k = card.consistency
    if k is None:
        return []
    lines = [
        "",
        "## Consistency",
        "",
        f"{k.runs} runs of {k.n_items} items"
        + (f" ({k.n_incomplete} incomplete items left out)" if k.n_incomplete else "")
        + ".",
        "",
        f"| Statistic | Estimate | {level} CI | n |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {name} | {_number(e.value)} | {_interval(e)} | {e.n} |"
        for name, e in (("Flip rate", k.flip_rate), ("Fleiss' kappa across runs", k.fleiss_kappa))
    ]
    if k.flipped_ids:
        lines += [
            "",
            f"Items that flipped (first {len(k.flipped_ids)}): "
            + ", ".join(_text(i) for i in k.flipped_ids),
        ]
    if k.warnings:
        lines += ["", *(f"- {_text(w)}" for w in k.warnings)]
    return lines


def _probe_lines(card: JudgeCard, level: str) -> list[str]:
    if not card.probes:
        return []
    lines = [
        "",
        "## Bias probes",
        "",
        f"| Probe | Metric | Value | {level} interval | n | Direction |",
        "|---|---|---|---|---|---|",
    ]
    for r in card.probes:
        if r.headline is None:
            lines.append(
                f"| {_text(r.name)} | {_text(r.metric)} | - | - | - | "
                f"skipped: {_text(r.skipped or 'no result')} |"
            )
        else:
            h = r.headline
            lines.append(
                f"| {_text(r.name)} | {_text(r.metric)} | {_number(h.value)} | {_interval(h)} "
                f"| {h.n} | {_text(r.direction)} |"
            )
    k = card.consistency
    if k is not None:
        # A probe compares one rerun with the first run, so the floor is a flip between two runs.
        floor = k.rerun_flip_rate or k.flip_rate
        between = " between two runs" if k.runs > 2 and k.rerun_flip_rate else ""
        lines += [
            "",
            f"Noise floor: the flip rate{between} with nothing changed is {_number(floor.value)} "
            f"({_interval(floor)}). Probe flip rates near it may be noise, not bias.",
        ]
    for r in card.probes:
        if r.headline is None:
            if r.warnings:
                lines += ["", f"### {_text(r.name)}", ""]
                lines += [f"- {_text(w)}" for w in r.warnings]
            continue
        lines += ["", f"### {_text(r.name)}", ""]
        details = [f"{name}: {count}" for name, count in r.counts.items()]
        details += [
            f"{name}: undefined (n {e.n})"
            if math.isnan(e.value)
            else f"{name}: {_number(e.value)} ({_interval(e)}, n {e.n})"
            for name, e in r.estimates.items()
        ]
        if r.p_value is not None:
            details.append(f"p-value: {r.p_value:.3g}")
        lines += [f"- {_text(d)}" for d in details]
        lines += [f"- {_text(w)}" for w in r.warnings]
        if r.examples:
            before, after = (_text(c) for c in r.example_columns)
            lines += ["", f"| Item | {before} | {after} |", "|---|---|---|"]
            lines += [
                f"| {_text(e.id)} | {_text(e.before)} | {_text(e.after)} |" for e in r.examples
            ]
    return lines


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
        *_settings_lines(card),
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
    lines += _corrected_lines(card, level)
    lines += _consistency_lines(card, level)
    lines += _probe_lines(card, level)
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


def render_reliability(card: ReliabilityCard) -> str:
    """Render a reliability card as Markdown.

    Examples
    --------
    >>> from judge_checker.stats.reliability import check_reliability
    >>> render_reliability(check_reliability({"a": [1]}, k=1)).splitlines()[0]
    '# Agent reliability'
    """
    at, every = card.pass_at_k, card.pass_power_k
    lines = [
        "# Agent reliability",
        "",
        f"{at.n} tasks, equal weight. Task bootstrap: {card.bootstrap_resamples} draws, "
        f"seed {card.seed}.",
        "",
        f"| Metric | Mean | {at.ci_level:.1%} interval |",
        "|---|---:|---|",
        f"| pass@{card.k} (at least once) | {_number(at.value)} | {_interval(at)} |",
        f"| pass^{card.k} (every time) | {_number(every.value)} | {_interval(every)} |",
        "",
        "## Largest gaps",
        "",
        f"| Task | Successes | Variance | pass@{card.k} | pass^{card.k} | Gap |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for t in card.tasks[:10]:
        lines.append(
            f"| {_text(t.id)} | {t.successes}/{t.trials} | {_number(t.variance)} | "
            f"{_number(t.pass_at_k)} | {_number(t.pass_power_k)} | "
            f"{_number(t.pass_at_k - t.pass_power_k)} |"
        )
    return "\n".join(lines) + "\n"


def render_comparison(card: ComparisonCard) -> str:
    """Render a judge comparison card as Markdown (deterministic, ends with one newline).

    Examples
    --------
    >>> from judge_checker import compare_judges
    >>> card = compare_judges(
    ...     "examples/labels.jsonl", "examples/verdicts.jsonl", "examples/verdicts.jsonl",
    ...     bootstrap=0,
    ... )
    >>> render_comparison(card).splitlines()[0]
    '# Judge comparison: judge_a vs judge_b'
    """
    from judge_checker.stats.compare import PairedBinaryComparison

    c = card.comparison
    pc = c.paired_correctness
    n_used = pc.n
    n_excluded = pc.n_excluded
    level = f"{card.ci_level * 100:g}%"
    a_name = _text(card.judge_a_id)
    b_name = _text(card.judge_b_id)

    reasons: list[str] = []
    if n_excluded:
        reasons.append(f"{n_excluded} excluded: missing human label")
    no_consensus = card.n_items_labelled - n_used - n_excluded
    if no_consensus > 0:
        reasons.append(f"{no_consensus} excluded: no consensus label")
    excluded = f" ({'; '.join(reasons)})" if reasons else ""

    if isinstance(c, PairedBinaryComparison):
        boot_target = "Cohen's kappa difference"
    else:
        boot_target = "kappa and alpha differences"
    if card.bootstrap_resamples:
        intervals = (
            f"{level} Newcombe (1998) Method 10 paired Wilson for proportions; "
            f"paired item bootstrap percentile ({card.bootstrap_resamples} resamples, "
            f"seed {card.seed}) for {boot_target}"
        )
    else:
        intervals = (
            f"{level} Newcombe (1998) Method 10 paired Wilson for proportions; "
            f"no interval for {boot_target} (bootstrap=0)"
        )

    lines = [
        f"# Judge comparison: {a_name} vs {b_name}",
        "",
        f"- Labels: {_text(card.labels_file)} (annotator: {_text(card.annotator)})",
        f"- Judge A: {a_name} ({_text(card.verdicts_a_file)})",
        f"- Judge B: {b_name} ({_text(card.verdicts_b_file)})",
        f"- Items: {n_used} used of {card.n_items_labelled} labelled{excluded}",
        f"- Sign convention: difference is {b_name} minus {a_name} (B - A)",
        f"- Intervals: {intervals}",
        "",
        "## Paired comparison",
        "",
        f"| Statistic | {a_name} | {b_name} | Difference (B - A) | {level} CI | McNemar p | n |",
        "|---|---|---|---|---|---|---|",
    ]

    method_rows: list[tuple[str, Estimate]] = []

    def add_prop(name: str, diff_obj: object) -> None:
        from judge_checker.stats.compare import PairedProportionDiff

        assert isinstance(diff_obj, PairedProportionDiff)
        d = diff_obj.difference
        lines.append(
            f"| {name} | {_number(diff_obj.judge_a.value)} | {_number(diff_obj.judge_b.value)} "
            f"| {_number(d.value)} | {_interval(d)} | {_p_value(diff_obj.p_value)} | {d.n} |"
        )
        method_rows.append((name, d))

    def add_metric(name: str, diff_obj: object) -> None:
        from judge_checker.stats.compare import PairedMetricDiff

        assert isinstance(diff_obj, PairedMetricDiff)
        d = diff_obj.difference
        lines.append(
            f"| {name} | {_number(diff_obj.judge_a.value)} | {_number(diff_obj.judge_b.value)} "
            f"| {_number(d.value)} | {_interval(d)} | - | {d.n} |"
        )
        method_rows.append((name, d))

    if isinstance(c, PairedBinaryComparison):
        add_prop("Percent agreement (not chance-corrected)", c.percent_agreement)
        add_metric("Cohen's kappa", c.cohen_kappa)
        add_prop("Sensitivity", c.sensitivity)
        add_prop("Specificity", c.specificity)
        add_prop("False-pass rate", c.false_pass_rate)
        add_prop("False-fail rate", c.false_fail_rate)
        lines += [
            "",
            f"Negative differences for false-pass and false-fail rates mean {b_name} has lower "
            "error.",
        ]
    else:
        add_prop("Percent agreement (not chance-corrected)", c.percent_agreement)
        add_metric("Cohen's kappa", c.cohen_kappa)
        if c.weighted_kappa is not None:
            add_metric("Weighted kappa (quadratic)", c.weighted_kappa)
        add_metric(f"Krippendorff's alpha ({c.alpha_level})", c.krippendorff_alpha)

    lines += [
        "",
        "## Paired correctness",
        "",
        f"| | {b_name} right | {b_name} wrong |",
        "|---|---|---|",
        f"| {a_name} right | {pc.both_right} | {pc.only_a_right} |",
        f"| {a_name} wrong | {pc.only_b_right} | {pc.both_wrong} |",
        "",
        "## Inter-judge agreement",
        "",
        f"| Statistic | Estimate | {level} CI | n |",
        "|---|---|---|---|",
    ]
    ij = c.inter_judge
    ij_rows: list[tuple[str, Estimate]] = [
        ("Percent agreement (not chance-corrected)", ij.percent_agreement),
        ("Cohen's kappa", ij.cohen_kappa),
    ]
    if ij.weighted_kappa is not None:
        ij_rows.append(("Weighted kappa (quadratic)", ij.weighted_kappa))
    lines += [f"| {name} | {_number(e.value)} | {_interval(e)} | {e.n} |" for name, e in ij_rows]

    if c.warnings:
        lines += ["", "## Warnings", ""] + [f"- {_text(w)}" for w in c.warnings]
    if card.gates:
        lines += ["", "## Gates", ""]
        lines += [
            f"- {'PASS' if g.passed else 'FAIL'} {_text(g.name)} (observed {_number(g.value)})"
            for g in card.gates
        ]
    lines += ["", "## Methods", ""] + [f"- {name}: {_text(e.method)}" for name, e in method_rows]
    return "\n".join(lines) + "\n"
