"""The optional bias probes section of the judge card, its Markdown and its gate."""

from __future__ import annotations

import json
import math

from judge_checker import validate
from judge_checker.card import JudgeCard
from judge_checker.models import Estimate
from judge_checker.probes import ProbeExample, ProbeResult
from judge_checker.probes.gates import probe_gates


def result(name: str = "length", value: float = 0.25, metric: str = "flip_rate") -> ProbeResult:
    return ProbeResult(
        name=name,
        metric=metric,
        headline=Estimate(
            value=value, ci_low=value - 0.1, ci_high=value + 0.1, method="wilson", n=40
        ),
        direction="more passes when padded (8 fail to pass, 2 pass to fail)",
        counts={"fail_to_pass": 8, "pass_to_fail": 2},
        examples=[ProbeExample(id="item-1", before="fail", after="pass")],
        n_items=40,
    )


def skipped_result() -> ProbeResult:
    return ProbeResult(
        name="self-preference",
        metric="excess_pass_gap",
        headline=None,
        direction="skipped",
        n_items=0,
        skipped="no item has a 'generator' field",
    )


def card() -> JudgeCard:
    return validate("examples/labels.jsonl", "examples/verdicts.jsonl")


def test_card_without_probes_is_unchanged() -> None:
    c = card()
    assert "probes" not in json.loads(c.to_json())
    assert "Bias probes" not in c.to_markdown()


def test_card_with_probes_round_trips_and_renders() -> None:
    c = card()
    c.probes = [result(), skipped_result()]
    data = json.loads(c.to_json())
    assert data["probes"][0]["metric"] == "flip_rate" and data["schema_version"] == "1"
    assert JudgeCard.model_validate_json(c.to_json()).probes == c.probes
    md = c.to_markdown()
    assert "## Bias probes" in md
    assert "| length | flip_rate | 0.250 | 0.150 to 0.350 | 40 | more passes when padded" in md
    assert (
        "| self-preference | excess_pass_gap | - | - | - | "
        "skipped: no item has a 'generator' field |" in md
    )
    assert (
        "### length" in md
        and "| Item | Before | After |" in md
        and "| item-1 | fail | pass |" in md
    )
    assert "fail_to_pass: 8" in md
    assert "Noise floor" not in md


def test_noise_floor_line_with_consistency() -> None:
    from judge_checker import check_consistency
    from judge_checker.models import Verdict

    c = card()
    verdicts = [
        Verdict(item_id=i, label=label, sample_index=s, judge_id="j")
        for i, labels in {"a": [1, 1], "b": [1, 0]}.items()
        for s, label in enumerate(labels)
    ]
    c.consistency = check_consistency(verdicts, bootstrap=0)
    c.probes = [result()]
    assert "Noise floor: the flip rate with nothing changed is 0.500" in c.to_markdown()
    assert "between two runs" not in c.to_markdown()


def test_noise_floor_is_for_one_rerun_when_there_are_more() -> None:
    from judge_checker import check_consistency
    from judge_checker.models import Verdict

    c = card()
    verdicts = [
        Verdict(item_id=i, label=label, sample_index=s, judge_id="j")
        for i, labels in {"a": [1, 1, 1], "b": [1, 1, 0], "c": [0, 0, 0], "d": [1, 0, 0]}.items()
        for s, label in enumerate(labels)
    ]
    c.consistency = check_consistency(verdicts)
    c.probes = [result()]
    md = c.to_markdown()
    assert "| Flip rate | 0.500 |" in md
    floor = c.consistency.rerun_flip_rate
    assert floor is not None and floor.ci_low != c.consistency.flip_rate.ci_low
    interval = f"({floor.ci_low:.3f} to {floor.ci_high:.3f})"
    assert (
        f"Noise floor: the flip rate between two runs with nothing changed is 0.333 {interval}"
        in md
    )
    assert JudgeCard.model_validate_json(c.to_json()).to_markdown() == md

    data = json.loads(c.to_json())
    del data["consistency"]["rerun_flip_rate"]  # a card saved by an earlier version
    old = JudgeCard.model_validate_json(json.dumps(data)).to_markdown()
    assert "Noise floor: the flip rate with nothing changed is 0.500 (" in old


def test_probe_gates() -> None:
    gates = probe_gates(
        [result(value=0.2), result("self-preference", -0.15, "excess_pass_gap"), skipped_result()],
        0.1,
    )
    assert [g.passed for g in gates] == [False, False]
    assert gates[0].name == "length |flip_rate| <= 0.1" and gates[1].value == -0.15
    assert [g.passed for g in probe_gates([result(value=0.1), result(value=-0.05)], 0.1)] == [
        True,
        True,
    ]


def test_undefined_headline_fails_the_gate() -> None:
    r = result(value=0.0)
    assert r.headline is not None
    r.headline = Estimate(value=math.nan, ci_low=math.nan, ci_high=math.nan, method="wilson", n=0)
    (gate,) = probe_gates([r], 0.5)
    assert not gate.passed


def test_undefined_estimate_shows_its_count_without_an_interval() -> None:
    nan = float("nan")
    r = result()
    r.estimates = {
        "toward_padded": Estimate(value=nan, ci_low=nan, ci_high=nan, method="wilson", n=0)
    }
    c = card()
    c.probes = [r]
    text = c.to_markdown()
    assert "- toward_padded: undefined (n 0)" in text
    assert "undefined (undefined" not in text


def test_examples_table_uses_the_probe_column_names() -> None:
    r = result()
    r.example_columns = ["Human", "Judge"]
    c = card()
    c.probes = [r]
    md = c.to_markdown()
    assert "| Item | Human | Judge |" in md and "| Item | Before | After |" not in md
    assert ProbeResult.model_validate(json.loads(result().model_dump_json())).example_columns == [
        "Before",
        "After",
    ]


def test_skipped_probe_shows_its_warnings() -> None:
    s = skipped_result()
    s.warnings = ["3 items without a human label or a 'generator' value were left out."]
    c = card()
    c.probes = [s]
    md = c.to_markdown()
    assert "### self-preference" in md
    assert "- 3 items without a human label or a 'generator' value were left out." in md
