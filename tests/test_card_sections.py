"""Optional judge-card sections: corrected pass rate, label budget, consistency, settings."""

from __future__ import annotations

import json
import math

from judge_checker import JudgeCard, Verdict, check_consistency, correct_pass_rate, validate
from judge_checker.stats.correction import label_budget

NEW_KEYS = {"corrected_pass_rate", "label_budget", "consistency", "judge_settings"}


def full_card() -> JudgeCard:
    card = validate("examples/corrected_labels.jsonl", "examples/corrected_verdicts.jsonl")
    corrected = correct_pass_rate(
        "examples/corrected_labels.jsonl",
        "examples/corrected_verdicts.jsonl",
        "examples/corrected_test_verdicts.jsonl",
    )
    runs = {"a": [1, 1, 1], "b": [1, 0, 1], "c": [0, 0, 0], "d": [0, 0, 0]}
    verdicts = [
        Verdict(item_id=i, label=lab, sample_index=s, judge_id="j")
        for i, labs in runs.items()
        for s, lab in enumerate(labs)
    ]
    card.corrected_pass_rate = corrected
    card.label_budget = corrected.labels_needed(0.05)
    card.consistency = check_consistency(verdicts, bootstrap=0)
    card.judge_settings = {"model": "gpt-x", "temperature": 0.0, "seed": 7}
    return card


def test_existing_cards_are_unchanged() -> None:
    card = validate("examples/labels.jsonl", "examples/verdicts.jsonl")
    data = json.loads(card.to_json())
    assert not NEW_KEYS & set(data)
    md = card.to_markdown()
    assert "## Corrected pass rate" not in md and "## Consistency" not in md


def test_sections_round_trip() -> None:
    card = full_card()
    data = json.loads(card.to_json())
    assert set(data) >= NEW_KEYS
    back = JudgeCard.model_validate_json(card.to_json())
    assert back.corrected_pass_rate == card.corrected_pass_rate
    assert back.label_budget == card.label_budget
    assert back.judge_settings == card.judge_settings
    assert back.consistency is not None and card.consistency is not None
    assert back.consistency.flip_rate == card.consistency.flip_rate
    assert math.isnan(back.consistency.fleiss_kappa.ci_low)


def test_markdown_sections() -> None:
    card = full_card()
    md = card.to_markdown()
    c = card.corrected_pass_rate
    assert c is not None and card.label_budget is not None
    assert "## Corrected pass rate" in md
    assert f"{c.corrected.value:.3f}" in md
    assert "Sensitivity" in md and "Specificity" in md and "Youden's J" in md
    assert "Reliable: yes" in md
    assert f"{card.label_budget.extra_fail} more human-fail" in md
    assert "## Consistency" in md
    assert "Flip rate" in md and "Fleiss' kappa across runs" in md
    assert "3 runs of 4 items" in md
    assert "- Judge: model gpt-x, temperature 0.0, seed 7" in md
    assert md.index("## Corrected pass rate") < md.index("## Methods")


def test_markdown_shows_both_budgets() -> None:
    card = full_card()
    card.label_budget = label_budget(0.5, 800, 0.9, 300, 0.9, 300, 0.05)
    md = card.to_markdown()
    assert "more human-pass" in md
    assert "164 more unlabelled test items" in md
    assert "The test set limits this interval" in md
    assert json.loads(card.to_json())["label_budget"]["extra_test"] == 164


def test_markdown_shows_unattainable_test_budget() -> None:
    card = full_card()
    card.label_budget = label_budget(0.5, 5000, 0.9, 100, 0.9, 100, 0.05)
    assert "no finite test-item estimate" in card.to_markdown()
    assert json.loads(card.to_json())["label_budget"]["extra_test"] is None


def test_example_reports_test_set_bottleneck() -> None:
    card = full_card()
    result = card.corrected_pass_rate
    assert result is not None
    budget = result.labels_needed(0.03)
    assert budget.attainable is True
    assert budget.extra_total == 20776
    assert budget.extra_test is None
    assert "more than half the target variance" in budget.note
