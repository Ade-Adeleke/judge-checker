"""The shields.io badge never looks better than the card it comes from."""

import json
import math
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from judge_checker import JudgeCard, check_reliability, validate
from judge_checker.card import GateResult
from judge_checker.cli import app
from judge_checker.models import Estimate
from judge_checker.report.badge import render_badge

runner = CliRunner()
ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
NAN = math.nan


def write(tmp_path: Path, pairs: list[tuple[str, str, int]]) -> tuple[Path, Path]:
    """Label files from (human, judge, count) rows."""
    rows = [(h, j) for h, j, count in pairs for _ in range(count)]
    labels, verdicts = tmp_path / "labels.csv", tmp_path / "verdicts.csv"
    labels.write_text("id,human_label\n" + "".join(f"{i},{h}\n" for i, (h, _) in enumerate(rows)))
    verdicts.write_text("id,judge_label\n" + "".join(f"{i},{j}\n" for i, (_, j) in enumerate(rows)))
    return labels, verdicts


# kappa 0.8, standard error 0.06 (worked out in test_binary_by_hand)
HAND = [("pass", "pass", 45), ("pass", "fail", 5), ("fail", "pass", 5), ("fail", "fail", 45)]


def card_with(
    value: float, low: float, high: float, *gates: GateResult, level: float = 0.95
) -> JudgeCard:
    """The example card with another kappa."""
    card = validate(EXAMPLES / "labels.jsonl", EXAMPLES / "verdicts.jsonl")
    card.agreement.cohen_kappa = Estimate(
        value=value, ci_low=low, ci_high=high, method="m", n=100, ci_level=level
    )
    card.gates = list(gates)
    return card


def badge(card: JudgeCard) -> dict[str, Any]:
    parsed: dict[str, Any] = json.loads(card.to_badge())
    return parsed


def gate(name: str, threshold: float, value: float, passed: bool) -> GateResult:
    return GateResult(name=name, threshold=threshold, value=value, passed=passed)


# The number


def test_binary_by_hand(tmp_path: Path) -> None:
    # Observed agreement 0.9, chance 0.5: kappa 0.4 / 0.5 = 0.8. Variance (Fleiss, Cohen &
    # Everitt): (0.576 + 0.004 - 0.49) / 0.5**2 / 100 = 0.0036, so 0.8 +- 1.96 * 0.06.
    card = validate(*write(tmp_path, HAND))
    assert card.to_badge() == (
        "{\n"
        '  "schemaVersion": 1,\n'
        '  "label": "judge kappa",\n'
        '  "message": "0.80 [0.68, 0.92]",\n'
        '  "color": "green"\n'
        "}\n"
    )


def test_nominal_by_hand(tmp_path: Path) -> None:
    # 8 on each diagonal cell, 1 elsewhere: (0.8 - 1/3) / (1 - 1/3) = 0.7. Variance
    # (0.512 + 0.008 - 0.36) / (2/3)**2 / 30 = 0.012, so 0.7 +- 1.96 * 0.1095.
    pairs = [(h, j, 8 if h == j else 1) for h in "xyz" for j in "xyz"]
    card = validate(*write(tmp_path, pairs), scale="nominal", bootstrap=0)
    assert badge(card) == {
        "schemaVersion": 1,
        "label": "judge kappa",
        "message": "0.70 [0.49, 0.91]",
        "color": "yellow",
    }


def test_ordinal_shows_the_weighted_kappa_the_gate_uses(tmp_path: Path) -> None:
    # Weighted: 1 - (10 * 0.25 / 40) / (500 / 1600) = 0.8. Unweighted: 0.4375 / 0.6875 = 0.64.
    pairs = [("1", "1", 10), ("1", "2", 5), ("2", "2", 10), ("3", "2", 5), ("3", "3", 10)]
    card = validate(*write(tmp_path, pairs), scale="ordinal", bootstrap=0, fail_under_kappa=0.7)
    assert card.gates[0].name.startswith("weighted_kappa")
    assert badge(card)["label"] == "judge weighted kappa"
    assert badge(card)["message"].startswith("0.80 [")


@pytest.mark.parametrize(
    ("prefix", "scale", "label", "message", "color"),
    [  # the README's cards: 0.927 (0.904 to 0.949) and 0.646 (0.556 to 0.736)
        ("ordinal_", "ordinal", "judge weighted kappa", "0.93 [0.90, 0.95]", "brightgreen"),
        ("pairwise_", "pairwise", "judge kappa", "0.65 [0.56, 0.74]", "yellow"),
    ],
)
def test_other_scales(prefix: str, scale: Any, label: str, message: str, color: str) -> None:
    card = validate(
        EXAMPLES / f"{prefix}labels.jsonl", EXAMPLES / f"{prefix}verdicts.jsonl", scale=scale
    )
    assert badge(card) == {
        "schemaVersion": 1,
        "label": label,
        "message": message,
        "color": color,
    }


# The colour


@pytest.mark.parametrize(
    ("low", "color"),
    [
        (0.8, "brightgreen"),
        (0.8 - 1e-12, "brightgreen"),  # rounding error, as in the gates
        (0.7999, "green"),
        (0.6, "green"),
        (0.5999, "yellow"),
        (0.4, "yellow"),
        (0.3999, "orange"),
        (0.2, "orange"),
        (0.1999, "red"),
        (-0.3, "red"),
    ],
)
def test_colour_follows_the_lower_end(low: float, color: str) -> None:
    assert badge(card_with(0.95, low, 0.99))["color"] == color


def test_failed_gate_is_red_whatever_the_kappa() -> None:
    good = gate("cohen_kappa >= 0.6", 0.6, 0.9, True)
    flips = gate("flip_rate <= 0.1", 0.1, 0.3, False)
    assert badge(card_with(0.9, 0.85, 0.95, good, flips)) == {
        "schemaVersion": 1,
        "label": "judge kappa",
        "message": "0.90 [0.85, 0.95], gate failed",
        "color": "red",
        "isError": True,
    }


def test_passed_gate_does_not_improve_the_colour() -> None:
    passed = gate("cohen_kappa >= 0.1", 0.1, 0.5, True)
    assert badge(card_with(0.5, 0.3, 0.7, passed)) == badge(card_with(0.5, 0.3, 0.7))
    assert badge(card_with(0.5, 0.3, 0.7, passed))["color"] == "orange"


def test_undefined_kappa_is_grey_or_red_if_gated(tmp_path: Path) -> None:
    files = write(tmp_path, [("pass", "pass", 5)])
    ungated = badge(validate(*files))
    assert (ungated["message"], ungated["color"]) == ("undefined", "lightgrey")
    assert ungated["isError"] is True
    gated = badge(validate(*files, fail_under_kappa=0.5))
    assert (gated["message"], gated["color"]) == ("undefined, gate failed", "red")


def test_single_class_has_no_interval(tmp_path: Path) -> None:
    shown = badge(validate(*write(tmp_path, [("pass", "pass", 8), ("fail", "pass", 2)])))
    assert (shown["message"], shown["color"]) == ("0.00, no interval", "lightgrey")


@pytest.mark.parametrize("ends", [(NAN, 0.9), (0.85, NAN)])
def test_half_an_interval_is_no_interval(ends: tuple[float, float]) -> None:
    shown = badge(card_with(0.88, *ends))
    assert (shown["message"], shown["color"]) == ("0.88, no interval", "lightgrey")


@pytest.mark.parametrize("bootstrap", [0, 200])
def test_perfect_agreement_on_a_few_items_is_not_green(tmp_path: Path, bootstrap: int) -> None:
    files = write(tmp_path, [("pass", "pass", 6), ("fail", "fail", 6)])
    shown = badge(validate(*files, bootstrap=bootstrap))
    assert shown["message"] == "1.00 [1.00, 1.00], all 12 agree"
    assert shown["color"] == "lightgrey"


# Rounding


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (0.7996, "0.79"),
        (0.8, "0.80"),
        (0.8 - 1e-12, "0.80"),
        (0.8004, "0.80"),
        (0.5951, "0.59"),
        (0.7749, "0.77"),
        (0.7751, "0.78"),
        (0.58, "0.58"),
        (0.9999, "0.99"),
        (0.0, "0.00"),
        (-0.0, "0.00"),
        (-1e-12, "0.00"),
        (-0.001, "-0.01"),
        (-0.126, "-0.13"),
    ],
)
def test_rounding_does_not_reach_a_cut_point(value: float, shown: str) -> None:
    assert badge(card_with(value, value, value))["message"] == f"{shown} [{shown}, {shown}]"


def test_rounding_does_not_reach_the_gate_threshold() -> None:
    failed = gate("cohen_kappa >= 0.75", 0.75, 0.7496, False)
    assert badge(card_with(0.7496, 0.7, 0.8, failed))["message"].startswith("0.74 [")
    other = gate("flip_rate <= 0.75", 0.75, 0.1, True)
    assert badge(card_with(0.7496, 0.7, 0.8, other))["message"].startswith("0.75 [")


def test_other_confidence_levels_are_shown() -> None:
    assert badge(card_with(0.7, 0.65, 0.75, level=0.5))["message"] == "0.70 [0.65, 0.75] 50% CI"


# Stable output


def test_only_what_is_shown_changes_the_file() -> None:
    card = card_with(0.7, 0.61, 0.79)
    before = render_badge(card)
    card.judge_checker_version = "99.0"
    card.judge_id = "x" * 500
    card.labels_file = "other.jsonl"
    card.agreement.cohen_kappa.ci_low = 0.6102
    assert render_badge(card) == before
    assert render_badge(JudgeCard.model_validate_json(card.to_json())) == before


# Command line

FILES = ("--labels", str(EXAMPLES / "labels.jsonl"), "--verdicts", str(EXAMPLES / "verdicts.jsonl"))
FIXTURE = (ROOT / "tests" / "fixtures" / "badge" / "binary.json").read_text(encoding="utf-8")


def test_validate_and_report_give_the_same_badge(tmp_path: Path) -> None:
    out = tmp_path / "card"
    written = runner.invoke(
        app, ["validate", *FILES, "--out", str(out), "--format", "json,md,badge"]
    )
    assert written.exit_code == 0, written.stderr
    assert sorted(p.name for p in out.iterdir()) == ["badge.json", "card.json", "card.md"]
    assert (out / "badge.json").read_text(encoding="utf-8") == FIXTURE
    printed = runner.invoke(app, ["validate", *FILES, "--format", "badge"])
    assert printed.exit_code == 0 and printed.stdout == FIXTURE
    saved = runner.invoke(app, ["report", str(out / "card.json"), "--format", "badge"])
    assert saved.exit_code == 0 and saved.stdout == FIXTURE


def test_failed_gate_still_writes_the_badge_and_exits_1(tmp_path: Path) -> None:
    out = ("--out", str(tmp_path), "--format", "json,badge")
    result = runner.invoke(app, ["validate", *FILES, "--fail-under-kappa", "0.7", *out])
    assert result.exit_code == 1
    shown = json.loads((tmp_path / "badge.json").read_text(encoding="utf-8"))
    assert shown["message"] == "0.68 [0.58, 0.78], gate failed" and shown["color"] == "red"
    saved = runner.invoke(app, ["report", str(tmp_path / "card.json"), "--format", "badge"])
    assert saved.exit_code == 0 and json.loads(saved.stdout) == shown


def test_reliability_cards_have_no_badge(tmp_path: Path) -> None:
    path = tmp_path / "card.json"
    path.write_text(check_reliability({"a": [1, 1]}, k=1).to_json())
    result = runner.invoke(app, ["report", str(path), "--format", "badge"])
    assert result.exit_code == 2 and "judge card" in result.stderr and not result.stdout
    trials = tmp_path / "trials.csv"
    trials.write_text("id,label\na,pass\n")
    run = ["reliability", "--trials", str(trials), "--k", "1", "--format", "json,badge"]
    result = runner.invoke(app, [*run, "--out", str(tmp_path / "out")])
    assert result.exit_code == 2 and "badge" in result.stderr
    assert not (tmp_path / "out").exists()


def test_readme_shows_the_badge_the_example_gives() -> None:
    assert FIXTURE in (ROOT / "README.md").read_text(encoding="utf-8")
    # The badge at the top of the README reads this file from main.
    assert (EXAMPLES / "badge.json").read_text(encoding="utf-8") == FIXTURE
