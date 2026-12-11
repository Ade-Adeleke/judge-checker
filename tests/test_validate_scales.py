import json
import math
from pathlib import Path

import numpy as np
import pytest

from judge_checker import InputError, JudgeCard, __version__, validate
from judge_checker.stats.categorical import categorical_agreement

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
FIXTURES = Path(__file__).resolve().parent / "fixtures"
HAND = [[5, 1, 0], [1, 4, 1], [0, 1, 5]]


def write_scores(
    tmp_path: Path, human: list[object], judge: list[object], name: str = "d"
) -> tuple[Path, Path]:
    d = tmp_path / name
    d.mkdir(exist_ok=True)
    (d / "labels.csv").write_text(
        "id,human_label\n" + "".join(f"i{k},{h}\n" for k, h in enumerate(human))
    )
    (d / "verdicts.csv").write_text(
        "id,judge_label\n" + "".join(f"i{k},{j}\n" for k, j in enumerate(judge))
    )
    return d / "labels.csv", d / "verdicts.csv"


def hand_files(tmp_path: Path, labels: tuple[int, ...] = (1, 2, 3)) -> tuple[Path, Path]:
    human: list[object] = []
    judge: list[object] = []
    for i, row in enumerate(HAND):
        for j, count in enumerate(row):
            human += [labels[i]] * count
            judge += [labels[j]] * count
    return write_scores(tmp_path, human, judge)


def reject(token: str) -> None:
    raise AssertionError(f"non-strict JSON token {token}")


def test_ordinal_card_matches_categorical_agreement(tmp_path: Path) -> None:
    labels, verdicts = hand_files(tmp_path)
    card = validate(labels, verdicts, scale="ordinal", seed=2)
    human = [1] * 6 + [2] * 6 + [3] * 6
    judge = [1] * 5 + [2] + [1] + [2] * 4 + [3] + [2] + [3] * 5
    expected = categorical_agreement(
        np.array(human, float), np.array(judge, float), scale="ordinal", bootstrap=1000, seed=2
    )
    assert card.label_kind == "ordinal" and card.agreement == expected
    assert card.agreement.weighted_kappa is not None  # type: ignore[union-attr]
    assert card.bootstrap_resamples == 1000 and card.interval_method == "mixed"


def test_ordinal_levels_declared_and_inferred(tmp_path: Path) -> None:
    labels, verdicts = hand_files(tmp_path)
    assert validate(labels, verdicts, scale="ordinal").agreement.levels == ["1", "2", "3"]  # type: ignore[union-attr]
    wide = validate(labels, verdicts, scale="ordinal", levels=(1, 5)).agreement
    assert wide.levels == ["1", "2", "3", "4", "5"]  # type: ignore[union-attr]


def test_judge_outside_declared_levels_names_the_value(tmp_path: Path) -> None:
    labels, verdicts = hand_files(tmp_path)
    with pytest.raises(InputError, match="3"):
        validate(labels, verdicts, scale="ordinal", levels=(1, 2))


@pytest.mark.parametrize("scale", ["binary", "nominal"])
def test_levels_rejected_for_other_scales(tmp_path: Path, scale: str) -> None:
    labels, verdicts = hand_files(tmp_path)
    with pytest.raises(InputError, match="levels"):
        validate(labels, verdicts, scale=scale, levels=(1, 5))  # type: ignore[arg-type]


@pytest.mark.parametrize("levels", [(5, 1), (3, 3)])
def test_levels_must_be_increasing(tmp_path: Path, levels: tuple[int, int]) -> None:
    labels, verdicts = hand_files(tmp_path)
    with pytest.raises(InputError, match="levels"):
        validate(labels, verdicts, scale="ordinal", levels=levels)


def test_unknown_scale_errors(tmp_path: Path) -> None:
    labels, verdicts = hand_files(tmp_path)
    with pytest.raises(InputError, match="scale"):
        validate(labels, verdicts, scale="pairwise")  # type: ignore[arg-type]


def test_nominal_card_with_judge_only_category(tmp_path: Path) -> None:
    human = ["safe"] * 5 + ["spam"] * 5
    judge = ["safe"] * 4 + ["unsafe"] + ["spam"] * 5
    labels, verdicts = write_scores(tmp_path, human, judge)
    card = validate(labels, verdicts, scale="nominal", bootstrap=200)
    assert card.label_kind == "nominal"
    assert card.agreement.levels == ["safe", "spam", "unsafe"]  # type: ignore[union-attr]
    assert card.agreement.weighted_kappa is None  # type: ignore[union-attr]
    assert card.agreement.confusion[0] == [4, 0, 1]  # type: ignore[union-attr]


def unversioned(text: str) -> str:
    """Replace the package version in card JSON so fixtures survive version bumps."""
    return text.replace(
        f'"judge_checker_version": "{__version__}"', '"judge_checker_version": "VERSION"'
    )


def test_default_scale_is_binary_and_unchanged() -> None:
    labels, verdicts = EXAMPLES / "labels.jsonl", EXAMPLES / "verdicts.jsonl"
    card = validate(labels, verdicts, fail_under_kappa=0.6)
    assert unversioned(card.to_json()) == (FIXTURES / "binary_card.json").read_text()
    assert card.to_markdown() == (FIXTURES / "binary_card.md").read_text()
    boot = validate(labels, verdicts, bootstrap=200, seed=3)
    assert unversioned(boot.to_json()) == (FIXTURES / "binary_card_bootstrap.json").read_text()


def test_bootstrap_default_per_scale(tmp_path: Path) -> None:
    labels, verdicts = hand_files(tmp_path)
    assert validate(EXAMPLES / "labels.jsonl", EXAMPLES / "verdicts.jsonl").bootstrap_resamples == 0
    assert validate(labels, verdicts, scale="ordinal").bootstrap_resamples == 1000
    zero = validate(labels, verdicts, scale="ordinal", bootstrap=0)
    assert zero.bootstrap_resamples == 0 and zero.interval_method == "analytic"


def test_ordinal_card_json_is_strict_and_round_trips(tmp_path: Path) -> None:
    labels, verdicts = write_scores(tmp_path, [3] * 8, [3] * 8)  # everything undefined
    card = validate(labels, verdicts, scale="ordinal")
    text = card.to_json()
    parsed = json.loads(text, parse_constant=reject)
    assert parsed["agreement"]["cohen_kappa"]["value"] is None
    assert JudgeCard.model_validate_json(text).to_json() == text


def test_card_json_is_deterministic(tmp_path: Path) -> None:
    labels, verdicts = hand_files(tmp_path)
    a = validate(labels, verdicts, scale="ordinal", seed=4).to_json()
    assert a == validate(labels, verdicts, scale="ordinal", seed=4).to_json()
    assert a != validate(labels, verdicts, scale="ordinal", seed=5).to_json()


def test_gate_uses_weighted_kappa_for_ordinal(tmp_path: Path) -> None:
    labels, verdicts = hand_files(tmp_path)
    exact = validate(labels, verdicts, scale="ordinal", fail_under_kappa=5 / 6)
    assert exact.gates[0].name == f"weighted_kappa >= {5 / 6!r}" and exact.gates[0].passed
    assert exact.gates[0].value == pytest.approx(5 / 6)
    assert not validate(labels, verdicts, scale="ordinal", fail_under_kappa=0.9).gates_passed
    assert validate(labels, verdicts, scale="ordinal", fail_under_kappa=0.8).gates_passed


def test_gate_with_undefined_weighted_kappa_fails(tmp_path: Path) -> None:
    labels, verdicts = write_scores(tmp_path, [3] * 8, [3] * 8)
    card = validate(labels, verdicts, scale="ordinal", fail_under_kappa=0.0)
    assert not card.gates_passed and math.isnan(card.gates[0].value)


def test_gate_uses_cohen_kappa_for_nominal(tmp_path: Path) -> None:
    labels, verdicts = write_scores(tmp_path, ["a"] * 5 + ["b"] * 5, ["a"] * 5 + ["b"] * 5)
    card = validate(labels, verdicts, scale="nominal", fail_under_kappa=0.9)
    assert card.gates[0].name == "cohen_kappa >= 0.9" and card.gates[0].passed


def test_ordinal_error_messages_have_file_and_line(tmp_path: Path) -> None:
    labels, verdicts = write_scores(tmp_path, [1, 2, "high"], [1, 2, 3])
    with pytest.raises(InputError, match=r"labels\.csv line 4: label 'high' is not a whole number"):
        validate(labels, verdicts, scale="ordinal")


def test_multi_annotator_ordinal_defaults_to_consensus(tmp_path: Path) -> None:
    _, verdicts = write_scores(tmp_path, [1, 2, 3], [1, 2, 3])
    multi = tmp_path / "multi.csv"
    multi.write_text("id,human_label_a,human_label_b\ni0,1,2\ni1,2,2\ni2,3,3\n")
    assert validate(multi, verdicts, scale="ordinal").annotator.startswith("consensus")
    assert validate(multi, verdicts, scale="ordinal", annotator="b").annotator == "b"
