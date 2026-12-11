import json
from pathlib import Path

import pytest
from sklearn.metrics import cohen_kappa_score

from judge_checker import validate
from judge_checker.card import JudgeCard
from judge_checker.errors import InputError
from judge_checker.stats.categorical import CategoricalAgreement

FIXTURES = Path(__file__).resolve().parent / "fixtures"
HUMAN = ["A", "A", "A", "B", "B", "B", "tie", "tie", "A", "B"]
JUDGE = ["A", "A", "B", "B", "B", "tie", "tie", "A", "A", "B"]


def write(tmp_path: Path, human: list[str], judge: list[str]) -> tuple[Path, Path]:
    labels, verdicts = tmp_path / "labels.csv", tmp_path / "verdicts.csv"
    labels.write_text("id,human_label\n" + "".join(f"i{k},{h}\n" for k, h in enumerate(human)))
    verdicts.write_text("id,judge_label\n" + "".join(f"i{k},{j}\n" for k, j in enumerate(judge)))
    return labels, verdicts


def test_hand_checked_pairwise_card(tmp_path: Path) -> None:
    card = validate(*write(tmp_path, HUMAN, JUDGE), scale="pairwise")
    a = card.agreement
    assert card.label_kind == "pairwise"
    assert isinstance(a, CategoricalAgreement)
    assert a.levels == ["A", "B", "tie"] and a.scale == "nominal"
    assert a.confusion == [[3, 1, 0], [0, 3, 1], [1, 0, 1]]
    assert a.weighted_kappa is None
    expected = cohen_kappa_score(HUMAN, JUDGE, labels=["A", "B", "tie"])
    assert a.cohen_kappa.value == pytest.approx(expected)


def test_unused_category_keeps_three_levels(tmp_path: Path) -> None:
    human, judge = ["A", "B", "A", "B", "A", "B"], ["A", "B", "B", "B", "A", "A"]
    card = validate(*write(tmp_path, human, judge), scale="pairwise")
    assert isinstance(card.agreement, CategoricalAgreement)
    assert card.agreement.levels == ["A", "B", "tie"]
    assert len(card.agreement.confusion) == 3
    assert card.agreement.cohen_kappa.value == pytest.approx(cohen_kappa_score(human, judge))


def test_judge_value_outside_set_names_item(tmp_path: Path) -> None:
    labels, verdicts = write(tmp_path, ["A", "B"], ["A", "B"])
    verdicts.write_text("id,judge_label\ni0,A\ni1,draw\n")
    with pytest.raises(InputError, match=r"verdicts.csv line 3.*draw"):
        validate(labels, verdicts, scale="pairwise")


def test_levels_with_pairwise_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="levels"):
        validate(*write(tmp_path, HUMAN, JUDGE), scale="pairwise", levels=(1, 3))


def test_gate_is_cohen_kappa(tmp_path: Path) -> None:
    card = validate(*write(tmp_path, HUMAN, JUDGE), scale="pairwise", fail_under_kappa=0.1)
    assert card.gates[0].name.startswith("cohen_kappa >=")


def test_several_annotators_pairwise(tmp_path: Path) -> None:
    rows = [("i0", "A", "B", "tie", "A")] + [(f"j{k}", "A", "A", "B", "A") for k in range(8)]
    labels, verdicts = tmp_path / "l.csv", tmp_path / "v.csv"
    labels.write_text(
        "id,human_label_x,human_label_y,human_label_z\n"
        + "".join(",".join(r[:4]) + "\n" for r in rows)
    )
    verdicts.write_text("id,judge_label\n" + "".join(f"{r[0]},{r[4]}\n" for r in rows))
    card = validate(labels, verdicts, scale="pairwise")
    assert any("1 item where the annotators tied or disagreed was excluded." in w
               for w in card.agreement.warnings)  # fmt: skip
    assert card.human_agreement is not None
    assert card.human_agreement.ceiling_kappa == "cohen_kappa"


def test_json_round_trips_strict_and_old_cards_still_load(tmp_path: Path) -> None:
    def reject(token: str) -> None:
        raise AssertionError(f"non-strict JSON token {token}")

    card = validate(*write(tmp_path, HUMAN, JUDGE), scale="pairwise")
    json.loads(card.to_json(), parse_constant=reject)
    assert JudgeCard.model_validate_json(card.to_json()) == card
    for fixture in FIXTURES.glob("*.json"):
        JudgeCard.model_validate_json(fixture.read_text())


def test_markdown_labels_pairwise_rows(tmp_path: Path) -> None:
    md = validate(*write(tmp_path, HUMAN, JUDGE), scale="pairwise").to_markdown()
    assert "| Human A |" in md and "Judge tie" in md and "Weighted kappa" not in md
