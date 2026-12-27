import json
import math
from pathlib import Path

import numpy as np
import pytest

from judge_checker import validate
from judge_checker.card import JudgeCard
from judge_checker.errors import InputError
from judge_checker.stats.agreement import BinaryAgreement
from judge_checker.stats.categorical import CategoricalAgreement

HEADER = "id,human_label_a,human_label_b,human_label_c\n"
# a, b, c labels and the judge's verdict per item; consensus = majority
ROWS = [
    ("i0", "1", "1", "1", "1"),  # consensus 1, judge 1  -> tp
    ("i1", "0", "0", "0", "0"),  # consensus 0, judge 0  -> tn
    ("i2", "1", "1", "0", "0"),  # consensus 1, judge 0  -> fn
    ("i3", "0", "0", "1", "1"),  # consensus 0, judge 1  -> fp
    ("i4", "1", "0", "", "1"),  # tie
    ("i5", "", "", "", "0"),  # no labels
    ("i6", "1", "1", "", "1"),  # consensus 1, judge 1  -> tp
    ("i7", "0", "0", "", "0"),  # consensus 0, judge 0  -> tn
]


def write(tmp_path: Path, rows: list[tuple[str, ...]], header: str = HEADER) -> tuple[Path, Path]:
    labels, verdicts = tmp_path / "labels.csv", tmp_path / "verdicts.csv"
    labels.write_text(header + "".join(",".join(r[:-1]) + "\n" for r in rows))
    verdicts.write_text("id,judge_label\n" + "".join(f"{r[0]},{r[-1]}\n" for r in rows))
    return labels, verdicts


def test_consensus_used_when_several_annotators(tmp_path: Path) -> None:
    labels, verdicts = write(tmp_path, ROWS)
    card = validate(labels, verdicts)
    a = card.agreement
    assert isinstance(a, BinaryAgreement)
    assert (a.confusion.tp, a.confusion.fn, a.confusion.fp, a.confusion.tn) == (2, 1, 1, 2)
    assert a.confusion.n_excluded == 1  # only the item nobody labelled
    assert card.annotator == "consensus (majority of 3 annotators: a, b, c)"
    assert card.human_agreement is not None
    assert card.human_agreement.annotators == ["a", "b", "c"]
    assert "1 item where the annotators tied or disagreed was excluded." in a.warnings


def test_ties_are_counted_plural(tmp_path: Path) -> None:
    rows = [*ROWS, ("i8", "1", "0", "", "1"), ("i9", "0", "1", "", "0")]
    labels, verdicts = write(tmp_path, rows)
    card = validate(labels, verdicts)
    assert "3 items where the annotators tied or disagreed were excluded." in (
        card.agreement.warnings
    )


def test_unanimous_and_min_labels(tmp_path: Path) -> None:
    labels, verdicts = write(tmp_path, ROWS)
    una = validate(labels, verdicts, combine="unanimous")
    assert isinstance(una.agreement, BinaryAgreement)
    # i2 and i3 disagree, i4 ties: only i0, i1, i6, i7 stay
    assert una.agreement.confusion.tp + una.agreement.confusion.tn == 4
    assert una.annotator.startswith("consensus (unanimous of 3")
    two = validate(labels, verdicts, min_labels=3)
    assert isinstance(two.agreement, BinaryAgreement)
    assert (two.agreement.confusion.tp, two.agreement.confusion.tn) == (1, 1)
    assert any("fewer than 3 labels" in w for w in two.agreement.warnings)


def test_named_annotator_still_works(tmp_path: Path) -> None:
    labels, verdicts = write(tmp_path, ROWS)
    card = validate(labels, verdicts, annotator="b")
    only_b = tmp_path / "only_b"
    only_b.mkdir()
    rows_b = [(r[0], r[2], r[4]) for r in ROWS]
    single_labels, single_verdicts = write(only_b, rows_b, header="id,human_label\n")
    single = validate(single_labels, single_verdicts)
    assert card.annotator == "b"
    assert isinstance(card.agreement, BinaryAgreement)
    assert isinstance(single.agreement, BinaryAgreement)
    assert card.agreement.confusion == single.agreement.confusion
    assert card.agreement.cohen_kappa == single.agreement.cohen_kappa
    assert card.human_agreement is not None
    assert single.human_agreement is None


def test_single_annotator_card_has_no_human_block(tmp_path: Path) -> None:
    labels, verdicts = write(
        tmp_path, [(r[0], r[1], r[4]) for r in ROWS], header="id,human_label\n"
    )
    card = validate(labels, verdicts)
    assert card.human_agreement is None
    assert "human_agreement" not in json.loads(card.to_json())


def test_nothing_left_is_a_clear_error(tmp_path: Path) -> None:
    rows = [("i0", "1", "0", "", "1"), ("i1", "0", "1", "", "0")]
    labels, verdicts = write(tmp_path, rows)
    with pytest.raises(InputError, match=r"no item has a consensus label.*disagree on every"):
        validate(labels, verdicts)


def make_panel(tmp_path: Path, scale: str) -> tuple[Path, Path]:
    rng = np.random.default_rng(0)
    cats = ["safe", "spam", "unsafe"]
    rows = []
    for i in range(60):
        if scale == "ordinal":
            truth = int(rng.integers(1, 6))
            cells = [str(int(np.clip(truth + rng.integers(-1, 2), 1, 5))) for _ in range(3)]
            judge = str(int(np.clip(truth + rng.integers(-1, 2), 1, 5)))
        else:
            truth = int(rng.integers(0, 3))
            cells = [
                cats[truth] if rng.random() < 0.8 else cats[int(rng.integers(0, 3))]
                for _ in range(3)
            ]
            judge = cats[truth] if i % 7 else "other"
        rows.append((f"i{i}", *cells, judge))
    return write(tmp_path, rows)


def test_ordinal_multi(tmp_path: Path) -> None:
    labels, verdicts = make_panel(tmp_path, "ordinal")
    card = validate(labels, verdicts, scale="ordinal", fail_under_kappa=0.0)
    assert isinstance(card.agreement, CategoricalAgreement)
    assert card.human_agreement is not None
    assert card.human_agreement.ceiling_kappa == "weighted_kappa"
    assert card.gates[0].name.startswith("weighted_kappa")


@pytest.mark.parametrize("levels", [None, (1, 5)])
def test_ordinal_panel_uses_verdict_on_tied_item(
    tmp_path: Path, levels: tuple[int, int] | None
) -> None:
    rows = [
        ("i1", "1", "1", "1"),
        ("i2", "2", "2", "2"),
        ("i3", "3", "3", "3"),
        ("i4", "4", "4", "4"),
        ("i5", "1", "4", "5"),
    ]
    files = write(tmp_path, rows, header="id,human_label_a,human_label_b\n")
    card = validate(*files, scale="ordinal", levels=levels)
    assert card.agreement.percent_agreement.n == 4
    panel = card.human_agreement
    assert panel is not None and panel.judge_like_for_like is not None
    # Leaving either annotator out breaks the tie. The judge's quadratic kappas
    # on all five items are 1 - 16/20 and 1 - 1/17.
    assert panel.judge_like_for_like.value == pytest.approx((1 / 5 + 16 / 17) / 2)


def test_ordinal_panel_respects_declared_levels_on_tied_item(tmp_path: Path) -> None:
    rows = [("i1", "1", "1", "1"), ("i2", "2", "2", "2"), ("i3", "1", "5", "4")]
    files = write(tmp_path, rows, header="id,human_label_a,human_label_b\n")
    with pytest.raises(InputError, match="label 5"):
        validate(*files, scale="ordinal", levels=(1, 4))


def test_nominal_multi_with_judge_only_category(tmp_path: Path) -> None:
    labels, verdicts = make_panel(tmp_path, "nominal")
    card = validate(labels, verdicts, scale="nominal")
    assert isinstance(card.agreement, CategoricalAgreement)
    assert "other" in card.agreement.levels
    assert any("no human used" in w for w in card.agreement.warnings)
    assert card.human_agreement is not None
    assert card.human_agreement.ceiling_kappa == "cohen_kappa"


def test_json_round_trips_strict(tmp_path: Path) -> None:
    labels, verdicts = write(tmp_path, ROWS)
    card = validate(labels, verdicts)

    def reject(token: str) -> None:
        raise AssertionError(f"non-strict JSON token {token}")

    json.loads(card.to_json(), parse_constant=reject)
    again = JudgeCard.model_validate_json(card.to_json())
    assert again.human_agreement == card.human_agreement
    assert again == card


def test_interval_method_is_mixed_for_binary_with_human_block(tmp_path: Path) -> None:
    labels, verdicts = write(tmp_path, ROWS)
    card = validate(labels, verdicts)
    assert card.interval_method == "mixed"
    assert card.bootstrap_resamples == 0
    assert card.human_agreement is not None and card.human_agreement.n_resamples == 1000
    assert math.isfinite(card.human_agreement.ceiling.value)


def test_bad_options_before_reading_files() -> None:
    with pytest.raises(InputError, match="unknown rule"):
        validate("nope.csv", "nope2.csv", combine="median")  # type: ignore[arg-type]
    with pytest.raises(InputError, match="min_labels"):
        validate("nope.csv", "nope2.csv", min_labels=0)


def test_card_reports_judge_like_for_like_with_the_ceiling(tmp_path: Path) -> None:
    labels, verdicts = write(tmp_path, ROWS)
    card = validate(labels, verdicts)
    h = card.human_agreement
    assert h is not None and h.judge_like_for_like is not None
    assert h.judge_like_for_like.n == h.ceiling.n
    assert JudgeCard.model_validate_json(card.to_json()).human_agreement == h


def test_no_consensus_advice_fits_the_options_used(tmp_path: Path) -> None:
    rows = [("i0", "1", "0", "", "1"), ("i1", "0", "1", "", "0")]
    labels, verdicts = write(tmp_path, rows)
    with pytest.raises(InputError) as plain:
        validate(labels, verdicts)
    assert "disagree on every" in str(plain.value)
    assert "combine=" not in str(plain.value) and "min_labels" not in str(plain.value)
    with pytest.raises(InputError, match="majority"):
        validate(labels, verdicts, combine="unanimous")
    with pytest.raises(InputError, match="minimum number of labels"):
        validate(labels, verdicts, min_labels=3)


def test_option_errors_name_the_cli_flag() -> None:
    with pytest.raises(InputError, match="--min-labels"):
        validate("nope.csv", "nope2.csv", min_labels=0)
    with pytest.raises(InputError, match="--combine"):
        validate("nope.csv", "nope2.csv", combine="median")  # type: ignore[arg-type]


def test_combine_options_on_a_single_annotator_file_are_flagged(tmp_path: Path) -> None:
    labels, verdicts = write(
        tmp_path, [(r[0], r[1], r[4]) for r in ROWS], header="id,human_label\n"
    )
    plain = validate(labels, verdicts)
    assert not any("one annotator" in w for w in plain.agreement.warnings)
    flagged = validate(labels, verdicts, combine="unanimous", min_labels=2)
    assert any("one annotator" in w and "no effect" in w for w in flagged.agreement.warnings)
