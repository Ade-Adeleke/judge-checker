import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score

from judge_checker import (
    InputError,
    JudgeCard,
    align_verdicts,
    binary_agreement,
    load_labels,
    load_verdicts,
    validate,
)

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
LABELS, VERDICTS = EXAMPLES / "labels.jsonl", EXAMPLES / "verdicts.jsonl"


def write_files(
    tmp_path: Path, tp: int, fn: int, fp: int, tn: int, *, name: str = "d"
) -> tuple[Path, Path]:
    d = tmp_path / name
    d.mkdir(exist_ok=True)
    human = ["pass"] * (tp + fn) + ["fail"] * (fp + tn)
    judge = ["pass"] * tp + ["fail"] * fn + ["pass"] * fp + ["fail"] * tn
    (d / "labels.csv").write_text(
        "id,human_label\n" + "".join(f"i{k},{h}\n" for k, h in enumerate(human))
    )
    (d / "verdicts.csv").write_text(
        "id,judge_label\n" + "".join(f"i{k},{j}\n" for k, j in enumerate(judge))
    )
    return d / "labels.csv", d / "verdicts.csv"


def reject(token: str) -> None:
    raise AssertionError(f"non-strict JSON token {token}")


def test_example_card_matches_binary_agreement() -> None:
    card = validate(LABELS, VERDICTS)
    labels = load_labels(LABELS)
    judge = align_verdicts(labels, load_verdicts(VERDICTS))
    expected = binary_agreement(labels.matrix[:, 0], judge)
    assert card.agreement == expected
    keep = ~np.isnan(labels.matrix[:, 0])
    assert card.agreement.cohen_kappa.value == pytest.approx(
        cohen_kappa_score(labels.matrix[keep, 0], judge[keep]), abs=1e-12
    )


def test_card_metadata() -> None:
    card = validate(LABELS, VERDICTS, ci=0.9, seed=5)
    assert card.schema_version == "1"
    assert (card.labels_file, card.verdicts_file) == ("labels.jsonl", "verdicts.jsonl")
    assert card.n_items_labelled == 200
    assert (card.annotator, card.judge_id) == ("human", "judge")
    assert (card.ci_level, card.seed, card.interval_method) == (0.9, 5, "analytic")
    assert card.gates == [] and card.gates_passed


def test_card_json_is_strict_and_round_trips_with_undefined_stats(tmp_path: Path) -> None:
    labels, verdicts = write_files(tmp_path, 10, 0, 0, 0)  # everyone says pass: kappa undefined
    card = validate(labels, verdicts)
    assert math.isnan(card.agreement.cohen_kappa.value)
    text = card.to_json()
    parsed = json.loads(text, parse_constant=reject)
    assert parsed["agreement"]["cohen_kappa"]["value"] is None
    assert JudgeCard.model_validate_json(text).to_json() == text


def test_same_inputs_same_json(tmp_path: Path) -> None:
    spaced = tmp_path / "dir with spaces"
    spaced.mkdir()
    shutil.copy(LABELS, spaced / "labels.jsonl")
    shutil.copy(VERDICTS, spaced / "verdicts.jsonl")
    a = validate(LABELS, VERDICTS, bootstrap=200, seed=1).to_json()
    b = validate(LABELS, VERDICTS, bootstrap=200, seed=1).to_json()
    c = validate(
        spaced / "labels.jsonl", spaced / "verdicts.jsonl", bootstrap=200, seed=1
    ).to_json()
    assert a == b == c
    assert str(tmp_path) not in a


def test_bootstrap_card_is_seeded() -> None:
    a = validate(LABELS, VERDICTS, bootstrap=200, seed=1)
    assert (a.interval_method, a.bootstrap_resamples) == ("bootstrap", 200)
    assert a == validate(LABELS, VERDICTS, bootstrap=200, seed=1)
    assert a != validate(LABELS, VERDICTS, bootstrap=200, seed=2)


def multi_annotator_labels(tmp_path: Path) -> Path:
    p = tmp_path / "multi.csv"
    p.write_text(
        "id,human_label_a,human_label_b\n"
        + "".join(
            f"i{k},{'pass' if k % 2 else 'fail'},{'pass' if k % 3 else 'fail'}\n" for k in range(30)
        )
    )
    return p


def test_multi_annotator_defaults_to_consensus(tmp_path: Path) -> None:
    _, verdicts = write_files(tmp_path, 15, 0, 0, 15)
    card = validate(multi_annotator_labels(tmp_path), verdicts)
    assert card.annotator == "consensus (majority of 2 annotators: a, b)"
    assert card.human_agreement is not None


def test_annotator_selects_column(tmp_path: Path) -> None:
    _, verdicts = write_files(tmp_path, 15, 0, 0, 15)
    labels = multi_annotator_labels(tmp_path)
    card = validate(labels, verdicts, annotator="b")
    assert card.annotator == "b"
    expected = binary_agreement(
        load_labels(labels).matrix[:, 1],
        align_verdicts(load_labels(labels), load_verdicts(verdicts)),
    )
    assert card.agreement == expected


def test_unknown_annotator_lists_available(tmp_path: Path) -> None:
    _, verdicts = write_files(tmp_path, 15, 0, 0, 15)
    with pytest.raises(InputError, match=r"'zed'.*\ba\b.*\bb\b"):
        validate(multi_annotator_labels(tmp_path), verdicts, annotator="zed")


def test_judge_id_from_verdict_column(tmp_path: Path) -> None:
    labels, _ = write_files(tmp_path, 2, 0, 0, 2)
    v = tmp_path / "v.csv"
    v.write_text("id,judge_label,judge_id\n" + "".join(f"i{k},pass,gpt\n" for k in range(4)))
    assert validate(labels, v).judge_id == "gpt"


def test_several_judge_ids_error(tmp_path: Path) -> None:
    labels, _ = write_files(tmp_path, 2, 0, 0, 2)
    v = tmp_path / "v.csv"
    v.write_text("id,judge_label,judge_id\ni0,pass,x\ni1,pass,y\ni2,pass,x\ni3,pass,y\n")
    with pytest.raises(InputError, match=r"x.*y|y.*x"):
        validate(labels, v)


def test_judge_id_argument_overrides(tmp_path: Path) -> None:
    labels, verdicts = write_files(tmp_path, 2, 0, 0, 2)
    assert validate(labels, verdicts, judge_id="mine").judge_id == "mine"


@pytest.mark.parametrize(("threshold", "passed"), [(0.3, True), (0.4, True), (0.5, False)])
def test_gate_pass_fail_and_boundary(tmp_path: Path, threshold: float, passed: bool) -> None:
    labels, verdicts = write_files(tmp_path, 40, 10, 20, 30)  # kappa is 0.4
    card = validate(labels, verdicts, fail_under_kappa=threshold)
    (gate,) = card.gates
    assert gate.passed is passed and card.gates_passed is passed
    assert gate.threshold == threshold
    assert gate.value == pytest.approx(0.4)


def test_gate_with_undefined_kappa_fails(tmp_path: Path) -> None:
    labels, verdicts = write_files(tmp_path, 10, 0, 0, 0)
    card = validate(labels, verdicts, fail_under_kappa=0.0)
    assert not card.gates_passed
    assert math.isnan(card.gates[0].value)


@pytest.mark.parametrize("threshold", [1.5, -1.5, float("nan")])
def test_gate_threshold_out_of_range_errors(threshold: float) -> None:
    with pytest.raises(InputError, match="fail_under_kappa"):
        validate(LABELS, VERDICTS, fail_under_kappa=threshold)


def test_input_errors_pass_through(tmp_path: Path) -> None:
    bad = tmp_path / "labels.jsonl"
    bad.write_text('{"id": "a", "human_label": "pass"}\n{"id": "b", "human_label": "yes"}\n')
    with pytest.raises(InputError, match=r"labels\.jsonl line 2: label 'yes'"):
        validate(bad, VERDICTS)


def multi_judge_files(tmp_path: Path) -> tuple[Path, Path]:
    labels, _ = write_files(tmp_path, 3, 1, 1, 3)
    rows = []
    for k in range(8):
        human_pass = k < 4
        rows.append((f"i{k}", "A", "pass" if human_pass else "fail"))  # judge A is perfect
        rows.append((f"i{k}", "B", "pass"))  # judge B always passes
    v = tmp_path / "multi.csv"
    v.write_text("id,judge_label,judge_id\n" + "".join(f"{i},{lab},{j}\n" for i, j, lab in rows))
    return labels, v


def test_multi_judge_file_requires_choice(tmp_path: Path) -> None:
    labels, verdicts = multi_judge_files(tmp_path)
    with pytest.raises(InputError, match=r"A.*B") as exc:
        validate(labels, verdicts)
    assert "judge" in str(exc.value).lower()


def test_judge_id_selects_that_judges_rows(tmp_path: Path) -> None:
    labels, verdicts = multi_judge_files(tmp_path)
    a = validate(labels, verdicts, judge_id="A")
    b = validate(labels, verdicts, judge_id="B")
    assert a.judge_id == "A" and a.agreement.cohen_kappa.value == 1.0
    assert b.judge_id == "B" and b.agreement.specificity.value == 0.0


def test_unknown_judge_id_lists_available(tmp_path: Path) -> None:
    labels, verdicts = multi_judge_files(tmp_path)
    with pytest.raises(InputError, match=r"'Z'.*A.*B"):
        validate(labels, verdicts, judge_id="Z")


def test_gate_name_keeps_full_threshold_precision(tmp_path: Path) -> None:
    labels, verdicts = write_files(tmp_path, 40, 10, 20, 30)
    card = validate(labels, verdicts, fail_under_kappa=0.4000001)
    assert card.gates[0].name == "cohen_kappa >= 0.4000001"
    assert not card.gates[0].passed
