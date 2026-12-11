from pathlib import Path

import numpy as np
import pytest

from judge_checker import align_verdicts, load_labels, load_verdicts
from judge_checker.errors import InputError
from judge_checker.io import PAIRWISE_LABELS, category_names, parse_pairwise_label

WHERE = "labels.jsonl line 2"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("A", "A"), ("a", "A"), (" B ", "B"), ("Tie", "tie"), ("TIE", "tie"), ("b", "B")],
)
def test_parse_pairwise_accepts(raw: str, expected: str) -> None:
    assert parse_pairwise_label(raw, where=WHERE) == expected


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_parse_pairwise_missing(raw: object) -> None:
    assert parse_pairwise_label(raw, where=WHERE) is None


@pytest.mark.parametrize("raw", ["draw", "both", "1", 1, 2.5, True])
def test_parse_pairwise_rejects(raw: object) -> None:
    with pytest.raises(InputError, match=r"labels.jsonl line 2.*A, B, tie"):
        parse_pairwise_label(raw, where=WHERE)


def test_constant() -> None:
    assert PAIRWISE_LABELS == ("A", "B", "tie")


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def test_load_labels_pairwise_wide_jsonl_and_csv(tmp_path: Path) -> None:
    jsonl = write(
        tmp_path,
        "l.jsonl",
        '{"id": "1", "human_label": "a"}\n{"id": "2", "human_label": "TIE"}\n'
        '{"id": "3", "human_label": null}\n{"id": "4", "human_label": "b"}\n',
    )
    csv = write(tmp_path, "l.csv", "id,human_label\n1,a\n2,TIE\n3,\n4,b\n")
    for path in (jsonl, csv):
        ls = load_labels(path, kind="pairwise")
        assert ls.kind == "pairwise" and ls.categories == ["A", "B", "tie"]
        assert ls.matrix[:, 0][[0, 1, 3]].tolist() == [0.0, 2.0, 1.0]
        assert np.isnan(ls.matrix[2, 0])


def test_category_never_used_still_has_three_categories(tmp_path: Path) -> None:
    ls = load_labels(write(tmp_path, "l.csv", "id,human_label\n1,a\n2,b\n"), kind="pairwise")
    assert ls.categories == ["A", "B", "tie"]


def test_load_labels_pairwise_long_and_several_annotators(tmp_path: Path) -> None:
    long = write(tmp_path, "long.csv", "id,annotator,label\n1,x,a\n1,y,b\n2,x,tie\n2,y,TIE\n")
    ls = load_labels(long, kind="pairwise")
    assert ls.annotators == ["x", "y"] and ls.matrix.tolist() == [[0.0, 1.0], [2.0, 2.0]]
    wide = write(tmp_path, "wide.csv", "id,human_label_x,human_label_y\n1,a,b\n2,tie,tie\n")
    assert load_labels(wide, kind="pairwise").matrix.tolist() == ls.matrix.tolist()


def test_bad_label_error_has_file_and_line(tmp_path: Path) -> None:
    path = write(tmp_path, "labels.csv", "id,human_label\n1,a\n2,draw\n")
    with pytest.raises(InputError, match=r"labels.csv line 3.*'draw'.*A, B, tie"):
        load_labels(path, kind="pairwise")


def test_load_verdicts_pairwise_and_align(tmp_path: Path) -> None:
    labels = load_labels(
        write(tmp_path, "l.csv", "id,human_label\n1,a\n2,b\n3,tie\n"), kind="pairwise"
    )
    verdicts = load_verdicts(
        write(tmp_path, "v.csv", "id,judge_label\n1,a\n2,B\n3,tie\n"), kind="pairwise"
    )
    assert align_verdicts(labels, verdicts).tolist() == [0.0, 1.0, 2.0]
    assert category_names(labels, verdicts) == ["A", "B", "tie"]
    with pytest.raises(InputError, match=r"v2.csv line 3.*draw"):
        load_verdicts(write(tmp_path, "v2.csv", "id,judge_label\n1,a\n2,draw\n"), kind="pairwise")


def test_unknown_kind_message_lists_pairwise(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="pairwise"):
        load_labels(write(tmp_path, "l.csv", "id,human_label\n1,a\n"), kind="triple")


def test_boolean_label_error_is_json_flavoured() -> None:
    with pytest.raises(InputError) as err:
        parse_pairwise_label(True, where=WHERE)
    assert "true" in str(err.value) and "True" not in str(err.value)
