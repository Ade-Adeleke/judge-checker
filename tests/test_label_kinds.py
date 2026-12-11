import json
from pathlib import Path

import numpy as np
import pytest

from judge_checker import InputError, load_labels
from judge_checker.io import parse_nominal_label, parse_ordinal_label


@pytest.mark.parametrize("value", [3, "3", 3.0, " 4 ", "3.0"])
def test_parse_ordinal_accepts(value: object) -> None:
    assert parse_ordinal_label(value, where="f line 1") == int(float(str(value).strip()))


@pytest.mark.parametrize("value", [None, "", "  "])
def test_parse_ordinal_missing(value: object) -> None:
    assert parse_ordinal_label(value, where="f line 1") is None


@pytest.mark.parametrize("value", [2.5, "high", True, float("nan"), float("inf")])
def test_parse_ordinal_rejects(value: object) -> None:
    with pytest.raises(InputError, match="not a whole number"):
        parse_ordinal_label(value, where="labels.csv line 4")


def test_parse_ordinal_message_is_exact() -> None:
    with pytest.raises(InputError) as exc:
        parse_ordinal_label("high", where="labels.csv line 4")
    assert str(exc.value) == (
        "labels.csv line 4: label 'high' is not a whole number; "
        "ordinal labels must be whole numbers such as 1 to 5"
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [(" a ", "a"), (1, "1"), (1.0, "1"), (2.5, "2.5"), (True, "true"), (False, "false")],
)
def test_parse_nominal(value: object, expected: str) -> None:
    assert parse_nominal_label(value, where="f line 1") == expected


@pytest.mark.parametrize("value", [None, "", "   "])
def test_parse_nominal_missing(value: object) -> None:
    assert parse_nominal_label(value, where="f line 1") is None


@pytest.mark.parametrize("value", [[1], {}])
def test_parse_nominal_rejects_other_types(value: object) -> None:
    with pytest.raises(InputError, match="text or a number"):
        parse_nominal_label(value, where="f line 1")


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def test_ordinal_wide_jsonl(tmp_path: Path) -> None:
    p = write_jsonl(
        tmp_path / "labels.jsonl",
        [
            {"id": "a", "human_label": 5},
            {"id": "b", "human_label": "2"},
            {"id": "c", "human_label": None},
        ],
    )
    ls = load_labels(p, kind="ordinal")
    assert ls.kind == "ordinal" and ls.categories == []
    np.testing.assert_array_equal(ls.matrix, np.array([[5.0], [2.0], [np.nan]]))


def test_ordinal_long_csv(tmp_path: Path) -> None:
    p = tmp_path / "labels.csv"
    p.write_text("id,annotator,label\nx,a,3\nx,b,4\ny,a,1\n")
    ls = load_labels(p, kind="ordinal")
    np.testing.assert_array_equal(ls.matrix, np.array([[3.0, 4.0], [1.0, np.nan]]))


def test_ordinal_bad_label_has_file_and_line(tmp_path: Path) -> None:
    p = write_jsonl(
        tmp_path / "labels.jsonl",
        [{"id": "a", "human_label": 3}, {"id": "b", "human_label": "high"}],
    )
    with pytest.raises(InputError, match=r"labels\.jsonl line 2: label 'high' is not a whole"):
        load_labels(p, kind="ordinal")


def test_nominal_codes_follow_sorted_categories(tmp_path: Path) -> None:
    p = write_jsonl(
        tmp_path / "labels.jsonl",
        [{"id": str(i), "human_label": lab} for i, lab in enumerate(["b", "a", "c", "a"])],
    )
    ls = load_labels(p, kind="nominal")
    assert ls.kind == "nominal"
    assert ls.categories == ["a", "b", "c"]
    np.testing.assert_array_equal(ls.matrix[:, 0], [1.0, 0.0, 2.0, 0.0])


def test_nominal_json_int_and_csv_string_agree(tmp_path: Path) -> None:
    j = write_jsonl(tmp_path / "l.jsonl", [{"id": "a", "human_label": 1}])
    c = tmp_path / "l.csv"
    c.write_text("id,human_label\na,1\n")
    assert (
        load_labels(j, kind="nominal").categories
        == load_labels(c, kind="nominal").categories
        == ["1"]
    )


def test_nominal_multi_annotator_shares_categories(tmp_path: Path) -> None:
    p = tmp_path / "l.csv"
    p.write_text("id,human_label_a,human_label_b\nx,cat,dog\ny,dog,\n")
    ls = load_labels(p, kind="nominal")
    assert ls.categories == ["cat", "dog"]
    np.testing.assert_array_equal(ls.matrix, np.array([[0.0, 1.0], [1.0, np.nan]]))


def test_unknown_kind_errors(tmp_path: Path) -> None:
    p = write_jsonl(tmp_path / "l.jsonl", [{"id": "a", "human_label": 1}])
    with pytest.raises(InputError, match="binary.*ordinal.*nominal"):
        load_labels(p, kind="pairwise")


def test_binary_default_unchanged(tmp_path: Path) -> None:
    p = write_jsonl(tmp_path / "l.jsonl", [{"id": "a", "human_label": "pass"}])
    ls = load_labels(p)
    assert ls.kind == "binary" and ls.categories == []
    np.testing.assert_array_equal(ls.matrix, [[1.0]])
