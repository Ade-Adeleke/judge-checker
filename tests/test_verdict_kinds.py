import json
from pathlib import Path

import numpy as np
import pytest

from judge_checker import InputError, LabelSet, Verdict, align_verdicts, load_verdicts
from judge_checker.io import category_names


def ordinal_labels(ids: list[str]) -> LabelSet:
    return LabelSet(
        ids=ids, annotators=["h"], matrix=np.full((len(ids), 1), 3.0), items=[], kind="ordinal"
    )


def nominal_labels(ids: list[str], categories: list[str]) -> LabelSet:
    return LabelSet(
        ids=ids,
        annotators=["h"],
        matrix=np.zeros((len(ids), 1)),
        items=[],
        kind="nominal",
        categories=categories,
    )


def verdict(item_id: str, label: int | str | float) -> Verdict:
    return Verdict(item_id=item_id, label=label, judge_id="j")


def test_load_ordinal_verdicts_csv_and_jsonl_agree(tmp_path: Path) -> None:
    j = tmp_path / "v.jsonl"
    j.write_text(
        "\n".join(
            json.dumps(r) for r in [{"id": "a", "judge_label": 4}, {"id": "b", "judge_label": "2"}]
        )
    )
    c = tmp_path / "v.csv"
    c.write_text("id,judge_label\na,4\nb,2.0\n")
    assert load_verdicts(j, kind="ordinal") == load_verdicts(c, kind="ordinal")
    assert [v.label for v in load_verdicts(c, kind="ordinal")] == [4, 2]


def test_ordinal_bad_verdict_has_file_and_line(tmp_path: Path) -> None:
    p = tmp_path / "verdicts.csv"
    p.write_text("id,judge_label\na,1\nb,2\nc,high\n")
    with pytest.raises(
        InputError, match=r"verdicts\.csv line 4: label 'high' is not a whole number"
    ):
        load_verdicts(p, kind="ordinal")


def test_nominal_verdicts_are_strings(tmp_path: Path) -> None:
    j = tmp_path / "v.jsonl"
    j.write_text(json.dumps({"id": "a", "judge_label": 1}) + "\n")
    c = tmp_path / "v.csv"
    c.write_text("id,judge_label\na,1\n")
    assert (
        load_verdicts(j, kind="nominal")[0].label
        == load_verdicts(c, kind="nominal")[0].label
        == "1"
    )


@pytest.mark.parametrize("kind", ["binary", "ordinal", "nominal"])
def test_blank_judge_label_still_errors_for_each_kind(tmp_path: Path, kind: str) -> None:
    p = tmp_path / "v.csv"
    p.write_text("id,judge_label\na,\n")
    with pytest.raises(InputError, match=r"v\.csv line 2: judge_label is empty"):
        load_verdicts(p, kind=kind)


def test_unknown_verdict_kind_errors(tmp_path: Path) -> None:
    p = tmp_path / "v.csv"
    p.write_text("id,judge_label\na,1\n")
    with pytest.raises(InputError, match="unknown label kind"):
        load_verdicts(p, kind="pairwise")


def test_category_names_adds_judge_only_categories_sorted() -> None:
    labels = nominal_labels(["1", "2", "3"], ["a", "b"])
    verdicts = [verdict("1", "b"), verdict("2", "z"), verdict("3", "c")]
    assert category_names(labels, verdicts) == ["a", "b", "c", "z"]


def test_category_names_empty_for_non_nominal() -> None:
    assert category_names(ordinal_labels(["1"]), [verdict("1", 3)]) == []


def test_align_ordinal_orders_by_labels_and_returns_numbers() -> None:
    out = align_verdicts(
        ordinal_labels(["a", "b", "c"]), [verdict("c", 1), verdict("a", 5), verdict("b", 3)]
    )
    np.testing.assert_array_equal(out, [5.0, 3.0, 1.0])


def test_align_ordinal_rejects_non_whole_hand_built_verdict() -> None:
    with pytest.raises(InputError, match="'a'"):
        align_verdicts(ordinal_labels(["a"]), [verdict("a", 2.5)])


def test_align_nominal_codes_include_judge_only_category() -> None:
    labels = nominal_labels(["1", "2"], ["a", "b"])
    verdicts = [verdict("1", "z"), verdict("2", "a")]
    names = category_names(labels, verdicts)
    out = align_verdicts(labels, verdicts)
    assert [names[int(c)] for c in out] == ["z", "a"]
    assert out[0] == 2.0


def test_align_nominal_matches_numeric_strings() -> None:
    labels = nominal_labels(["1", "2"], ["1", "2"])
    out = align_verdicts(labels, [verdict("1", 1), verdict("2", "2")])
    np.testing.assert_array_equal(out, [0.0, 1.0])


def test_align_binary_unchanged() -> None:
    ls = LabelSet(ids=["a", "b"], annotators=["h"], matrix=np.ones((2, 1)), items=[])
    out = align_verdicts(ls, [verdict("b", 0), verdict("a", 1)])
    np.testing.assert_array_equal(out, [1.0, 0.0])
