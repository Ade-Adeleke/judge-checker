import json
from pathlib import Path

import numpy as np
import pytest

from judge_checker import InputError, load_labels


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def test_wide_single_annotator_jsonl(tmp_path: Path) -> None:
    p = write_jsonl(
        tmp_path / "labels.jsonl",
        [
            {"id": "a", "human_label": "pass"},
            {"id": "b", "human_label": "fail"},
            {"id": "c", "human_label": None},
        ],
    )
    ls = load_labels(p)
    assert ls.ids == ["a", "b", "c"]
    assert ls.annotators == ["human"]
    np.testing.assert_array_equal(ls.matrix, np.array([[1.0], [0.0], [np.nan]]))


def test_wide_builds_items_and_metadata(tmp_path: Path) -> None:
    p = write_jsonl(
        tmp_path / "labels.jsonl",
        [{"id": "a", "input": "q", "output": "o", "model": "m1", "human_label": 1}],
    )
    (item,) = load_labels(p).items
    assert (item.id, item.input, item.output) == ("a", "q", "o")
    assert item.metadata == {"model": "m1"}


def test_wide_without_output_has_no_items(tmp_path: Path) -> None:
    p = write_jsonl(tmp_path / "labels.jsonl", [{"id": "a", "human_label": 1}])
    assert load_labels(p).items == []


def test_wide_output_column_blank_value_errors(tmp_path: Path) -> None:
    p = tmp_path / "labels.csv"
    p.write_text("id,output,human_label\na,,pass\n")
    with pytest.raises(InputError, match=r"labels\.csv line 2: .*output"):
        load_labels(p)


def test_wide_multi_annotator_columns_csv(tmp_path: Path) -> None:
    p = tmp_path / "labels.csv"
    p.write_text("id,human_label_a,human_label_b\nx,pass,fail\ny,1,\n")
    ls = load_labels(p)
    assert ls.annotators == ["a", "b"]
    np.testing.assert_array_equal(ls.matrix, np.array([[1.0, 0.0], [1.0, np.nan]]))


def test_wide_ambiguous_label_columns(tmp_path: Path) -> None:
    p = tmp_path / "labels.csv"
    p.write_text("id,human_label,human_label_a\nx,1,1\n")
    with pytest.raises(InputError, match="both"):
        load_labels(p)


def test_no_label_column_message_lists_columns(tmp_path: Path) -> None:
    p = tmp_path / "labels.csv"
    p.write_text("id,output,score\nx,o,3\n")
    with pytest.raises(InputError) as exc:
        load_labels(p)
    msg = str(exc.value)
    assert "id, output, score" in msg and "human_label" in msg and "annotator" in msg


def test_long_shape_csv(tmp_path: Path) -> None:
    p = tmp_path / "labels.csv"
    p.write_text("id,annotator,label\nx,ann1,pass\nx,ann2,fail\ny,ann1,pass\n")
    ls = load_labels(p)
    assert ls.ids == ["x", "y"]
    assert ls.annotators == ["ann1", "ann2"]
    np.testing.assert_array_equal(ls.matrix, np.array([[1.0, 0.0], [1.0, np.nan]]))
    assert ls.items == []


def test_long_duplicate_pair_names_both_lines(tmp_path: Path) -> None:
    p = tmp_path / "labels.csv"
    p.write_text("id,annotator,label\nx,a,pass\nx,a,fail\n")
    with pytest.raises(InputError, match=r"line 3.*line 2"):
        load_labels(p)


def test_duplicate_id_wide_names_both_lines(tmp_path: Path) -> None:
    p = write_jsonl(
        tmp_path / "labels.jsonl",
        [{"id": "a", "human_label": 1}, {"id": "a", "human_label": 0}],
    )
    with pytest.raises(InputError, match=r"line 2.*line 1"):
        load_labels(p)


def test_numeric_ids_become_strings(tmp_path: Path) -> None:
    j = write_jsonl(tmp_path / "labels.jsonl", [{"id": 7, "human_label": 1}])
    c = tmp_path / "labels.csv"
    c.write_text("id,human_label\n7,1\n")
    assert load_labels(j).ids == ["7"]
    assert load_labels(c).ids == ["7"]


@pytest.mark.parametrize(
    "row", [{"human_label": 1}, {"id": "", "human_label": 1}, {"id": None, "human_label": 1}]
)
def test_missing_or_blank_id_errors_with_line(tmp_path: Path, row: dict[str, object]) -> None:
    p = write_jsonl(tmp_path / "labels.jsonl", [row])
    with pytest.raises(InputError, match=r"labels\.jsonl line 1: .*id"):
        load_labels(p)


def test_bad_label_error_has_filename_and_line(tmp_path: Path) -> None:
    p = write_jsonl(
        tmp_path / "labels.jsonl",
        [{"id": "a", "human_label": "pass"}, {"id": "b", "human_label": "yes"}],
    )
    with pytest.raises(InputError, match=r"labels\.jsonl line 2: label 'yes' is not on the binary"):
        load_labels(p)


def test_all_labels_missing_is_kept(tmp_path: Path) -> None:
    p = write_jsonl(
        tmp_path / "labels.jsonl",
        [{"id": "a", "human_label": None}, {"id": "b", "human_label": ""}],
    )
    ls = load_labels(p)
    assert ls.matrix.shape == (2, 1)
    assert np.isnan(ls.matrix).all()


def test_excel_csv_bom_crlf_loads(tmp_path: Path) -> None:
    p = tmp_path / "labels.csv"
    p.write_bytes(b"\xef\xbb\xbfid,human_label\r\na,Pass\r\nb,FAIL\r\n")
    ls = load_labels(p)
    assert ls.ids == ["a", "b"]
    np.testing.assert_array_equal(ls.matrix, np.array([[1.0], [0.0]]))
