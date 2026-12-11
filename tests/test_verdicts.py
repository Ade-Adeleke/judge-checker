import json
from pathlib import Path

import numpy as np
import pytest

from judge_checker import InputError, LabelSet, Verdict, align_verdicts, load_verdicts


def labelset(ids: list[str]) -> LabelSet:
    return LabelSet(ids=ids, annotators=["human"], matrix=np.ones((len(ids), 1)), items=[])


def verdict(item_id: str, label: int, sample_index: int = 0) -> Verdict:
    return Verdict(item_id=item_id, label=label, judge_id="judge", sample_index=sample_index)


def test_load_verdicts_jsonl_and_csv(tmp_path: Path) -> None:
    j = tmp_path / "v.jsonl"
    j.write_text(
        "\n".join(
            json.dumps(r)
            for r in [{"id": "a", "judge_label": "pass"}, {"id": "b", "judge_label": 0}]
        )
    )
    c = tmp_path / "v.csv"
    c.write_text("id,judge_label\na,pass\nb,0\n")
    assert load_verdicts(j) == load_verdicts(c) == [verdict("a", 1), verdict("b", 0)]


def test_judge_id_argument_and_row_override(tmp_path: Path) -> None:
    p = tmp_path / "v.csv"
    p.write_text("id,judge_label,judge_id\na,1,\nb,0,other\n")
    vs = load_verdicts(p, judge_id="mine")
    assert [v.judge_id for v in vs] == ["mine", "other"]


def test_sample_index_and_raw_columns(tmp_path: Path) -> None:
    p = tmp_path / "v.csv"
    p.write_text("id,judge_label,sample_index,raw\na,1,2,PASS because\n")
    (v,) = load_verdicts(p)
    assert (v.sample_index, v.raw) == (2, "PASS because")


def test_blank_judge_label_errors_with_line(tmp_path: Path) -> None:
    p = tmp_path / "v.csv"
    p.write_text("id,judge_label\na,1\nb,\n")
    with pytest.raises(InputError, match=r"v\.csv line 3: .*judge"):
        load_verdicts(p)


def test_bad_judge_label_message(tmp_path: Path) -> None:
    p = tmp_path / "verdicts.csv"
    p.write_text("id,judge_label\na,1\nb,0\nc,yes\n")
    with pytest.raises(InputError, match=r"verdicts\.csv line 4: label 'yes' is not on the binary"):
        load_verdicts(p)


def test_bad_sample_index(tmp_path: Path) -> None:
    p = tmp_path / "v.csv"
    p.write_text("id,judge_label,sample_index\na,1,x\n")
    with pytest.raises(InputError, match=r"v\.csv line 2: .*sample_index"):
        load_verdicts(p)


def test_duplicate_id_sample_pair(tmp_path: Path) -> None:
    p = tmp_path / "v.csv"
    p.write_text("id,judge_label\na,1\na,0\n")
    with pytest.raises(InputError, match=r"line 3.*line 2"):
        load_verdicts(p)


def test_missing_judge_label_column_lists_found_columns(tmp_path: Path) -> None:
    p = tmp_path / "v.csv"
    p.write_text("id,verdict\na,1\n")
    with pytest.raises(InputError) as exc:
        load_verdicts(p)
    assert "judge_label" in str(exc.value) and "id, verdict" in str(exc.value)


def test_numeric_ids_match_labels(tmp_path: Path) -> None:
    p = tmp_path / "v.jsonl"
    p.write_text(json.dumps({"id": 7, "judge_label": 1}) + "\n")
    out = align_verdicts(labelset(["7"]), load_verdicts(p))
    np.testing.assert_array_equal(out, [1.0])


def test_align_orders_by_labels() -> None:
    out = align_verdicts(
        labelset(["a", "b", "c"]), [verdict("c", 0), verdict("a", 1), verdict("b", 1)]
    )
    np.testing.assert_array_equal(out, [1.0, 1.0, 0.0])


def test_align_ignores_extra_samples() -> None:
    out = align_verdicts(labelset(["a"]), [verdict("a", 1, 0), verdict("a", 0, 1)])
    np.testing.assert_array_equal(out, [1.0])


def test_align_missing_verdict_names_ids() -> None:
    ids = [f"id{i}" for i in range(8)]
    with pytest.raises(InputError) as exc:
        align_verdicts(labelset(ids), [verdict("id0", 1), verdict("id1", 1)])
    msg = str(exc.value)
    assert "6 labelled" in msg
    assert "id2" in msg and "id6" in msg and "id7" not in msg


def test_align_unknown_verdict_ids_error() -> None:
    with pytest.raises(InputError, match="ghost"):
        align_verdicts(labelset(["a"]), [verdict("a", 1), verdict("ghost", 0)])


def test_negative_sample_index_errors_with_line(tmp_path: Path) -> None:
    p = tmp_path / "v.csv"
    p.write_text("id,judge_label,sample_index\na,1,-1\n")
    with pytest.raises(InputError, match=r"v\.csv line 2: sample_index must be 0 or more"):
        load_verdicts(p)


def test_align_accepts_string_labels_on_hand_built_verdicts() -> None:
    v = Verdict(item_id="a", label="pass", judge_id="j")
    np.testing.assert_array_equal(align_verdicts(labelset(["a"]), [v]), [1.0])


@pytest.mark.parametrize("bad", [2, float("nan"), "yes"])
def test_align_rejects_off_scale_labels_naming_the_id(bad: object) -> None:
    v = Verdict(item_id="a", label=bad, judge_id="j")  # type: ignore[arg-type]
    with pytest.raises(InputError, match="'a'"):
        align_verdicts(labelset(["a"]), [v])
