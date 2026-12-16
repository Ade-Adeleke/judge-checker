import json
import math
from pathlib import Path
from typing import Any

import pytest

from judge_checker import InputError, correct_pass_rate
from judge_checker.stats.correction import corrected_pass_rate

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def write(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def calibration(
    tmp_path: Path, tp: int = 90, fn: int = 10, fp: int = 20, tn: int = 80
) -> tuple[Path, Path]:
    """Calibration files whose counts are tp, fn, fp, tn (human then judge)."""
    cells = [("pass", "pass", tp), ("pass", "fail", fn), ("fail", "pass", fp), ("fail", "fail", tn)]
    labels: list[dict[str, Any]] = []
    verdicts: list[dict[str, Any]] = []
    for human, judge, count in cells:
        for _ in range(count):
            item = f"item-{len(labels) + 1:04d}"
            labels.append({"id": item, "human_label": human})
            verdicts.append({"id": item, "judge_label": judge})
    return write(tmp_path / "labels.jsonl", labels), write(tmp_path / "verdicts.jsonl", verdicts)


def make_test_file(tmp_path: Path, passes: int = 1200, n: int = 2000, **extra: Any) -> Path:
    rows = [
        {"id": f"test-{i:04d}", "judge_label": "pass" if i < passes else "fail", **extra}
        for i in range(n)
    ]
    return write(tmp_path / "test.jsonl", rows)


def test_matches_corrected_pass_rate_on_counts(tmp_path: Path) -> None:
    labels, verdicts = calibration(tmp_path)
    result = correct_pass_rate(labels, verdicts, make_test_file(tmp_path))
    assert result == corrected_pass_rate(90, 10, 20, 80, 1200, 2000)


def test_without_test_file_uses_the_calibration_set(tmp_path: Path) -> None:
    labels, verdicts = calibration(tmp_path)
    result = correct_pass_rate(labels, verdicts)
    assert result.test_is_calibration is True
    assert result == corrected_pass_rate(90, 10, 20, 80)


def test_missing_human_labels_are_dropped_and_counted(tmp_path: Path) -> None:
    labels, verdicts = calibration(tmp_path)
    rows = [json.loads(line) for line in labels.read_text().splitlines()]
    for row in rows[:3]:
        row["human_label"] = None
    write(labels, rows)
    result = correct_pass_rate(labels, verdicts, make_test_file(tmp_path))
    assert result.n_calibration == 197
    assert any("3 calibration items" in w for w in result.warnings)


def test_several_annotators_use_the_consensus_and_report_ties(tmp_path: Path) -> None:
    rows: list[dict[str, Any]] = []
    verdicts: list[dict[str, Any]] = []
    plan = [("pass", "pass")] * 5 + [("fail", "fail")] * 4 + [("pass", "fail")]  # last one ties
    for i, (a, b) in enumerate(plan):
        rows.append({"id": f"i{i}", "human_label_a": a, "human_label_b": b})
        verdicts.append({"id": f"i{i}", "judge_label": a})
    result = correct_pass_rate(
        write(tmp_path / "l.jsonl", rows), write(tmp_path / "v.jsonl", verdicts)
    )
    assert result.n_calibration == 9
    assert any("tied" in w for w in result.warnings)


def test_overlap_between_test_and_calibration_ids_warns(tmp_path: Path) -> None:
    labels, verdicts = calibration(tmp_path)
    rows = [json.loads(line) for line in make_test_file(tmp_path, 10, 20).read_text().splitlines()]
    rows[0]["id"] = "item-0001"
    result = correct_pass_rate(labels, verdicts, write(tmp_path / "t2.jsonl", rows))
    assert any("calibration item" in w and "independent" in w for w in result.warnings)


def test_several_judges_in_the_test_file_need_judge_id(tmp_path: Path) -> None:
    labels, verdicts = calibration(tmp_path)
    rows = []
    for judge, passes in (("a", 10), ("b", 15)):
        for i in range(20):
            rows.append(
                {"id": f"t-{i}", "judge_id": judge, "judge_label": "pass" if i < passes else "fail"}
            )
    test = write(tmp_path / "t.jsonl", rows)
    with pytest.raises(InputError, match=r"several judges.*judge_id="):
        correct_pass_rate(labels, verdicts, test)
    result = correct_pass_rate(labels, verdicts, test, judge_id="b")
    assert result.raw_pass_rate.value == pytest.approx(0.75)


def test_duplicate_ids_in_the_test_file_are_an_error(tmp_path: Path) -> None:
    labels, verdicts = calibration(tmp_path)
    rows = [{"id": "t1", "judge_label": "pass"}, {"id": "t1", "judge_label": "fail"}]
    with pytest.raises(InputError, match=r"t1.*t\.jsonl|t\.jsonl.*t1"):
        correct_pass_rate(labels, verdicts, write(tmp_path / "t.jsonl", rows))


def test_empty_test_file_is_an_error(tmp_path: Path) -> None:
    labels, verdicts = calibration(tmp_path)
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    with pytest.raises(InputError):
        correct_pass_rate(labels, verdicts, empty)


@pytest.mark.parametrize("scale", ["ordinal", "nominal", "pairwise"])
def test_non_binary_scale_is_an_error(tmp_path: Path, scale: str) -> None:
    labels, verdicts = calibration(tmp_path)
    with pytest.raises(InputError, match=r"ordinal and pairwise.*binary"):
        correct_pass_rate(labels, verdicts, scale=scale)  # type: ignore[arg-type]


def test_bad_options(tmp_path: Path) -> None:
    labels, verdicts = calibration(tmp_path)
    with pytest.raises(InputError, match="bootstrap"):
        correct_pass_rate(labels, verdicts, bootstrap=-1)
    with pytest.raises(InputError, match=r"\bci="):
        correct_pass_rate(labels, verdicts, ci=1.5)
    with pytest.raises(InputError, match=r"\bci="):
        correct_pass_rate(labels, verdicts, ci=95)
    with pytest.raises(InputError, match="min_youden"):
        correct_pass_rate(labels, verdicts, min_youden=1.0)


def test_a_labelled_item_without_a_calibration_verdict_is_an_error(tmp_path: Path) -> None:
    labels, verdicts = calibration(tmp_path)
    rows = verdicts.read_text().splitlines()[1:]
    verdicts.write_text("\n".join(rows) + "\n")
    with pytest.raises(InputError, match="item-0001"):
        correct_pass_rate(labels, verdicts)


def test_one_human_class_is_an_error_naming_the_class(tmp_path: Path) -> None:
    labels, verdicts = calibration(tmp_path, tp=50, fn=5, fp=0, tn=0)
    with pytest.raises(InputError, match="human-fail"):
        correct_pass_rate(labels, verdicts, make_test_file(tmp_path))


def test_bundled_example_correction_beats_the_raw_rate() -> None:
    result = correct_pass_rate(
        EXAMPLES / "corrected_labels.jsonl",
        EXAMPLES / "corrected_verdicts.jsonl",
        EXAMPLES / "corrected_test_verdicts.jsonl",
    )
    true_rate = 0.4
    assert abs(result.corrected.value - true_rate) < abs(result.raw_pass_rate.value - true_rate)
    assert result.corrected.ci_low <= true_rate <= result.corrected.ci_high
    assert not math.isnan(result.youden_j) and result.reliable


def with_judge(path: Path, judge: str) -> Path:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row["judge_id"] = judge
    return write(path, rows)


def test_a_test_file_from_a_different_judge_is_an_error(tmp_path: Path) -> None:
    labels, verdicts = calibration(tmp_path)
    with_judge(verdicts, "A")
    other = with_judge(make_test_file(tmp_path), "B")
    with pytest.raises(InputError, match=r"judge 'A'.*same judge|same judge.*judge 'A'"):
        correct_pass_rate(labels, verdicts, other)


def test_the_same_judge_in_both_files_is_accepted(tmp_path: Path) -> None:
    labels, verdicts = calibration(tmp_path)
    with_judge(verdicts, "A")
    same = with_judge(make_test_file(tmp_path), "A")
    assert correct_pass_rate(labels, verdicts, same).n_test == 2000


def test_a_test_file_without_judge_ids_is_accepted_for_a_named_judge(tmp_path: Path) -> None:
    labels, verdicts = calibration(tmp_path)
    with_judge(verdicts, "A")
    assert correct_pass_rate(labels, verdicts, make_test_file(tmp_path)).n_test == 2000


def test_test_file_with_several_judges_uses_the_calibration_judge(tmp_path: Path) -> None:
    labels, verdicts = calibration(tmp_path)
    with_judge(verdicts, "A")
    rows = []
    for judge, passes in (("A", 10), ("B", 15)):
        for i in range(20):
            rows.append(
                {"id": f"t-{i}", "judge_id": judge, "judge_label": "pass" if i < passes else "fail"}
            )
    result = correct_pass_rate(labels, verdicts, write(tmp_path / "t.jsonl", rows))
    assert result.raw_pass_rate.value == pytest.approx(0.5)


def test_a_test_file_with_only_repeat_runs_names_sample_index(tmp_path: Path) -> None:
    labels, verdicts = calibration(tmp_path)
    rows = [{"id": "t1", "sample_index": 1, "judge_label": "pass"}]
    with pytest.raises(InputError, match="sample_index 0"):
        correct_pass_rate(labels, verdicts, write(tmp_path / "t.jsonl", rows))


def test_test_items_without_a_first_run_are_left_out_and_counted(tmp_path: Path) -> None:
    labels, verdicts = calibration(tmp_path)
    rows = [
        {"id": "t1", "judge_label": "pass"},
        {"id": "t2", "judge_label": "fail"},
        {"id": "t3", "sample_index": 1, "judge_label": "pass"},
    ]
    result = correct_pass_rate(labels, verdicts, write(tmp_path / "t.jsonl", rows))
    assert result.n_test == 2
    assert any("1 test item has no sample_index 0" in w for w in result.warnings)


@pytest.mark.parametrize("scale", ["nominal", "ordinal", "pairwise"])
def test_scale_error_says_only_binary_is_supported(tmp_path: Path, scale: str) -> None:
    labels, verdicts = calibration(tmp_path)
    with pytest.raises(InputError, match="only binary"):
        correct_pass_rate(labels, verdicts, scale=scale)  # type: ignore[arg-type]


def test_public_names_are_in_api_all() -> None:
    from judge_checker import api

    assert {"validate", "correct_pass_rate"} <= set(api.__all__)


def test_overlap_warning_uses_singular_and_plural(tmp_path: Path) -> None:
    labels, verdicts = calibration(tmp_path)
    rows = [{"id": "item-0001", "judge_label": "pass"}, {"id": "t2", "judge_label": "fail"}]
    one = correct_pass_rate(labels, verdicts, write(tmp_path / "t.jsonl", rows))
    assert any("1 of the 2 test items is also a calibration item" in w for w in one.warnings)
    rows[1]["id"] = "item-0002"
    two = correct_pass_rate(labels, verdicts, write(tmp_path / "t2.jsonl", rows))
    assert any("2 of the 2 test items are also calibration items" in w for w in two.warnings)
