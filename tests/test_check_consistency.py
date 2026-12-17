"""check_consistency: from a file, from verdicts, and end to end with a judge."""

from __future__ import annotations

from pathlib import Path

import pytest

import judge_checker
from judge_checker import (
    CallableJudge,
    Consistency,
    InputError,
    Item,
    Judge,
    JudgeError,
    RunResult,
    VerdictCache,
    api,
    check_consistency,
    load_verdicts,
    run_judge,
    save_verdicts,
)
from judge_checker.models import Verdict
from judge_checker.stats.consistency import consistency


def flips(item: Item, sample_index: int = 0) -> str:
    # items 0-2 are stable; items 3 and 4 change on the second run
    stable = int(item.id) < 3
    return "pass" if stable or sample_index != 1 else "fail"


def run_all(runs: int = 3) -> RunResult:
    items = [Item(id=str(n), output="x") for n in range(5)]
    return run_judge(CallableJudge(flips, id="f"), items, runs=runs, cache=None)


def test_from_a_stored_multi_run_file(tmp_path: Path) -> None:
    path = tmp_path / "v.jsonl"
    save_verdicts(run_all().verdicts, path)
    got = check_consistency(path)
    assert got == consistency(load_verdicts(path))


def test_from_a_list_of_verdicts() -> None:
    got = check_consistency(run_all().verdicts, bootstrap=0)
    assert isinstance(got, Consistency)
    assert got.flip_rate.value == pytest.approx(2 / 5)


def test_end_to_end_with_a_judge() -> None:
    got = check_consistency(run_all().verdicts, bootstrap=0)
    assert (got.n_items, got.runs, got.judge_id) == (5, 3, "f")
    assert got.flipped_ids == ["3", "4"]


def test_ci_is_validated_with_its_own_name() -> None:
    with pytest.raises(InputError, match=r"\bci="):
        check_consistency(run_all().verdicts, ci=95)


def test_judge_id_selects_a_judge_in_a_file(tmp_path: Path) -> None:
    mixed = [
        Verdict(item_id=v.item_id, label=v.label, sample_index=v.sample_index, judge_id=j)
        for j in ("a", "b")
        for v in run_all().verdicts
    ]
    path = tmp_path / "v.jsonl"
    save_verdicts(mixed, path)
    with pytest.raises(InputError, match="judge_id="):
        check_consistency(path)
    assert check_consistency(path, judge_id="b", bootstrap=0).judge_id == "b"


def test_ordinal_file_kind(tmp_path: Path) -> None:
    path = tmp_path / "v.jsonl"
    verdicts = [
        Verdict(item_id=i, label=lab, sample_index=s, judge_id="j")
        for i, labs in {"a": [1, 3], "b": [2, 2], "c": [5, 4]}.items()
        for s, lab in enumerate(labs)
    ]
    save_verdicts(verdicts, path)
    got = check_consistency(path, kind="ordinal", bootstrap=0)
    assert got.labels == ["1", "2", "3", "4", "5"]


def test_public_names() -> None:
    for name in (
        "Judge", "CallableJudge", "VerdictCache", "run_judge", "RunResult",
        "save_verdicts", "check_consistency", "Consistency", "JudgeError",
    ):  # fmt: skip
        assert name in judge_checker.__all__
        assert hasattr(judge_checker, name)
    assert {"validate", "correct_pass_rate", "check_consistency"} <= set(api.__all__)
    assert Judge is not None and JudgeError is not None and VerdictCache is not None
