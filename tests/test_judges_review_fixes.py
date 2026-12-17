"""Regression tests for the final review of the judges and consistency phase."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from judge_checker import (
    CallableJudge,
    InputError,
    Item,
    Verdict,
    VerdictCache,
    check_consistency,
    run_judge,
)
from judge_checker.judges.base import _fingerprint

ITEMS = [Item(id=n, output=n) for n in "abc"]


def test_second_connection_can_write_while_first_is_open(tmp_path: Path) -> None:
    path = tmp_path / "c.sqlite"
    first, second = VerdictCache(path), VerdictCache(path)
    first.put("k1", Verdict(item_id="a", label=1, judge_id="j"))  # no flush
    second.put("k2", Verdict(item_id="b", label=0, judge_id="j"))
    assert second.get("k1") is not None and first.get("k2") is not None
    first.close()
    second.close()


def test_unwritable_cache_warns_and_continues_with_the_default_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JUDGE_CHECKER_CACHE_DIR", str(tmp_path))
    conn = sqlite3.connect(tmp_path / "verdicts.sqlite")
    conn.execute("CREATE TABLE verdicts (key TEXT PRIMARY KEY, other TEXT)")
    conn.commit()
    conn.close()
    judge = CallableJudge(lambda item: 1, id="j", cache_key="v1")
    with pytest.warns(UserWarning, match="cache"):
        result = run_judge(judge, ITEMS)
    assert [v.label for v in result.verdicts] == [1, 1, 1]


def test_broken_explicit_cache_raises_input_error(tmp_path: Path) -> None:
    cache = VerdictCache(tmp_path / "c.sqlite")
    cache._conn.execute("DROP TABLE verdicts")  # type: ignore[union-attr]
    judge = CallableJudge(lambda item: 1, id="j", cache_key="v1")
    with pytest.raises(InputError, match="cache"):
        run_judge(judge, ITEMS, cache=cache)


def test_kind_is_part_of_the_key_and_of_run_judge(tmp_path: Path) -> None:
    def fn(item: Item) -> str:
        return "3"

    with VerdictCache(tmp_path / "c.sqlite") as cache:
        nominal = run_judge(CallableJudge(fn, id="j", kind="nominal"), ITEMS, cache=cache)
        ordinal = run_judge(CallableJudge(fn, id="j", kind="ordinal"), ITEMS, cache=cache)
    assert {v.label for v in nominal.verdicts} == {"3"}
    assert {v.label for v in ordinal.verdicts} == {3}
    assert ordinal.n_cached == 0


def test_run_judge_uses_the_judges_own_kind() -> None:
    judge = CallableJudge(lambda item: 3, id="j", kind="ordinal")
    assert {v.label for v in run_judge(judge, ITEMS, cache=None).verdicts} == {3}


def test_cached_labels_are_renormalised(tmp_path: Path) -> None:
    class Plain:
        id, params, fingerprint = "p", {}, "fp"

        def __call__(self, item: Item, *, sample_index: int = 0) -> str:
            return "3"

    with VerdictCache(tmp_path / "c.sqlite") as cache:
        run_judge(Plain(), ITEMS, kind="nominal", cache=cache)  # type: ignore[arg-type]
        again = run_judge(Plain(), ITEMS, kind="ordinal", cache=cache)  # type: ignore[arg-type]
    assert {v.label for v in again.verdicts} == {3}


def test_consistency_normalises_mixed_label_types() -> None:
    v = [
        Verdict(item_id="a", label=1, sample_index=0, judge_id="j"),
        Verdict(item_id="a", label="1", sample_index=1, judge_id="j"),
        Verdict(item_id="b", label="pass", sample_index=0, judge_id="j"),
        Verdict(item_id="b", label=1, sample_index=1, judge_id="j"),
    ]
    assert check_consistency(v, bootstrap=0).flip_rate.value == 0.0


def test_consistency_rejects_nan_labels() -> None:
    v = [
        Verdict(item_id=i, label=float("nan"), sample_index=s, judge_id="j")
        for i in "ab"
        for s in range(2)
    ]
    with pytest.raises(InputError, match="label"):
        check_consistency(v, bootstrap=0)


def test_fingerprint_is_stable_across_processes_for_nested_code() -> None:
    code = textwrap.dedent(
        """
        from judge_checker.judges.base import _fingerprint
        ns = {}
        exec("def f(item):\\n    return sum(1 for c in item.output if c == 'a')", ns)
        print(_fingerprint(ns["f"], None))
        """
    )
    runs = {
        subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        ).stdout
        for _ in range(2)
    }
    assert len(runs) == 1 and runs != {"None\n"}


def test_fingerprint_changes_when_nested_code_changes() -> None:
    ns1: dict[str, object] = {}
    ns2: dict[str, object] = {}
    exec("def f(x):\n    return [y + 1 for y in x]", ns1)
    exec("def f(x):\n    return [y + 2 for y in x]", ns2)
    assert _fingerprint(ns1["f"], None) != _fingerprint(ns2["f"], None)  # type: ignore[arg-type]
