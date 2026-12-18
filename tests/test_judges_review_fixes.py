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
    with VerdictCache(tmp_path / "c.sqlite") as cache:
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


def _judge() -> CallableJudge:
    return CallableJudge(lambda item: 1, id="j", cache_key="v1")


@pytest.mark.parametrize("runs", [2.0, True, "3"])
def test_runs_must_be_a_whole_number(runs: object) -> None:
    with pytest.raises(InputError, match="runs"):
        run_judge(_judge(), ITEMS, runs=runs, cache=None)  # type: ignore[arg-type]


def test_cache_must_be_a_cache_object(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="VerdictCache"):
        run_judge(_judge(), ITEMS, cache=str(tmp_path / "c.sqlite"))  # type: ignore[arg-type]


def test_judge_without_an_id_is_an_input_error() -> None:
    class NoId:
        def __call__(self, item: Item, *, sample_index: int = 0) -> int:
            return 1

    with pytest.raises(InputError, match="id"):
        run_judge(NoId(), ITEMS, cache=None)  # type: ignore[arg-type]


def test_uncacheable_judge_says_so(tmp_path: Path) -> None:
    import functools

    judge = CallableJudge(functools.partial(lambda x, item: 1, 0), id="p")
    assert judge.fingerprint is None
    with VerdictCache(tmp_path / "c.sqlite") as cache, pytest.warns(UserWarning, match="cache_key"):
        run_judge(judge, ITEMS, cache=cache)


def test_consistency_messages_for_empty_and_bad_arguments() -> None:
    from judge_checker.stats.consistency import consistency

    with pytest.raises(InputError, match="no verdicts"):
        consistency([])
    v = [Verdict(item_id=i, label=s, sample_index=s, judge_id="j") for i in "ab" for s in (0, 1)]
    with pytest.raises(InputError, match="bootstrap"):
        consistency(v, bootstrap=2.5)  # type: ignore[arg-type]


# --- phase 9 final review ---


def _ordinal_judge(**extra: object) -> object:
    from judge_checker import LLMJudge

    calls: list[int] = []

    def fake(**kwargs: object) -> object:
        calls.append(1)
        return {"choices": [{"message": {"content": "Score: 1"}}]}

    judge = LLMJudge(
        id="o", model="m", prompt="Rate {{output}}", kind="ordinal", levels=(1, 5),
        completion=fake, **extra,  # type: ignore[arg-type]
    )  # fmt: skip
    return judge, calls


def test_estimate_scale_defaults_to_the_judge_kind(tmp_path: Path) -> None:
    from judge_checker import estimate

    labels = tmp_path / "ord.jsonl"
    labels.write_text(
        "".join(
            f'{{"id": "i{n}", "output": "o{n}", "human_label": {1 + n % 5}}}\n' for n in range(10)
        ),
        encoding="utf-8",
    )
    judge, _ = _ordinal_judge()
    card = estimate(labels, judge, cache=None)  # type: ignore[arg-type]
    assert card.label_kind == "ordinal"


def test_estimate_scale_mismatch_fails_before_any_call() -> None:
    from judge_checker import estimate

    judge, calls = _ordinal_judge()
    with pytest.raises(InputError, match="ordinal"):
        estimate("examples/corrected_labels.jsonl", judge, scale="binary", cache=None)  # type: ignore[arg-type]
    assert calls == []


def test_parse_retry_respects_max_calls() -> None:
    from judge_checker import JudgeError, LLMJudge

    replies = iter(["hmm", "pass"] * 10)
    made: list[int] = []

    def fake(**kwargs: object) -> object:
        made.append(1)
        return {"choices": [{"message": {"content": next(replies)}}]}

    judge = LLMJudge(id="r", model="m", prompt="{{output}}", completion=fake)
    with pytest.raises(JudgeError, match="max_calls=3"):
        run_judge(judge, ITEMS, cache=None, max_calls=3)
    assert len(made) == 3


def test_provider_error_keeps_no_unscrubbed_context(monkeypatch: pytest.MonkeyPatch) -> None:
    from judge_checker import JudgeError, LLMJudge

    monkeypatch.setenv("JC_CTX_KEY", "sk-context-secret")

    def fake(**kwargs: object) -> object:
        raise RuntimeError("bad sk-context-secret")

    judge = LLMJudge(id="k", model="m", prompt="{{output}}", completion=fake)
    with pytest.raises(JudgeError) as info:
        judge(Item(id="a", output="x"))
    chain = [info.value.__cause__, info.value.__context__]
    assert all(c is None or "sk-context-secret" not in repr(c) for c in chain)
