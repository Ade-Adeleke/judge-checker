from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from judge_checker import InputError, load_verdicts
from judge_checker.errors import JudgeError
from judge_checker.judges.cache import VerdictCache
from judge_checker.judges.runner import RunResult, run_judge, save_verdicts
from judge_checker.models import Item, Verdict

ITEMS = [Item(id=name, output=name) for name in "abc"]


class Counting:
    """A judge object that records calls and can be told how to answer."""

    def __init__(
        self,
        answer: Callable[[Item, int], Any] | None = None,
        *,
        fingerprint: str | None = "fp",
        fail_on: set[str] | None = None,
    ) -> None:
        self.id = "j"
        self.params = {"temperature": 0}
        self.fingerprint = fingerprint
        self.calls: list[tuple[str, int]] = []
        self.fail_on = fail_on or set()
        self.answer = answer or (lambda item, sample: 1)

    def __call__(self, item: Item, *, sample_index: int = 0) -> Any:
        self.calls.append((item.id, sample_index))
        if item.id in self.fail_on:
            raise RuntimeError(f"cannot judge {item.id}")
        return self.answer(item, sample_index)


def test_verdict_order_and_counts(tmp_path: Path) -> None:
    judge = Counting()
    result = run_judge(judge, ITEMS, runs=2, cache=None)
    assert isinstance(result, RunResult)
    assert [(v.item_id, v.sample_index) for v in result.verdicts] == [
        ("a", 0),
        ("a", 1),
        ("b", 0),
        ("b", 1),
        ("c", 0),
        ("c", 1),
    ]
    assert (result.n_calls, result.n_cached) == (6, 0)
    assert result.judge_id == "j" and result.params == {"temperature": 0}
    assert all(v.judge_id == "j" for v in result.verdicts)


def test_second_run_is_served_from_the_cache(tmp_path: Path) -> None:
    with VerdictCache(tmp_path / "c.sqlite") as cache:
        judge = Counting()
        first = run_judge(judge, ITEMS, runs=2, cache=cache)
        judge.calls.clear()
        second = run_judge(judge, ITEMS, runs=2, cache=cache)
        assert (second.n_cached, second.n_calls) == (6, 0)
        assert judge.calls == []
        assert second.verdicts == first.verdicts


def test_resume_after_a_failure(tmp_path: Path) -> None:
    with VerdictCache(tmp_path / "c.sqlite") as cache:
        failing = Counting(fail_on={"c"})
        with pytest.raises(JudgeError) as caught:
            run_judge(failing, ITEMS, cache=cache)
        message = str(caught.value)
        assert "'c'" in message and "cache" in message
        assert len(cache) == 2
        healthy = Counting()
        result = run_judge(healthy, ITEMS, cache=cache)
        assert healthy.calls == [("c", 0)]
        assert (result.n_cached, result.n_calls) == (2, 1)


def test_more_runs_reuse_the_earlier_ones(tmp_path: Path) -> None:
    with VerdictCache(tmp_path / "c.sqlite") as cache:
        run_judge(Counting(), ITEMS, runs=1, cache=cache)
        result = run_judge(Counting(), ITEMS, runs=3, cache=cache)
        assert (result.n_cached, result.n_calls) == (3, 6)


def test_default_cache_is_used_and_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JUDGE_CHECKER_CACHE_DIR", str(tmp_path))
    first = run_judge(Counting(), ITEMS, runs=2)
    assert (tmp_path / "verdicts.sqlite").is_file() and first.n_cached == 0
    second = run_judge(Counting(), ITEMS, runs=2)
    assert second.n_cached == 6


def test_cache_none_never_touches_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JUDGE_CHECKER_CACHE_DIR", str(tmp_path))
    run_judge(Counting(), ITEMS, cache=None)
    assert list(tmp_path.iterdir()) == []


def test_unfingerprintable_judge_is_never_cached(tmp_path: Path) -> None:
    with VerdictCache(tmp_path / "c.sqlite") as cache:
        judge = Counting(fingerprint=None)
        with pytest.warns(UserWarning, match="not cached"):
            run_judge(judge, ITEMS, cache=cache)
            run_judge(judge, ITEMS, cache=cache)
        assert len(judge.calls) == 6 and len(cache) == 0


def test_broken_default_cache_warns_and_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("not a folder")
    monkeypatch.setenv("JUDGE_CHECKER_CACHE_DIR", str(blocker))
    with pytest.warns(UserWarning, match="cache"):
        result = run_judge(Counting(), ITEMS)
    assert len(result.verdicts) == 3 and result.n_cached == 0


def test_bad_arguments() -> None:
    with pytest.raises(InputError, match="runs"):
        run_judge(Counting(), ITEMS, runs=0, cache=None)
    with pytest.raises(InputError, match="runs"):
        run_judge(Counting(), ITEMS, runs=-1, cache=None)
    with pytest.raises(InputError, match="items"):
        run_judge(Counting(), [], cache=None)
    with pytest.raises(InputError, match="'a'"):
        run_judge(Counting(), [ITEMS[0], ITEMS[0]], cache=None)
    with pytest.raises(InputError, match="unknown label kind"):
        run_judge(Counting(), ITEMS, kind="triple", cache=None)


def test_a_bare_label_or_a_verdict_with_other_fields_is_fixed(tmp_path: Path) -> None:
    with VerdictCache(tmp_path / "c.sqlite") as cache:

        def odd(item: Item, sample: int) -> Any:
            if item.id == "a":
                return "pass"  # a bare label
            return Verdict(
                item_id="elsewhere", label="fail", sample_index=9, judge_id="other", raw="r"
            )

        result = run_judge(Counting(odd), ITEMS[:2], runs=2, cache=cache)
        assert [(v.item_id, v.sample_index, v.judge_id, v.label) for v in result.verdicts] == [
            ("a", 0, "j", 1),
            ("a", 1, "j", 1),
            ("b", 0, "j", 0),
            ("b", 1, "j", 0),
        ]
        assert result.verdicts[2].raw == "r"
        again = run_judge(Counting(odd), ITEMS[:2], runs=2, cache=cache)
        assert again.verdicts == result.verdicts and again.n_cached == 4


@pytest.mark.parametrize("bad", [None, "maybe", 7])
def test_unusable_answers_are_errors_and_not_cached(tmp_path: Path, bad: object) -> None:
    with VerdictCache(tmp_path / "c.sqlite") as cache:
        with pytest.raises(JudgeError, match="'a'"):
            run_judge(Counting(lambda item, sample: bad), ITEMS, cache=cache)
        assert len(cache) == 0


@pytest.mark.parametrize(
    ("kind", "labels"),
    [("binary", [1, 0, 1]), ("ordinal", [3, 5, 1]), ("nominal", ["cat", "dog", "cat"])],
)
def test_save_and_load_round_trip(tmp_path: Path, kind: str, labels: list[Any]) -> None:
    def answer(item: Item, sample: int) -> Any:
        label = labels["abc".index(item.id)]
        return Verdict(item_id=item.id, label=label, raw=f"raw-{item.id}", judge_id="j")

    result = run_judge(Counting(answer), ITEMS, runs=2, kind=kind, cache=None)
    path = tmp_path / "verdicts.jsonl"
    save_verdicts(result.verdicts, path)
    assert load_verdicts(path, kind=kind) == result.verdicts
    first = path.read_text().splitlines()[0]
    assert set(__import__("json").loads(first)) == {
        "id",
        "judge_label",
        "sample_index",
        "judge_id",
        "raw",
    }


def test_raw_is_left_out_when_missing(tmp_path: Path) -> None:
    path = tmp_path / "v.jsonl"
    save_verdicts([Verdict(item_id="a", label=1, judge_id="j")], path)
    assert "raw" not in path.read_text()
