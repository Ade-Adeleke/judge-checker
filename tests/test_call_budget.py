"""max_calls and plan_calls: cost control for judges that cost money."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from judge_checker import InputError, Item, JudgeError, VerdictCache, run_judge
from judge_checker.judges.runner import plan_calls

ITEMS = [Item(id=n, output=n) for n in "abc"]


class Counting:
    def __init__(self, *, fingerprint: str | None = "fp", per_call: int = 0) -> None:
        self.id = "j"
        self.params: dict[str, Any] = {}
        self.fingerprint = fingerprint
        self.calls: list[tuple[str, int]] = []
        self.per_call = per_call
        if per_call:
            self.calls_made = 0

    def __call__(self, item: Item, *, sample_index: int = 0) -> int:
        self.calls.append((item.id, sample_index))
        if self.per_call:
            self.calls_made += self.per_call
        return 1


def test_max_calls_stops_before_the_next_call(tmp_path: Path) -> None:
    judge = Counting()
    with VerdictCache(tmp_path / "c.sqlite") as cache:
        with pytest.raises(JudgeError, match=r"max_calls=4"):
            run_judge(judge, ITEMS, runs=2, cache=cache, max_calls=4)
        assert len(judge.calls) == 4
        assert len(cache) == 4


def test_rerun_with_a_larger_cap_resumes(tmp_path: Path) -> None:
    judge = Counting()
    with VerdictCache(tmp_path / "c.sqlite") as cache:
        with pytest.raises(JudgeError, match="continues"):
            run_judge(judge, ITEMS, runs=2, cache=cache, max_calls=4)
        result = run_judge(judge, ITEMS, runs=2, cache=cache, max_calls=10)
    assert len(result.verdicts) == 6
    assert len(judge.calls) == 6
    assert result.n_cached == 4


def test_cached_calls_do_not_count(tmp_path: Path) -> None:
    judge = Counting()
    with VerdictCache(tmp_path / "c.sqlite") as cache:
        run_judge(judge, ITEMS, cache=cache)
        assert run_judge(judge, ITEMS, cache=cache, max_calls=0).n_cached == 3


def test_without_a_cache_the_message_has_no_resume_advice() -> None:
    with pytest.raises(JudgeError) as info:
        run_judge(Counting(), ITEMS, cache=None, max_calls=1)
    assert "cache" not in str(info.value)


@pytest.mark.parametrize("cap", [-1, 2.5, True, "3"])
def test_max_calls_validation(cap: object) -> None:
    with pytest.raises(InputError, match="max_calls"):
        run_judge(Counting(), ITEMS, cache=None, max_calls=cap)  # type: ignore[arg-type]


def test_call_counter_attribute() -> None:
    judge = Counting(per_call=2)  # every judge call costs two provider calls
    with pytest.raises(JudgeError, match="stopped after 4"):
        run_judge(judge, ITEMS, cache=None, max_calls=4)
    assert len(judge.calls) == 2


def test_plan_calls(tmp_path: Path) -> None:
    judge = Counting()
    with VerdictCache(tmp_path / "c.sqlite") as cache:
        run_judge(judge, ITEMS[:1], runs=2, cache=cache)
        assert plan_calls(judge, ITEMS, runs=2, cache=cache) == (6, 2)
    assert plan_calls(judge, ITEMS, runs=2, cache=None) == (6, 0)
    with VerdictCache(tmp_path / "c.sqlite") as cache:
        assert plan_calls(Counting(fingerprint=None), ITEMS, runs=2, cache=cache) == (6, 0)


def test_plan_calls_with_the_default_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JUDGE_CHECKER_CACHE_DIR", str(tmp_path))
    run_judge(Counting(), ITEMS)
    assert plan_calls(Counting(), ITEMS) == (3, 3)
