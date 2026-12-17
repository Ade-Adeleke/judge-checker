from typing import Any

import pytest

from judge_checker import InputError
from judge_checker.errors import JudgeError
from judge_checker.io import parse_label
from judge_checker.judges import CallableJudge, Judge
from judge_checker.models import Item, Verdict

ITEM = Item(id="a", output="x")


def test_callable_judge_returns_a_verdict() -> None:
    verdict = CallableJudge(lambda item: "pass", id="j")(ITEM)
    assert verdict == Verdict(item_id="a", label=1, judge_id="j", sample_index=0)
    assert verdict.raw is None


def test_labels_are_normalised_for_the_kind() -> None:
    for value in (True, "PASS", 1, "1", 1.0):
        assert CallableJudge(lambda item, v=value: v, id="j")(ITEM).label == 1
    for value in (False, "fail", 0, "0"):
        assert CallableJudge(lambda item, v=value: v, id="j")(ITEM).label == 0
    for value in (3, "3", 3.0):
        assert CallableJudge(lambda item, v=value: v, id="j", kind="ordinal")(ITEM).label == 3
    assert CallableJudge(lambda item: "  cat ", id="j", kind="nominal")(ITEM).label == "cat"
    bad = CallableJudge(lambda item: "maybe", id="j")
    with pytest.raises(JudgeError) as caught:
        bad(ITEM)
    message = str(caught.value)
    assert "'a'" in message and "maybe" in message and "pass/fail" in message


def test_fn_may_return_a_verdict() -> None:
    def fn(item: Item) -> Verdict:
        return Verdict(item_id="a", label="pass", raw="thinking...", judge_id="other")

    verdict = CallableJudge(fn, id="j")(ITEM, sample_index=2)
    assert (verdict.label, verdict.raw, verdict.judge_id, verdict.sample_index) == (
        1,
        "thinking...",
        "j",
        2,
    )


def test_sample_index_is_passed_only_when_accepted() -> None:
    def f(item: Item, sample_index: int) -> int:
        return sample_index % 2

    judge = CallableJudge(f, id="j")
    assert [judge(ITEM, sample_index=i).label for i in range(4)] == [0, 1, 0, 1]

    def g(item: Item) -> int:
        return 1

    assert CallableJudge(g, id="j")(ITEM, sample_index=3).label == 1

    seen: list[Any] = []

    def h(item: Item, **kwargs: Any) -> int:
        seen.append(kwargs)
        return 1

    CallableJudge(h, id="j")(ITEM, sample_index=5)
    assert seen == [{"sample_index": 5}]


def test_fn_exception_becomes_judge_error() -> None:
    def boom(item: Item) -> int:
        raise ValueError("boom")

    with pytest.raises(JudgeError) as caught:
        CallableJudge(boom, id="j")(ITEM)
    message = str(caught.value)
    assert all(part in message for part in ("'j'", "'a'", "sample 0", "boom"))
    assert isinstance(caught.value.__cause__, ValueError)


def test_none_label_is_an_error() -> None:
    with pytest.raises(JudgeError, match="'a'"):
        CallableJudge(lambda item: None, id="j")(ITEM)


def test_params_and_kind_are_exposed() -> None:
    params = {"temperature": 0}
    judge = CallableJudge(lambda item: 1, "j", params=params)
    assert judge.params == {"temperature": 0} and judge.params is not params
    assert judge.kind == "binary"
    assert CallableJudge(lambda item: 1, "j").params == {}


def judge_a(item: Item) -> int:
    return 1


def judge_b(item: Item) -> int:
    return 0


judge_a.__qualname__ = judge_b.__qualname__ = "judge"


def test_fingerprint_changes_with_the_function_body() -> None:
    a1, a2 = CallableJudge(judge_a, "j"), CallableJudge(judge_a, "j")
    b = CallableJudge(judge_b, "j")
    assert a1.fingerprint is not None and a1.fingerprint == a2.fingerprint
    assert b.fingerprint is not None and b.fingerprint != a1.fingerprint
    assert CallableJudge(judge_a, "j", cache_key="v2").fingerprint == "v2"
    assert CallableJudge(judge_b, "j", cache_key="v2").fingerprint == "v2"


def test_uninspectable_callable_has_no_fingerprint() -> None:
    class Callish:
        def __call__(self, item: Item) -> int:
            return 1

    assert CallableJudge(Callish(), "j").fingerprint is None
    assert CallableJudge(Callish(), "j", cache_key="x").fingerprint == "x"
    assert CallableJudge(len, "j", kind="ordinal").fingerprint is None


def test_judge_protocol() -> None:
    assert isinstance(CallableJudge(lambda item: 1, "j"), Judge)
    assert not isinstance(object(), Judge)


def test_parse_label_public() -> None:
    assert parse_label("binary", "Pass", where="x") == 1
    assert parse_label("ordinal", "4", where="x") == 4
    with pytest.raises(InputError, match="label is required"):
        parse_label("binary", "", where="x")
    with pytest.raises(InputError, match="unknown label kind"):
        parse_label("triple", "a", where="x")


def test_pairwise_kind_and_unknown_kind() -> None:
    assert CallableJudge(lambda item: "a", "j", kind="pairwise")(ITEM).label == "A"
    with pytest.raises(InputError, match="unknown label kind"):
        CallableJudge(lambda item: 1, "j", kind="triple")
