"""Nominal labels where one label contains another."""

from __future__ import annotations

from typing import Any

import pytest

from judge_checker import Item, JudgeError, LLMJudge
from judge_checker.judges.parsing import ReplyError, parse_reply

LABELS = ["correct", "partially correct", "incorrect"]


def read(reply: str, labels: list[str] | None = None) -> object:
    def completion(**kwargs: Any) -> dict[str, Any]:
        return {"choices": [{"message": {"content": reply}}]}

    judge = LLMJudge(
        id="demo",
        model="any",
        prompt="Classify {{output}}",
        kind="nominal",
        labels=LABELS if labels is None else labels,
        completion=completion,  # type: ignore[arg-type]
    )
    return judge(Item(id="a", output="4")).label


@pytest.mark.parametrize(
    ("reply", "labels", "expected"),
    [
        ("partially correct", LABELS, "partially correct"),
        ("Verdict: **Partially Correct**", LABELS, "partially correct"),
        ("correct", LABELS, "correct"),
        ("New York", ["New York", "York"], "New York"),
        ("science fiction", ["science", "science fiction", "fiction"], "science fiction"),
        ("not safe", ["safe", "not safe"], "not safe"),
        ("C++", ["C", "C++"], "C++"),
    ],
)
def test_longer_label_containing_another_label(
    reply: str, labels: list[str], expected: str
) -> None:
    assert read(reply, labels) == expected


@pytest.mark.parametrize(
    "reply",
    [
        "partially correct or correct",
        "correct, not partially correct",
        "not partially correct",
    ],
)
def test_separate_or_negated_labels_stay_unreadable(reply: str) -> None:
    with pytest.raises(ReplyError):
        parse_reply(reply, kind="nominal", labels=LABELS)
    with pytest.raises(JudgeError):
        read(reply)
