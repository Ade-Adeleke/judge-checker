"""Reading a verdict out of an LLM judge's reply."""

from __future__ import annotations

import pytest

from judge_checker import InputError
from judge_checker.judges.parsing import ReplyError, parse_reply


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("pass", 1),
        ("  FAIL\n", 0),
        ("Verdict: pass", 1),
        ("The answer is correct.\nfail", 0),
        ("1", 1),
        ("0", 0),
        ("yes", 1),
        ("no", 0),
        ("true", 1),
        ("false", 0),
        ("**pass**", 1),
        ("pass.", 1),
    ],
)
def test_binary_accepts(text: str, expected: int) -> None:
    assert parse_reply(text, kind="binary") == expected


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("", "empty"),
        ("maybe", "no verdict"),
        ("pass or fail", "both"),
        ("this does not pass", "negat"),
        ("not fail", "negat"),
        ("I can't say", "no verdict"),
    ],
)
def test_binary_rejects(text: str, why: str) -> None:
    with pytest.raises(ReplyError, match=why):
        parse_reply(text, kind="binary")


def test_ordinal() -> None:
    assert parse_reply("4", kind="ordinal", levels=(1, 5)) == 4
    assert parse_reply("Score: 3/5", kind="ordinal", levels=(1, 5)) == 3
    with pytest.raises(ReplyError, match="range"):
        parse_reply("7", kind="ordinal", levels=(1, 5))
    with pytest.raises(ReplyError):
        parse_reply("3.5", kind="ordinal", levels=(1, 5))


def test_nominal() -> None:
    assert parse_reply("Dog", kind="nominal", labels=["cat", "dog"]) == "dog"
    with pytest.raises(ReplyError, match="cat, dog"):
        parse_reply("bird", kind="nominal", labels=["cat", "dog"])
    with pytest.raises(ReplyError, match="both|several"):
        parse_reply("cat or dog", kind="nominal", labels=["cat", "dog"])


@pytest.mark.parametrize(
    ("text", "expected"), [("A", "A"), ("b", "B"), ("tie", "tie"), ("Tie.", "tie")]
)
def test_pairwise_accepts(text: str, expected: str) -> None:
    assert parse_reply(text, kind="pairwise") == expected


def test_pairwise_rejects_both() -> None:
    with pytest.raises(ReplyError):
        parse_reply("A or B", kind="pairwise")


def test_pattern() -> None:
    pattern = r"VERDICT:\s*(\w+)"
    assert parse_reply("blah VERDICT: Pass", kind="binary", pattern=pattern) == 1
    with pytest.raises(ReplyError, match="did not match"):
        parse_reply("nothing here", kind="binary", pattern=pattern)
    with pytest.raises(InputError, match="capture group"):
        parse_reply("VERDICT: pass", kind="binary", pattern=r"VERDICT: \w+")


def test_long_reply_is_quoted_short() -> None:
    with pytest.raises(ReplyError) as info:
        parse_reply("x" * 500, kind="binary")
    assert "x" * 81 not in str(info.value)
