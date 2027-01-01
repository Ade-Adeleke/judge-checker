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


# Isolated fixtures so a longer containing label cannot hide a hyphen or spacing miss.
_PARTIAL = ["correct", "partially correct", "incorrect"]
_YORK = ["York", "New York"]
_TOPIC = ["topic", "off-topic"]
_TOXIC = ["toxic", "non toxic"]
_COMPLIANT = ["compliant", "violation"]


@pytest.mark.parametrize(
    ("reply", "labels", "expected"),
    [
        ("partially-correct", _PARTIAL, "partially correct"),
        ("partially  correct", _PARTIAL, "partially correct"),
        ("partially\u00a0correct", _PARTIAL, "partially correct"),
        ("partially\u2010correct", _PARTIAL, "partially correct"),
        ("partially\u2011correct", _PARTIAL, "partially correct"),
        ("New-York", _YORK, "New York"),
        ("off topic", _TOPIC, "off-topic"),
        ("non-toxic", _TOXIC, "non toxic"),
    ],
)
def test_nominal_reads_hyphen_and_space_variants(
    reply: str, labels: list[str], expected: str
) -> None:
    assert parse_reply(reply, kind="nominal", labels=labels) == expected


@pytest.mark.parametrize(
    "reply",
    ["non-compliant", "non\u2011compliant", "non--compliant", "compliant-ish"],
)
def test_nominal_hyphen_joined_word_is_not_a_label(reply: str) -> None:
    with pytest.raises(ReplyError, match="hyphen"):
        parse_reply(reply, kind="nominal", labels=_COMPLIANT)


def test_nominal_hyphenated_label_matches_when_declared() -> None:
    labels = ["non-compliant", "compliant", "violation"]
    assert parse_reply("non-compliant", kind="nominal", labels=labels) == "non-compliant"
    assert parse_reply("Verdict: non-compliant", kind="nominal", labels=labels) == "non-compliant"


@pytest.mark.parametrize(
    ("reply", "labels", "expected"),
    [
        ("Grade: A - good", ["good", "poor"], "good"),
        ("correct - the answer matches", ["correct", "incorrect"], "correct"),
        ("Verdict: correct — matches rubric", ["correct", "incorrect"], "correct"),
    ],
)
def test_nominal_spaced_punctuation_dash_still_parses(
    reply: str, labels: list[str], expected: str
) -> None:
    assert parse_reply(reply, kind="nominal", labels=labels) == expected


@pytest.mark.parametrize(
    "labels",
    [
        ["non-toxic", "non toxic"],
        ["partially correct", "partially  correct"],
        ["off-topic", "off\u2011topic"],
    ],
)
def test_nominal_colliding_labels_are_an_input_error(labels: list[str]) -> None:
    with pytest.raises(InputError, match="spaces or hyphens"):
        parse_reply("anything", kind="nominal", labels=labels)


def test_nominal_mostly_correct_is_not_fuzzy_matched() -> None:
    # Issue #110 leaves words that are not labels, such as "mostly correct", out of scope.
    assert parse_reply("mostly correct", kind="nominal", labels=_PARTIAL) == "correct"


@pytest.mark.parametrize(
    ("reply", "labels", "expected"),
    [
        ("Grade: A", ["A", "A-", "B+", "B"], "A"),
        ("-1", ["-1", "0", "1"], "-1"),
    ],
)
def test_nominal_leading_or_trailing_hyphen_labels_stay_distinct(
    reply: str, labels: list[str], expected: str
) -> None:
    assert parse_reply(reply, kind="nominal", labels=labels) == expected


@pytest.mark.parametrize(
    ("reply", "labels"),
    [
        ("Grade: A", ["A-", "B-"]),
        ("1", ["-1", "0"]),
    ],
)
def test_nominal_leading_or_trailing_hyphen_is_part_of_the_label(
    reply: str, labels: list[str]
) -> None:
    with pytest.raises(ReplyError):
        parse_reply(reply, kind="nominal", labels=labels)


@pytest.mark.parametrize(
    "reply",
    [
        "Is it compliant?\nNo, it is non-compliant.",
        "Compliant? Non-compliant",
    ],
)
def test_nominal_hyphen_joined_label_is_an_error_even_if_named_elsewhere(reply: str) -> None:
    with pytest.raises(ReplyError, match="hyphen"):
        parse_reply(reply, kind="nominal", labels=_COMPLIANT)


def test_nominal_hyphenated_reply_matches_spaced_declared_label() -> None:
    assert parse_reply("non-toxic", kind="nominal", labels=_TOXIC) == "non toxic"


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
