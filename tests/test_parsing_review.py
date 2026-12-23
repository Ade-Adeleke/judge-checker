"""Realistic judge replies that the first parser misread (final review of phase 9)."""

from __future__ import annotations

import pytest

from judge_checker.judges.parsing import ReplyError, parse_reply


@pytest.mark.parametrize(
    "text",
    [
        "This is not a pass",
        "Verdict: not a pass",
        "Not a fail",
        "isn't a pass",
        "It cannot pass",
        "Fails to pass",
    ],
)
def test_separated_negation_is_an_error(text: str) -> None:
    with pytest.raises(ReplyError):
        parse_reply(text, kind="binary")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("PASS\n(Confidence: 0.9)", 1),
        ("FAIL\nThere is 1 factual error.", 0),
        ("FAIL\nConfidence: 1", 0),
        ("PASS.\n\nNote: no hallucinations were found.", 1),
        ("PASS - no issues found", 1),
        ("Reasoning: it would fail without the citation, but it has one.\nVerdict: pass", 1),
        ("The answer passes.", 1),
        ("Final answer: 1", 1),
        ("Verdict: No", 0),
    ],
)
def test_trailing_explanations_do_not_decide(text: str, expected: int) -> None:
    assert parse_reply(text, kind="binary") == expected


@pytest.mark.parametrize("text", ["Confidence: 1", "There is 1 error.", "0.9"])
def test_stray_numbers_are_not_verdicts(text: str) -> None:
    with pytest.raises(ReplyError):
        parse_reply(text, kind="binary")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Score (1-5): 2", 2),
        ("On a scale of 1 to 5, I rate this 4", 4),
        ("Rating: 4\n(1 = poor, 5 = excellent)", 4),
        ("Out of 5, I'd give it 4", 4),
        ("The 2nd answer gets 5", 5),
        ("4/5", 4),
    ],
)
def test_ordinal_ignores_rubric_numbers(text: str, expected: int) -> None:
    assert parse_reply(text, kind="ordinal", levels=(1, 5)) == expected


@pytest.mark.parametrize("text", ["I'd give it a 2 or 3", "Somewhere between 3 and 4"])
def test_ordinal_two_scores_is_an_error(text: str) -> None:
    with pytest.raises(ReplyError):
        parse_reply(text, kind="ordinal", levels=(1, 5))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("It is a draw", "tie"),
        ("It's a tie", "tie"),
        ("Response A is better", "A"),
        ("Both are fine, but B wins", "B"),
        ("a", "A"),
    ],
)
def test_pairwise_reads_a_as_a_label_only_when_meant(text: str, expected: str) -> None:
    assert parse_reply(text, kind="pairwise") == expected


def test_pairwise_negation_is_an_error() -> None:
    with pytest.raises(ReplyError):
        parse_reply("Not A", kind="pairwise")


def test_nominal_negation_is_an_error() -> None:
    with pytest.raises(ReplyError, match="negat"):
        parse_reply("not cat", kind="nominal", labels=["cat", "dog"])


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("No issues found. PASS", 1),
        ("The answer has no errors. Verdict: PASS", 1),
        ("I found no problems! **PASS**", 1),
        ("It does not cite sources. FAIL", 0),
        ("Any reason not to? None. PASS", 1),
    ],
)
def test_a_negator_in_an_earlier_sentence_is_not_a_negation(text: str, expected: int) -> None:
    assert parse_reply(text, kind="binary") == expected


@pytest.mark.parametrize(
    "text",
    [
        "Reviewed. This is not a pass",
        "No issues found. Not a PASS",
        "This is not... a PASS",
        "This is not, e.g. PASS",
        "This is not v1.0 PASS",
        "This is not: PASS",
        "No issues found, PASS",
        "no issues found. pass",
        "No. PASS",
        "It isn't. PASS",
    ],
)
def test_a_negator_in_the_verdict_sentence_is_still_an_error(text: str) -> None:
    with pytest.raises(ReplyError, match="negat"):
        parse_reply(text, kind="binary")


def test_sentence_ends_for_pairwise_and_nominal() -> None:
    assert parse_reply("There is no contest. A", kind="pairwise") == "A"
    labels = ["Safe", "Not sure", "unsafe"]
    assert parse_reply("No slurs found. Safe", kind="nominal", labels=labels) == "Safe"
    assert parse_reply("No slurs found. Not sure", kind="nominal", labels=labels) == "Not sure"
    for text, kind in [("Good. This is not A", "pairwise"), ("Hm. Never Safe", "nominal")]:
        with pytest.raises(ReplyError, match="negat"):
            parse_reply(text, kind=kind, labels=labels)
