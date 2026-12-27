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


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Score: -1", -1),
        ("**-1**", -1),
        ("(-1)", -1),
        ("Score -1", -1),
        ("Score: \u22121", -1),  # a typographic minus
        ("Score: \u20131", -1),  # an en dash
        ("Score: minus 1", -1),
        ("Score: negative 1", -1),
        ("Score (-1 to 1): -1", -1),
        ("-1\n(-1 = bad, 0 = neutral, 1 = good)", -1),
        ("-1\nScore range: -1 to 1", -1),
        ("Score: 1", 1),
        ("Score: +1", 1),
        ("Score - 1", 1),  # the dash separates
        ("Score (-1 to 1): 1", 1),
        ("Score (1 to -1): 1", 1),
        ("1\nRating (-1 to 1)", 1),
        ("Score: 0/1", 0),
    ],
)
def test_ordinal_reads_a_minus_sign_when_the_scale_has_one(text: str, expected: int) -> None:
    assert parse_reply(text, kind="ordinal", levels=(-1, 1)) == expected


def test_ordinal_dash_after_a_digit_is_a_range() -> None:
    with pytest.raises(ReplyError, match="range"):
        parse_reply("There is 1 error.\n0-1", kind="ordinal", levels=(-1, 1))


@pytest.mark.parametrize("text", ["- 1", "Score: - 1", "Score-1", "Score \u20141"])
def test_ordinal_unclear_minus_is_an_error(text: str) -> None:
    with pytest.raises(ReplyError, match="minus"):
        parse_reply(text, kind="ordinal", levels=(-1, 1))


def test_ordinal_error_shows_the_minus_sign() -> None:
    with pytest.raises(ReplyError, match="score -2 is out of range -1 to 1"):
        parse_reply("Score: -2", kind="ordinal", levels=(-1, 1))


@pytest.mark.parametrize("text", ["Score - 4", "Score: -4", "- 4", "Score-4", "Score: \u22124"])
def test_ordinal_dash_is_not_a_minus_on_a_scale_without_one(text: str) -> None:
    assert parse_reply(text, kind="ordinal", levels=(1, 5)) == 4


@pytest.mark.parametrize(
    "line",
    [
        "Score: 3-4",
        "3-4",
        "**Rating: 3\u20134**",
        "Score (1-5): 3 to 4",
        "The score is 3-4/5",
        "Grade: between 3 to 4",
        "Final answer: 3-4",
        "I'd give it a 3-4.",
        "I would rate this 3-4 out of 5",
        "Score: 3-4, as sources are missing",
        "Score 3-4",
        "My final rating is 3-4",
        "I'd give this response a score of 3-4 because it lacks sources.",
    ],
)
def test_ordinal_range_as_the_score_is_an_error(line: str) -> None:
    with pytest.raises(ReplyError, match="range"):
        parse_reply(f"The answer has 2 factual errors.\n{line}", kind="ordinal", levels=(1, 5))


def test_ordinal_range_below_zero_is_an_error() -> None:
    with pytest.raises(ReplyError, match="range"):
        parse_reply("There is 1 error.\nScore: -1 to 0", kind="ordinal", levels=(-1, 1))


@pytest.mark.parametrize(
    "line",
    [
        "There are 2-3 minor errors.",
        "Score range: 1-5",
        "Rating: 5 to 1, best to worst",
        "Paragraphs 2 to 3 give no source.",
        "The error rate is 2-3%.",
        "(A score of 4-5 means minor issues)",
        "Confidence: 80-90",
        "Confidence in this score: 80-90%",
        "Score 4-5: minor issues only.",
        "A rating between 4-5 means minor issues.",
        "I give this because points 2-3 are well made.",
        "I would rate the sourcing in paragraphs 2-3 as weak.",
    ],
)
def test_ordinal_other_ranges_after_the_score_are_ignored(line: str) -> None:
    assert parse_reply(f"Score: 4\n{line}", kind="ordinal", levels=(1, 5)) == 4
