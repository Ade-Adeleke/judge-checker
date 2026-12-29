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


@pytest.mark.parametrize("apostrophe", ["'", "\u2019"])
@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("The answer doesn't pass.", "binary"),
        ("I wouldn't FAIL it", "binary"),
        ("IT DOESN'T PASS", "binary"),
        ("I can't choose A", "pairwise"),
        ("It isn't a tie", "pairwise"),
        ("This isn't safe", "nominal"),
    ],
)
def test_negation_is_an_error_with_either_apostrophe(text: str, kind: str, apostrophe: str) -> None:
    with pytest.raises(ReplyError, match="negated"):
        parse_reply(text.replace("'", apostrophe), kind=kind, labels=["safe", "unsafe"])


@pytest.mark.parametrize("apostrophe", ["'", "\u2019"])
def test_a_contraction_away_from_the_verdict_does_not_negate_it(apostrophe: str) -> None:
    for text, expected in [
        ("It doesn't cite sources. FAIL", 0),
        ("It doesn't cite sources.\nPASS", 1),
        ("It's a pass", 1),
    ]:
        assert parse_reply(text.replace("'", apostrophe), kind="binary") == expected


@pytest.mark.parametrize("apostrophe", ["'", "\u2019"])
def test_a_label_may_hold_a_contraction(apostrophe: str) -> None:
    label = "can't tell".replace("'", apostrophe)
    assert parse_reply(f"Verdict: {label}", kind="nominal", labels=["safe", label]) == label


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


@pytest.mark.parametrize(
    "line",
    [
        "Overall: 3-4",
        "<score>3-4</score>",
        "I'd say 3-4",
        "So, 3-4",
        "3-4 stars",
        "Score: 3-4 (2 errors)",
        "**Overall:** 3\u20134",
        "Overall \u2014 3\u20144",
        "Overall: 3 to 4.",
        "Overall (1-5): 3-4 out of 5 stars",
        "Overall: 3-4 (2 errors), weak sources",
        "Overall: 3-4 (2 errors) with weak sources",
        "Overall: 3-4, as sources are missing",
        "Overall: **3-4** because of 2 errors",
        "Overall: 3-4 - 2 errors",
        "Overall, the score is 3-4",
        "So overall, it's a 3-4",
        "Thus, 3-4",
        "Therefore, 3-4",
        "<overall>3-4</overall>",
        "<reason>2 bugs</reason><final_score>3-4</final_score>",
        '{"reason": "2 bugs", "score": "3-4"}',
        "It has 2 bugs, so I would say about 3-4",
        "I\u2019d say between 3 to 4 stars",
        "I'd give it around 3-4, with 2 errors",
        "I'd give it a 3-4 for 2 reasons",
        "I'd give it a 3-4 on balance",
        "I'd rate this 3-4, with 2 errors",
        "There are 2 bugs, so I'd give it a 3-4 overall",
        "**3-4** stars (2 errors)",
        "3-4 (2 errors)",
        "Final answer: 3-4 (2 errors)",
        "Score 3-4 (2 errors)",
        "Score: 3-4, 2 errors",
    ],
)
def test_ordinal_range_as_the_score_in_other_words_is_an_error(line: str) -> None:
    with pytest.raises(ReplyError, match="the score is a range"):
        parse_reply(f"2 bugs\n{line}", kind="ordinal", levels=(1, 5))


@pytest.mark.parametrize(
    "line",
    ["Score: 3.5-4", "Score: 3.25-4", "Score: 3-4.5", "Overall: 3.5 to 4", "I'd say 3-4.5"],
)
def test_ordinal_decimal_range_is_an_error(line: str) -> None:
    with pytest.raises(ReplyError, match="several numbers"):
        parse_reply(line, kind="ordinal", levels=(1, 5))


@pytest.mark.parametrize(
    "line",
    [
        "Overall: 2-3 minor errors remain.",
        "Overall, the answer has 2-3 errors.",
        "Overall 4-5: minor issues only.",
        "Overall confidence: 80-90",
        "Errors overall: 2-3",
        "Overall: 1-5",
        "So 2-3 errors remain.",
        "So, 2-3% of it is wrong.",
        "So, 2-3%.",
        "So, paragraphs 2-3 are fine.",
        "I'd say 2-3 more sources would help.",
        "I'd say points 2-3 are weak.",
        "3-4 bugs",
        "3-4 stars: minor issues",
        "3-4 stars means minor issues",
        "1-5 stars",
        "<score>1-5</score>",
        "<confidence>80-90</confidence>",
        "<errors>2-3</errors>",
        '{"confidence": "80-90"}',
        "See pages 2-3.",
        "Paragraphs 2-3 (the summary) give no source.",
        "Date: 12-27",
    ],
)
def test_ordinal_other_ranges_in_similar_words_are_ignored(line: str) -> None:
    assert parse_reply(f"Score: 4\n{line}", kind="ordinal", levels=(1, 5)) == 4


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Overall (0-10): 3", 3),
        ("Overall score (0-10): 3", 3),
        ("Score 0-10: 3", 3),
        ("Score (0-10) (3)", 3),
        ("Score 0-10 (higher is better): 3", 3),
        ("Score: 4 (range 3-4)", 4),
        ("I'd say 4, as 2-3 claims are weak", 4),
        ("I'd give it a 4, though I give 2-3 examples of errors below", 4),
        ("I give 2-3 examples below, but the score is 4", 4),
        ("Overall: 3-4\nScore: 3", 3),  # the last line with a score counts
    ],
)
def test_ordinal_one_score_beside_a_range_is_read(text: str, expected: int) -> None:
    assert parse_reply(text, kind="ordinal", levels=(1, 5)) == expected


@pytest.mark.parametrize(
    "line", ["Overall: -1 to 0", "So, 0-1", "I'd say \u22121\u20130", "<score>0-1</score>"]
)
def test_ordinal_range_below_zero_in_other_words_is_an_error(line: str) -> None:
    with pytest.raises(ReplyError, match="the score is a range"):
        parse_reply(f"There is 1 error.\n{line}", kind="ordinal", levels=(-1, 1))


@pytest.mark.parametrize("text", ["Overall: -1", "<score>-1</score>", "-1\nOverall: -1 to 1"])
def test_ordinal_minus_sign_in_other_words_is_read(text: str) -> None:
    assert parse_reply(text, kind="ordinal", levels=(-1, 1)) == -1
