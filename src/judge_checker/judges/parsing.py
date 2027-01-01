"""Read a verdict out of an LLM judge's free-text reply.

The rules are strict on purpose: a reply that could be read two ways is an error, never a
guess. See ``docs/methods.md`` ("Reading a judge's reply").
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from judge_checker.errors import InputError

__all__ = ["ReplyError", "parse_reply"]

_PASS_WORDS = {"pass", "passes", "passed"}
_FAIL_WORDS = {"fail", "fails", "failed"}
_BARE_BINARY = {"pass": 1, "yes": 1, "true": 1, "1": 1, "fail": 0, "no": 0, "false": 0, "0": 0}
_TIE_WORDS = {"tie", "tied", "draw"}
_NEGATORS = {"not", "no", "never", "cannot", "without", "hardly"}
_NEGATION_WINDOW = 3  # a negator this many words before a verdict makes it ambiguous
# One full stop, "!" or "?" before a capitalised word; not an ellipsis or an initial ("e.g.").
_SENTENCE_END = r"(?<![.!?])(?<!\b[A-Za-z])[.!?](?=[\"')\]*_]*\s+[\"'(\[*_]*[A-Z])"
_TOKEN = re.compile(rf"[A-Za-z]+|\d+(?:\.\d+)?|{_SENTENCE_END}")
_NUMBER = re.compile(r"\u2212?\d+(?:\.\d+)?")
# On a scale that goes below 0, a minus sign touching its number ("Score: -1", "minus 1") is
# rewritten as U+2212. A dash after a digit is a range, and "Score - 1" is a separator.
_MINUS = re.compile(r"(?:(?<![\w)])[-\u2013]|\b(?:minus|negative)\s+)(?=\d)")
_UNCLEAR_MINUS = re.compile(  # "- 1" may be a list item, "Score: - 1" and "Score-1" a minus
    r"(?:(?:^|[^\w\s])\s*[-\u2013\u2014\u2212]\s+|[a-z)][-\u2013\u2212]|\u2014)(?=\d)"
)
_RANGE = re.compile(  # 1-5, 1 to 5; not part of a decimal, as in 3.5-4
    r"(?<!\d)(?<!\d\.)(\u2212?\d+)\s*(?:-|\u2013|\u2014|to)\s*(\u2212?\d+)(?!\.?\d)"
)
_SPLIT = "splitscore"  # stands for a range that is not the whole scale
_SPLIT_UNIT = re.compile(  # "stars" and a last note in brackets: "3-4 stars (2 errors)"
    rf"\b{_SPLIT}(?:[\s*]+stars?\b)?(?:[^\w()]*\([^()]*\)\W*$)?"
)
_FILLER = (
    r"(?:\W|\b(?:it|this|the|answer|response|an?|score|rating|of|is|s|about|around|between)\b)*"
)
# What may follow a range that is the score, unlike "2-3 errors", "2-3%" and "4-5: minor issues"
_SPLIT_END = (
    r"(?:[^\w%]*$|[\s*\"']*"
    r"(?:[,.;(<\u2013\u2014-]|(?:as|because|but|due|for|given|overall|since)\b))"
)
_SPLIT_SCORE = re.compile(  # "Score: 3-4", "I'd give it a 3-4"; not "Score 4-5: minor issues"
    r"^\W*(?:(?:the|my|final|overall)\W+)*(?:score|rating|grade)\W*"
    rf"(?:(?:[:=]|is\b)\W*(?:between\W+)?{_SPLIT}|{_SPLIT}\W*$)"
    # <score>3-4</score>, "score": "3-4"
    rf"|[<\"](?:(?:final|overall)_)?(?:score|rating|grade)[>\"]\W*{_SPLIT}"
    # "Overall: 3-4", "So, 3-4", "I'd say 3-4", "I'd give it a 3-4"
    r"|(?:^\W*(?:(?:so|thus|therefore|overall)\b\W*)+"
    r"|\bi(?:['\u2019]d|\s+would)?\s+(?:say|give|rate)\b)"
    rf"{_FILLER}\b{_SPLIT}{_SPLIT_END}"
    # With no other number in the line, any words may follow "I'd give it a 3-4"
    rf"|^\D*\bi(?:['\u2019]d|\s+would)?\s+(?:give|rate)\b{_FILLER}\b{_SPLIT}\D*$"
)
_BARE = re.compile(
    r"^(?:(?:final\s+)?(?:verdict|answer|result|label|decision|judgement|judgment|grade)"
    r"\s*[:=-]\s*)?([a-z0-9]+)$"
)
_RUBRIC = (
    re.compile(r"(?:out\s+)?of\s+\d+"),  # out of 5, 4 of 5
    re.compile(r"/\s*\d+"),  # 4/5
    re.compile(r"\d+\s*="),  # legends: 1 = poor
    re.compile(r"\d+(?:st|nd|rd|th)\b"),  # ordinals: the 2nd answer
)
_QUOTE = 80
# Hyphens count as separators only between two word characters, so labels such as
# "A-" and "-1" stay distinct from "A" and "1". Standalone whitespace, including
# U+00A0, is still collapsed; in Python 3, \s already matches U+00A0.
_LABEL_SEP = re.compile(r"(?<=\w)[\s\u00a0\-\u2010\u2011]+(?=\w)|\s+")
_LABEL_SEP_RUN = r"[\s\u00a0\-\u2010\u2011]+"
_HYPHENS = frozenset("-\u2010\u2011")
_WORD = re.compile(r"\w")


class ReplyError(ValueError):
    """A judge's reply that holds no single clear verdict; the message says why.

    Examples
    --------
    >>> isinstance(ReplyError("no verdict"), ValueError)
    True
    """


def _quote(text: str) -> str:
    short = text.strip().replace("\n", " ")
    return repr(short if len(short) <= _QUOTE else short[:_QUOTE] + "...")


def _lines(text: str) -> list[str]:
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ReplyError("the reply is empty")
    return lines


def _tokens(line: str) -> list[str]:
    """Return the words, numbers and sentence ends in ``line``, with "n't" read as "not".

    Models often write the apostrophe as U+2019, the curly one.
    """
    return _TOKEN.findall(re.sub(r"n['\u2019]t\b", " not", line, flags=re.IGNORECASE))


def _bare(line: str) -> str | None:
    """Return the single word of a line such as "Yes", "**1**" or "Verdict: no", lower-cased."""
    stripped = re.sub(r"[*_`#>\"'()\[\]]", "", line).strip().lower().rstrip(".!")
    match = _BARE.match(stripped)
    return match.group(1) if match else None


def _negated(tokens: list[str], index: int) -> bool:
    for n in range(index - 1, max(0, index - _NEGATION_WINDOW) - 1, -1):
        if tokens[n] in ".!?":
            # An earlier sentence does not negate the verdict, unless it ends in the negator
            # ("No. PASS"), which may itself be the answer.
            return n > 0 and tokens[n - 1].lower() in _NEGATORS
        if tokens[n].lower() in _NEGATORS:
            return True
    return False


def _binary(text: str) -> int:
    for line in reversed(_lines(text)):
        tokens = _tokens(line)
        found = [
            (n, 1 if t.lower() in _PASS_WORDS else 0)
            for n, t in enumerate(tokens)
            if t.lower() in _PASS_WORDS | _FAIL_WORDS
        ]
        if found:
            if len({label for _, label in found}) > 1:
                raise ReplyError(f"the verdict line names both pass and fail: {_quote(text)}")
            if any(_negated(tokens, n) for n, _ in found):
                raise ReplyError(f"the verdict is negated, so it is unclear: {_quote(text)}")
            return found[-1][1]
        bare = _bare(line)
        if bare in _BARE_BINARY:
            return _BARE_BINARY[bare]
    raise ReplyError(f"no verdict (pass or fail) in the reply: {_quote(text)}")


def _ordinal(text: str, levels: tuple[int, int] | None) -> int:
    if levels is None:
        raise InputError("an ordinal judge needs levels, for example levels: [1, 5]")

    def whole_scale(match: re.Match[str]) -> str:
        ends = sorted(int(end.replace("\u2212", "-")) for end in match.groups())
        return " " if ends == list(levels) else f" {_SPLIT} "

    for line in reversed(_lines(text)):
        cleaned = line.lower()
        signed = levels[0] < 0
        cleaned = _MINUS.sub("\u2212", cleaned) if signed else cleaned.replace("\u2212", " ")
        cleaned = _RANGE.sub(whole_scale, cleaned)
        for pattern in _RUBRIC:
            cleaned = pattern.sub(" ", cleaned)
        if signed and _UNCLEAR_MINUS.search(cleaned):
            raise ReplyError(f"the score may or may not have a minus sign: {_quote(text)}")
        shown = _SPLIT_UNIT.sub(_SPLIT, cleaned)
        if _SPLIT_SCORE.search(shown) or _bare(shown) == _SPLIT:
            raise ReplyError(f"the score is a range, not one number: {_quote(text)}")
        numbers = [number.replace("\u2212", "-") for number in _NUMBER.findall(cleaned)]
        if not numbers:
            continue
        if len(numbers) > 1:
            raise ReplyError(
                f"the score line holds several numbers ({', '.join(numbers)}): {_quote(text)}"
            )
        if "." in numbers[0]:
            raise ReplyError(f"the score {numbers[0]} is not a whole number: {_quote(text)}")
        value = int(numbers[0])
        if not levels[0] <= value <= levels[1]:
            raise ReplyError(
                f"the score {value} is out of range {levels[0]} to {levels[1]}: {_quote(text)}"
            )
        return value
    raise ReplyError(f"no score in the reply: {_quote(text)}")


def _normalize_nominal_label(label: str) -> str:
    """Return ``label`` with interior spaces and hyphens collapsed, then casefolded."""
    return _LABEL_SEP.sub(" ", label).strip().casefold()


def _check_nominal_labels(labels: Sequence[str]) -> None:
    """Raise ``InputError`` if two labels collide after space, hyphen and case folding."""
    seen: dict[str, str] = {}
    for label in labels:
        key = _normalize_nominal_label(label)
        if key in seen:
            raise InputError(
                f"labels {list(labels)} repeat or differ only in case, spaces or hyphens; "
                "replies are read without regard to case, spaces or hyphens, so give each "
                "label once"
            )
        seen[key] = label


def _label_regex(label: str) -> re.Pattern[str]:
    """Match ``label`` as a whole word, allowing any run of spaces or hyphens between parts."""
    parts = [part for part in _LABEL_SEP.split(label) if part]
    body = _LABEL_SEP_RUN.join(re.escape(part) for part in parts) if parts else re.escape(label)
    return re.compile(rf"(?<!\w){body}(?!\w)", re.IGNORECASE)


def _joined_by_hyphen(line: str, start: int, end: int) -> bool:
    """Say whether the span ``line[start:end]`` is glued to another word by a hyphen.

    ``non-compliant`` and ``compliant-ish`` are joined; ``correct - the answer`` is not,
    because the dash is spaced off as punctuation.
    """
    left = start - 1
    if left >= 0 and line[left] in _HYPHENS:
        while left >= 0 and line[left] in _HYPHENS:
            left -= 1
        if left >= 0 and _WORD.match(line[left]):
            return True
    right = end
    if right < len(line) and line[right] in _HYPHENS:
        while right < len(line) and line[right] in _HYPHENS:
            right += 1
        if right < len(line) and _WORD.match(line[right]):
            return True
    return False


def _nominal(text: str, labels: Sequence[str] | None) -> str:
    if not labels:
        raise InputError("a nominal judge needs labels, for example labels: [cat, dog]")
    _check_nominal_labels(labels)
    patterns = [(label, _label_regex(label)) for label in labels]
    for line in reversed(_lines(text)):
        hits = [(label, match) for label, pattern in patterns for match in pattern.finditer(line)]
        if not hits:
            continue
        # A label inside a longer one ("correct" in "partially correct") is part of that label.
        hits = [
            (label, match)
            for label, match in hits
            if not any(
                other.start() <= match.start()
                and match.end() <= other.end()
                and (other.start(), other.end()) != (match.start(), match.end())
                for _, other in hits
            )
        ]
        if any(_joined_by_hyphen(line, match.start(), match.end()) for _, match in hits):
            raise ReplyError(f"the label is joined to another word by a hyphen: {_quote(text)}")
        names = sorted({label for label, _ in hits}, key=list(labels).index)
        if len(names) > 1:
            raise ReplyError(
                f"the verdict line names several labels ({', '.join(names)}): {_quote(text)}"
            )
        for _, match in hits:
            tokens = _tokens(line[: match.end()])
            if _negated(tokens, len(tokens) - len(_tokens(match.group()))):
                raise ReplyError(f"the label is negated, so it is unclear: {_quote(text)}")
        return names[0]
    raise ReplyError(f"none of the labels ({', '.join(labels)}) is in the reply: {_quote(text)}")


def _pairwise(text: str) -> str:
    for line in reversed(_lines(text)):
        bare = _bare(line)
        if bare in ("a", "b", "tie"):
            return {"a": "A", "b": "B", "tie": "tie"}[bare]
        tokens = _tokens(line)
        found = [
            (n, t if t in ("A", "B") else "tie")
            for n, t in enumerate(tokens)
            if t in ("A", "B") or t.lower() in _TIE_WORDS
        ]
        if not found:
            continue
        if len({label for _, label in found}) > 1:
            raise ReplyError(f"the verdict line names several of A, B and tie: {_quote(text)}")
        if any(_negated(tokens, n) for n, _ in found):
            raise ReplyError(f"the verdict is negated, so it is unclear: {_quote(text)}")
        return found[-1][1]
    raise ReplyError(f"no verdict (A, B or tie) in the reply: {_quote(text)}")


def parse_reply(
    text: str,
    *,
    kind: str,
    levels: tuple[int, int] | None = None,
    labels: Sequence[str] | None = None,
    pattern: str | None = None,
) -> int | str:
    r"""Return the verdict in a judge's reply, normalised for ``kind``.

    The verdict line is the last line that holds a verdict, so explanations after it are
    ignored. Binary: a line with pass/fail (or passes, failed...), or a line that is only
    yes/no, true/false or 1/0 (optionally after "Verdict:", "Answer:" and similar). Ordinal:
    the one whole number left after rubric text (1-5, 1 to 5, /5, out of 5, 1 = poor, 2nd) is
    removed; it must lie in ``levels``, and has a minus sign only if ``levels`` start below 0. A
    range given as the score ("Score: 3-4") is an error. Nominal: one of ``labels``. Pairwise: a
    capital A or B, or tie/draw. A nominal label may be written with a hyphen or a different
    space ("partially-correct" for "partially correct"); a label glued to another word by a
    hyphen ("non-compliant" when the label is "compliant") raises ``ReplyError``. A verdict
    line that names more than one verdict, or has a negator ("not", "no", "never", "cannot",
    "without", "hardly") up to three words before the verdict in the same sentence, is an
    error. With ``pattern``, the first capture group of a case-insensitive search of the
    whole reply is read by the same rules.

    Raises
    ------
    ReplyError
        If the reply holds no single clear verdict.
    InputError
        If ``pattern`` has no capture group, ``levels``/``labels`` are missing, or two
        ``labels`` differ only in case, spaces or hyphens.

    Examples
    --------
    >>> parse_reply("Reasoning...\nVerdict: PASS", kind="binary")
    1
    >>> parse_reply("Score: 4/5", kind="ordinal", levels=(1, 5))
    4
    >>> parse_reply("Score: -1", kind="ordinal", levels=(-1, 1))
    -1
    """
    if pattern is not None:
        try:
            compiled = re.compile(pattern, re.IGNORECASE)
        except re.error as error:
            raise InputError(f"parse pattern {pattern!r} is not a valid regex: {error}") from error
        if compiled.groups < 1:
            raise InputError(
                f"parse pattern {pattern!r} needs one capture group around the verdict, "
                r"for example 'VERDICT:\s*(\w+)'"
            )
        match = compiled.search(text)
        if match is None or match.group(1) is None:
            raise ReplyError(f"the parse pattern did not match the reply: {_quote(text)}")
        text = match.group(1)
    if kind == "binary":
        return _binary(text)
    if kind == "ordinal":
        return _ordinal(text, levels)
    if kind == "nominal":
        return _nominal(text, labels)
    if kind == "pairwise":
        return _pairwise(text)
    raise InputError(f"unknown label kind {kind!r}; use one of binary, ordinal, nominal, pairwise")
