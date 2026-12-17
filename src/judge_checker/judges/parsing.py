"""Read a verdict out of an LLM judge's free-text reply.

The rules are strict on purpose: a reply that could be read two ways is an error, never a
guess. See ``docs/methods.md`` ("Reading a judge's reply").
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from judge_checker.errors import InputError

__all__ = ["ReplyError", "parse_reply"]

_BINARY = {"pass": 1, "yes": 1, "true": 1, "1": 1, "fail": 0, "no": 0, "false": 0, "0": 0}
_PAIRWISE = {"a": "A", "b": "B", "tie": "tie"}
_NEGATORS = {"not", "no", "never"}
_WORD = re.compile(r"[a-z0-9]+")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_QUOTE = 80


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


def _last_line(text: str) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ReplyError("the reply is empty")
    return lines[-1]


def _words(line: str) -> list[str]:
    return _WORD.findall(line.lower().replace("n't", " not"))


def _binary(text: str) -> int:
    words = _words(_last_line(text))
    found = [(n, _BINARY[w]) for n, w in enumerate(words) if w in _BINARY]
    if not found:
        raise ReplyError(f"no verdict (pass or fail) in the reply's last line: {_quote(text)}")
    for n, _ in found:
        if n > 0 and words[n - 1] in _NEGATORS:
            raise ReplyError(f"the verdict is negated, so it is unclear: {_quote(text)}")
    if len({label for _, label in found}) > 1:
        raise ReplyError(f"the last line names both pass and fail: {_quote(text)}")
    return found[-1][1]


def _ordinal(text: str, levels: tuple[int, int] | None) -> int:
    if levels is None:
        raise InputError("an ordinal judge needs levels, for example levels: [1, 5]")
    match = _NUMBER.search(_last_line(text))
    if match is None:
        raise ReplyError(f"no score in the reply's last line: {_quote(text)}")
    if "." in match.group():
        raise ReplyError(f"the score {match.group()} is not a whole number: {_quote(text)}")
    value = int(match.group())
    if not levels[0] <= value <= levels[1]:
        raise ReplyError(
            f"the score {value} is out of range {levels[0]} to {levels[1]}: {_quote(text)}"
        )
    return value


def _nominal(text: str, labels: Sequence[str] | None) -> str:
    if not labels:
        raise InputError("a nominal judge needs labels, for example labels: [cat, dog]")
    line = _last_line(text)
    found = [
        label
        for label in labels
        if re.search(rf"(?<!\w){re.escape(label)}(?!\w)", line, re.IGNORECASE)
    ]
    if not found:
        raise ReplyError(
            f"none of the labels ({', '.join(labels)}) is in the reply's last line: {_quote(text)}"
        )
    if len(found) > 1:
        raise ReplyError(f"the last line names several labels ({', '.join(found)}): {_quote(text)}")
    return found[0]


def _pairwise(text: str) -> str:
    found = {_PAIRWISE[w] for w in _words(_last_line(text)) if w in _PAIRWISE}
    if not found:
        raise ReplyError(f"no verdict (A, B or tie) in the reply's last line: {_quote(text)}")
    if len(found) > 1:
        raise ReplyError(f"the last line names several of A, B and tie: {_quote(text)}")
    return found.pop()


def parse_reply(
    text: str,
    *,
    kind: str,
    levels: tuple[int, int] | None = None,
    labels: Sequence[str] | None = None,
    pattern: str | None = None,
) -> int | str:
    r"""Return the verdict in a judge's reply, normalised for ``kind``.

    Without ``pattern`` the last non-empty line is read: for ``binary`` the words pass/fail
    (also yes/no, true/false, 1/0), for ``ordinal`` the first whole number (which must lie in
    ``levels``), for ``nominal`` one of ``labels``, for ``pairwise`` A, B or tie. A line that
    names more than one verdict, or negates it ("does not pass"), is an error. With
    ``pattern``, the first capture group of a case-insensitive search of the whole reply is read
    by the same rules.

    Raises
    ------
    ReplyError
        If the reply holds no single clear verdict.
    InputError
        If ``pattern`` has no capture group, or ``levels``/``labels`` are missing.

    Examples
    --------
    >>> parse_reply("Reasoning...\nVerdict: PASS", kind="binary")
    1
    >>> parse_reply("Score: 4/5", kind="ordinal", levels=(1, 5))
    4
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
