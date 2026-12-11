"""Read labels and verdicts from JSONL and CSV files."""

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
from typing import Any

from judge_checker.errors import InputError

_PASS = {"pass", "1", "true"}
_FAIL = {"fail", "0", "false"}


def parse_binary_label(value: object, *, where: str) -> int | None:
    """Normalise a binary label to ``1`` (pass), ``0`` (fail) or ``None`` (missing).

    Accepts ``pass``/``fail``, ``1``/``0`` and ``true``/``false`` in any case, JSON
    booleans, and the numbers ``1``, ``0``, ``1.0``, ``0.0``. ``None`` and blank strings
    are missing.

    Parameters
    ----------
    value
        The raw cell or JSON value.
    where
        Location prefix for error messages, e.g. ``"labels.jsonl line 14"``.

    Raises
    ------
    InputError
        If the value is not on the binary scale.

    Examples
    --------
    >>> parse_binary_label(" PASS ", where="f line 1")
    1
    >>> parse_binary_label("", where="f line 1") is None
    True
    """
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if not text:
            return None
        if text in _PASS:
            return 1
        if text in _FAIL:
            return 0
    elif isinstance(value, (bool, int, float)):
        if value == 1:
            return 1
        if value == 0:
            return 0
    raise InputError(
        f"{where}: label {value!r} is not on the binary scale; "
        "expected one of pass/fail, 1/0, true/false"
    )


def read_records(path: str | os.PathLike[str]) -> list[tuple[int, dict[str, Any]]]:
    r"""Read a ``.jsonl`` or ``.csv`` file into ``(line_number, record)`` pairs.

    JSONL blank lines are skipped. For CSV the header is line 1 and the first data row is
    line 2. UTF-8 with or without a byte-order mark is accepted.

    Raises
    ------
    InputError
        For a missing file, unsupported suffix, undecodable or malformed content, or a
        file with no rows.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> p = pathlib.Path(tempfile.mkdtemp()) / "a.jsonl"
    >>> _ = p.write_text('{"id": "a"}\n')
    >>> read_records(p)
    [(1, {'id': 'a'})]
    """
    p = Path(path)
    name = p.name
    suffix = p.suffix.lower()
    if suffix not in (".jsonl", ".csv"):
        raise InputError(f"{name}: unsupported file type {suffix!r}; use .jsonl or .csv")
    if not p.is_file():
        raise InputError(f"{name}: file not found ({p})")
    try:
        with p.open(encoding="utf-8-sig", newline="") as handle:
            text = handle.read()
    except UnicodeDecodeError as exc:
        raise InputError(
            f"{name}: file is not valid UTF-8 ({exc.reason}); re-save it as UTF-8"
        ) from exc
    records = _read_jsonl(text, name) if suffix == ".jsonl" else _read_csv(text, name)
    if not records:
        raise InputError(f"{name}: no rows found")
    return records


def _read_jsonl(text: str, name: str) -> list[tuple[int, dict[str, Any]]]:
    out: list[tuple[int, dict[str, Any]]] = []
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise InputError(f"{name} line {number}: invalid JSON ({exc.msg})") from exc
        if not isinstance(obj, dict):
            raise InputError(f"{name} line {number}: expected a JSON object per line")
        out.append((number, obj))
    return out


def _read_csv(text: str, name: str) -> list[tuple[int, dict[str, Any]]]:
    reader = csv.reader(io.StringIO(text, newline=""))
    header: list[str] | None = None
    out: list[tuple[int, dict[str, Any]]] = []
    previous = 0
    for row in reader:
        start = previous + 1
        previous = reader.line_num
        if not row:
            continue
        if header is None:
            header = [h.strip() for h in row]
            continue
        if len(row) > len(header):
            raise InputError(
                f"{name} line {start}: {len(row)} fields but the header has {len(header)}; "
                "check for an unquoted comma"
            )
        row = row + [""] * (len(header) - len(row))
        out.append((start, dict(zip(header, row, strict=True))))
    return out
