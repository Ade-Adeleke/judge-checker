"""Read labels and verdicts from JSONL and CSV files."""

from __future__ import annotations

import csv
import io
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from judge_checker.errors import InputError
from judge_checker.models import Item, LabelSet, Verdict

_PASS = {"pass", "1", "1.0", "true"}
_FAIL = {"fail", "0", "0.0", "false"}
_CSV_FIELD_LIMIT = 2**30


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


def parse_ordinal_label(value: object, *, where: str) -> int | None:
    """Normalise an ordinal label (a whole number such as 1 to 5) to an ``int``.

    Accepts ints, floats with an integer value, and strings such as ``"3"``, ``"3.0"`` and
    ``" 4 "``. ``None`` and blank strings are missing.

    Raises
    ------
    InputError
        If the value is not a whole number (``2.5``, ``"high"``, ``True``, ``nan``).

    Examples
    --------
    >>> parse_ordinal_label("3.0", where="f line 1")
    3
    >>> parse_ordinal_label(None, where="f line 1") is None
    True
    """
    message = (
        f"{where}: label {value!r} is not a whole number; "
        "ordinal labels must be whole numbers such as 1 to 5"
    )
    if value is None:
        return None
    if isinstance(value, bool):
        raise InputError(message)
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            raise InputError(message) from None
    elif isinstance(value, float):
        number = value
    else:
        raise InputError(message)
    if not number.is_integer():
        raise InputError(message)
    return int(number)


def _label_text(value: object) -> str:
    """Show a label as JSON would (``true``, not ``True``)."""
    return str(value).lower() if isinstance(value, bool) else repr(value)


PAIRWISE_LABELS: tuple[str, str, str] = ("A", "B", "tie")
"""The three pairwise labels, in code order (A is 0, B is 1, tie is 2)."""


def parse_pairwise_label(value: object, *, where: str) -> str | None:
    """Normalise a pairwise label to ``"A"``, ``"B"`` or ``"tie"``.

    Text is trimmed and matched case-insensitively. ``None`` and blank strings are missing.

    Raises
    ------
    InputError
        For anything else (numbers, booleans, other words), naming the three allowed labels.

    Examples
    --------
    >>> parse_pairwise_label(" b ", where="f line 1")
    'B'
    >>> parse_pairwise_label("TIE", where="f line 1")
    'tie'
    """
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if not text:
            return None
        for name in PAIRWISE_LABELS:
            if text == name.lower():
                return name
    raise InputError(
        f"{where}: label {_label_text(value)} is not on the pairwise scale; expected one of "
        f"{', '.join(PAIRWISE_LABELS)} (any capitalisation)"
    )


def parse_nominal_label(value: object, *, where: str) -> str | None:
    """Normalise a nominal label (any category) to a trimmed string.

    Text is trimmed (case is kept), whole numbers become ``"1"`` rather than ``"1.0"``,
    booleans become ``"true"``/``"false"``. ``None``, blank strings and ``nan`` are missing.

    Raises
    ------
    InputError
        If the value is a list, object or other non-scalar.

    Examples
    --------
    >>> parse_nominal_label(" safe ", where="f line 1")
    'safe'
    >>> parse_nominal_label(1.0, where="f line 1")
    '1'
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return None
        return str(int(value)) if value.is_integer() else repr(value)
    raise InputError(f"{where}: label {value!r} must be text or a number")


_KINDS = ("binary", "ordinal", "nominal", "pairwise")


def _check_kind(kind: str) -> None:
    if kind not in _KINDS:
        raise InputError(f"unknown label kind {kind!r}; use one of {', '.join(_KINDS)}")


def _parse_label(kind: str, value: object, where: str) -> int | str | None:
    if kind == "binary":
        return parse_binary_label(value, where=where)
    if kind == "ordinal":
        return parse_ordinal_label(value, where=where)
    if kind == "pairwise":
        return parse_pairwise_label(value, where=where)
    return parse_nominal_label(value, where=where)


def parse_label(kind: str, value: object, *, where: str) -> int | str:
    """Normalise one label for a scale (``binary``, ``ordinal``, ``nominal`` or ``pairwise``).

    The rules are those of :func:`load_verdicts`. Unlike the file readers, a missing value
    (``None`` or blank) is an error, because a judge must return a label.

    Raises
    ------
    InputError
        For an unknown ``kind``, a missing label or one that is not on the scale.

    Examples
    --------
    >>> parse_label("binary", "Pass", where="item 'a'")
    1
    >>> parse_label("ordinal", "4", where="item 'a'")
    4
    """
    _check_kind(kind)
    parsed = _parse_label(kind, value, where)
    if parsed is None:
        raise InputError(f"{where}: a label is required, but the value was {value!r}")
    return parsed


def _encode(
    parsed: list[list[int | str | None]], kind: str
) -> tuple[NDArray[np.float64], list[str]]:
    """Turn parsed labels into the numeric matrix (nominal: codes) and the category list."""
    categories: list[str] = []
    if kind == "pairwise":
        categories = list(PAIRWISE_LABELS)
        code = {name: float(i) for i, name in enumerate(categories)}
        values = [[np.nan if v is None else code[str(v)] for v in row] for row in parsed]
    elif kind == "nominal":
        categories = sorted({str(v) for row in parsed for v in row if v is not None})
        code = {name: float(i) for i, name in enumerate(categories)}
        values = [[np.nan if v is None else code[str(v)] for v in row] for row in parsed]
    else:
        values = [[np.nan if v is None else float(v) for v in row] for row in parsed]
    return np.array(values, dtype=np.float64).reshape(len(parsed), -1), categories


def read_records(path: str | os.PathLike[str]) -> list[tuple[int, dict[str, Any]]]:
    r"""Read a ``.jsonl`` or ``.csv`` file into ``(line_number, record)`` pairs.

    JSONL blank lines are skipped. For CSV the header is line 1 and the first data row is
    line 2. UTF-8 with or without a byte-order mark is accepted.

    Raises
    ------
    InputError
        For a missing file, unsupported suffix, undecodable or malformed content, a key
        given twice in one JSON object, or a file with no rows.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> p = pathlib.Path(tempfile.mkdtemp()) / "a.jsonl"
    >>> _ = p.write_text('{"id": "a"}\n')
    >>> read_records(p)
    [(1, {'id': 'a'})]
    """
    return _read_records(path, empty_message="no rows found")


def _read_records(
    path: str | os.PathLike[str], *, empty_message: str
) -> list[tuple[int, dict[str, Any]]]:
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
        raise InputError(f"{name}: {empty_message}")
    return records


def _object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object, refusing a key given twice instead of keeping the last value."""
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(key)
        obj[key] = value
    return obj


def _read_jsonl(text: str, name: str) -> list[tuple[int, dict[str, Any]]]:
    out: list[tuple[int, dict[str, Any]]] = []
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line, object_pairs_hook=_object_without_duplicates)
        except json.JSONDecodeError as exc:
            raise InputError(f"{name} line {number}: invalid JSON ({exc.msg})") from exc
        except ValueError as exc:  # a repeated key, from _object_without_duplicates
            raise InputError(
                f"{name} line {number}: duplicate key {exc.args[0]!r}; give each key once"
            ) from exc
        if not isinstance(obj, dict):
            raise InputError(f"{name} line {number}: expected a JSON object per line")
        try:
            json.dumps(obj, ensure_ascii=False).encode("utf-8")
        except UnicodeEncodeError as exc:
            raise InputError(
                f"{name} line {number}: contains text that is not valid Unicode (a lone "
                "surrogate escape such as \\ud800); fix or remove that character"
            ) from exc
        out.append((number, obj))
    return out


def _read_csv(text: str, name: str) -> list[tuple[int, dict[str, Any]]]:
    previous_limit = csv.field_size_limit(_CSV_FIELD_LIMIT)
    try:
        return _parse_csv(text, name)
    finally:
        csv.field_size_limit(previous_limit)


def _parse_csv(text: str, name: str) -> list[tuple[int, dict[str, Any]]]:
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    header: list[str] | None = None
    out: list[tuple[int, dict[str, Any]]] = []
    previous = 0
    while True:
        start = previous + 1
        try:
            row = next(reader, None)
        except csv.Error as exc:
            raise InputError(
                f"{name} line {start}: malformed CSV ({exc}); check for an unclosed or stray quote"
            ) from exc
        if row is None:
            break
        previous = reader.line_num
        if not row:
            continue
        if header is None:
            header = [h.strip() for h in row]
            for column in header:
                if header.count(column) > 1:
                    raise InputError(f"{name} line {start}: column {column!r} appears twice")
            continue
        if len(row) > len(header):
            raise InputError(
                f"{name} line {start}: {len(row)} fields but the header has {len(header)}; "
                "check for an unquoted comma"
            )
        row = row + [""] * (len(header) - len(row))
        out.append((start, dict(zip(header, row, strict=True))))
    return out


def _is_blank(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _record_id(record: dict[str, Any], where: str) -> str:
    value = record.get("id")
    if _is_blank(value):
        raise InputError(f"{where}: missing or empty 'id'; every row needs an id")
    return str(value).strip()


def _columns(records: list[tuple[int, dict[str, Any]]]) -> list[str]:
    seen: dict[str, None] = {}
    for _, record in records:
        for key in record:
            seen.setdefault(key, None)
    return list(seen)


def load_labels(path: str | os.PathLike[str], *, kind: str = "binary") -> LabelSet:
    r"""Load binary human labels from a JSONL or CSV file.

    Two shapes are accepted, detected from the columns:

    * **wide**: ``id`` plus ``human_label`` (one annotator, named ``human``) or several
      ``human_label_<annotator>`` columns. If an ``output`` column is present, an
      :class:`~judge_checker.models.Item` is built per row (``input``, ``output_b`` and
      ``reference`` are used when present; other columns go to ``metadata``).
    * **long**: ``id``, ``annotator``, ``label``; one row per label.

    Empty cells and JSON ``null`` are missing labels (stored as ``nan``). Ids are read as
    strings, so ``7`` and ``"7"`` are the same id.

    Raises
    ------
    InputError
        With the file name and line number for any problem in the input.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> p = pathlib.Path(tempfile.mkdtemp()) / "labels.csv"
    >>> _ = p.write_text("id,human_label\na,pass\nb,\n")
    >>> ls = load_labels(p)
    >>> ls.ids, ls.annotators, ls.matrix.tolist()
    (['a', 'b'], ['human'], [[1.0], [nan]])
    """
    _check_kind(kind)
    records = read_records(path)
    name = Path(path).name
    columns = _columns(records)
    if "annotator" in columns and "label" in columns:
        return _load_long(records, name, kind)
    return _load_wide(records, name, columns, kind)


def _load_wide(
    records: list[tuple[int, dict[str, Any]]], name: str, columns: list[str], kind: str
) -> LabelSet:
    prefix = "human_label_"
    named = [c for c in columns if c.startswith(prefix) and len(c) > len(prefix)]
    if "human_label" in columns and named:
        raise InputError(
            f"{name}: has both 'human_label' and {', '.join(repr(c) for c in named)}; "
            "use one or the other"
        )
    if "human_label" in columns:
        label_cols, annotators = ["human_label"], ["human"]
    elif named:
        label_cols, annotators = named, [c[len(prefix) :] for c in named]
    else:
        raise InputError(
            f"{name}: no label column found (columns: {', '.join(columns)}). Use a wide file "
            "with 'human_label' or 'human_label_<annotator>' columns, or a long file with "
            "'id', 'annotator' and 'label' columns"
        )
    with_items = "output" in columns
    reserved = {"id", "output", "input", "output_b", "reference", *label_cols}

    ids: list[str] = []
    first_line: dict[str, int] = {}
    items: list[Item] = []
    parsed: list[list[int | str | None]] = []
    for number, record in records:
        where = f"{name} line {number}"
        item_id = _record_id(record, where)
        if item_id in first_line:
            raise InputError(
                f"{where}: duplicate id {item_id!r} (first seen on line {first_line[item_id]}); "
                "ids must be unique"
            )
        first_line[item_id] = number
        ids.append(item_id)
        parsed.append([_parse_label(kind, record.get(c), where) for c in label_cols])
        if with_items:
            if _is_blank(record.get("output")):
                raise InputError(f"{where}: 'output' is empty; fill it in or drop the column")

            def optional(key: str, record: dict[str, Any] = record) -> str | None:
                value = record.get(key)
                return None if _is_blank(value) else str(value)

            items.append(
                Item(
                    id=item_id,
                    input=optional("input"),
                    output=str(record["output"]),
                    output_b=optional("output_b"),
                    reference=optional("reference"),
                    metadata={k: v for k, v in record.items() if k not in reserved},
                )
            )
    matrix, categories = _encode(parsed, kind)
    return LabelSet(
        ids=ids,
        annotators=annotators,
        matrix=matrix,
        items=items,
        kind=kind,  # type: ignore[arg-type]
        categories=categories,
    )


def _load_long(records: list[tuple[int, dict[str, Any]]], name: str, kind: str) -> LabelSet:
    ids: dict[str, int] = {}
    annotators: dict[str, int] = {}
    cells: dict[tuple[int, int], tuple[int, int | str | None]] = {}
    for number, record in records:
        where = f"{name} line {number}"
        item_id = _record_id(record, where)
        annotator = record.get("annotator")
        if _is_blank(annotator):
            raise InputError(f"{where}: missing or empty 'annotator'")
        row = ids.setdefault(item_id, len(ids))
        col = annotators.setdefault(str(annotator).strip(), len(annotators))
        if (row, col) in cells:
            raise InputError(
                f"{where}: duplicate label for id {item_id!r} and annotator "
                f"{str(annotator).strip()!r} (first seen on line {cells[(row, col)][0]})"
            )
        cells[(row, col)] = (number, _parse_label(kind, record.get("label"), where))
    grid: list[list[int | str | None]] = [[None] * len(annotators) for _ in ids]
    for (row, col), (_, label) in cells.items():
        grid[row][col] = label
    matrix, categories = _encode(grid, kind)
    return LabelSet(
        ids=list(ids),
        annotators=list(annotators),
        matrix=matrix,
        items=[],
        kind=kind,  # type: ignore[arg-type]
        categories=categories,
    )


def load_items(path: str | os.PathLike[str]) -> list[Item]:
    r"""Load items for a judge to score (no labels needed).

    Required columns: ``id`` and ``output``. Optional: ``input``, ``output_b`` and
    ``reference``; any other column goes into ``Item.metadata``.

    Raises
    ------
    InputError
        For a missing file, a duplicate id, or a row without ``output``, naming the line.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "items.jsonl"
    >>> _ = path.write_text('{"id": "a", "input": "2+2?", "output": "4"}\n')
    >>> [(i.id, i.output) for i in load_items(path)]
    [('a', '4')]
    """
    name = Path(path).name
    records = read_records(path)
    if not records:
        raise InputError(f"{name} has no rows; give one item per row with id and output")
    reserved = {"id", "output", "input", "output_b", "reference"}
    first_line: dict[str, int] = {}
    items: list[Item] = []
    for number, record in records:
        where = f"{name} line {number}"
        item_id = _record_id(record, where)
        if item_id in first_line:
            raise InputError(
                f"{where}: duplicate id {item_id!r} (first seen on line {first_line[item_id]}); "
                "ids must be unique"
            )
        first_line[item_id] = number
        if _is_blank(record.get("output")):
            raise InputError(f"{where}: 'output' is missing or empty; every item needs one")

        def optional(key: str, record: dict[str, Any] = record) -> str | None:
            value = record.get(key)
            return None if _is_blank(value) else str(value)

        items.append(
            Item(
                id=item_id,
                input=optional("input"),
                output=str(record["output"]),
                output_b=optional("output_b"),
                reference=optional("reference"),
                metadata={k: v for k, v in record.items() if k not in reserved},
            )
        )
    return items


def load_verdicts(
    path: str | os.PathLike[str], *, judge_id: str = "judge", kind: str = "binary"
) -> list[Verdict]:
    r"""Load verdicts a judge has already produced (no LLM calls).

    Required columns are ``id`` and ``judge_label``. Optional columns: ``sample_index``
    (default 0), ``judge_id`` (overrides the argument per row) and ``raw``. Labels are
    normalised to ``1`` (pass) and ``0`` (fail) for ``kind="binary"``, to whole numbers for
    ``"ordinal"`` and to trimmed text for ``"nominal"``.

    Raises
    ------
    InputError
        With the file name and line number, including for a blank ``judge_label``.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> p = pathlib.Path(tempfile.mkdtemp()) / "verdicts.csv"
    >>> _ = p.write_text("id,judge_label\na,pass\nb,fail\n")
    >>> [(v.item_id, v.label) for v in load_verdicts(p)]
    [('a', 1), ('b', 0)]
    """
    _check_kind(kind)
    records = read_records(path)
    name = Path(path).name
    columns = _columns(records)
    if "id" not in columns or "judge_label" not in columns:
        raise InputError(
            f"{name}: needs 'id' and 'judge_label' columns (columns: {', '.join(columns)})"
        )
    out: list[Verdict] = []
    first_line: dict[tuple[str, str, int], int] = {}
    for number, record in records:
        where = f"{name} line {number}"
        item_id = _record_id(record, where)
        label = _parse_label(kind, record.get("judge_label"), where)
        if label is None:
            raise InputError(
                f"{where}: judge_label is empty; the judge must return a verdict for every "
                "row, so fill it in or remove the row"
            )
        raw_index = record.get("sample_index")
        try:
            sample_index = 0 if _is_blank(raw_index) else int(str(raw_index).strip())
        except ValueError:
            raise InputError(f"{where}: sample_index {raw_index!r} is not an integer") from None
        if sample_index < 0:
            raise InputError(f"{where}: sample_index must be 0 or more, got {sample_index}")
        row_judge = record.get("judge_id")
        row_judge_id = judge_id if _is_blank(row_judge) else str(row_judge).strip()
        key = (row_judge_id, item_id, sample_index)
        if key in first_line:
            raise InputError(
                f"{where}: duplicate verdict for id {item_id!r} sample {sample_index} "
                f"(first seen on line {first_line[key]})"
            )
        first_line[key] = number
        raw = record.get("raw")
        out.append(
            Verdict(
                item_id=item_id,
                label=label,
                raw=None if _is_blank(raw) else str(raw),
                sample_index=sample_index,
                judge_id=row_judge_id,
            )
        )
    return out


def category_names(labels: LabelSet, verdicts: list[Verdict]) -> list[str]:
    """Nominal category names: the human categories, then the judge-only ones (sorted).

    Human codes in ``labels.matrix`` index the start of this list, so they stay valid when the
    judge uses a category the humans never did. Empty for non-nominal label sets.

    Examples
    --------
    >>> import numpy as np
    >>> ls = LabelSet(
    ...     ids=["1"], annotators=["h"], matrix=np.zeros((1, 1)), items=[],
    ...     kind="nominal", categories=["a"],
    ... )
    >>> category_names(ls, [Verdict(item_id="1", label="z", judge_id="j")])
    ['a', 'z']
    """
    if labels.kind == "pairwise":
        return list(PAIRWISE_LABELS)
    if labels.kind != "nominal":
        return []
    seen = set(labels.categories)
    extra = {
        name
        for v in verdicts
        if v.sample_index == 0
        and (name := parse_nominal_label(v.label, where=f"verdict for id {v.item_id!r}"))
        is not None
        and name not in seen
    }
    return [*labels.categories, *sorted(extra)]


def align_verdicts(labels: LabelSet, verdicts: list[Verdict]) -> NDArray[np.float64]:
    """Return the judge's sample-0 verdict for each labelled item, in ``labels.ids`` order.

    Verdicts with ``sample_index`` other than 0 are ignored. Binary verdicts become ``1.0`` and
    ``0.0``, ordinal verdicts the whole numbers, nominal verdicts codes into
    :func:`category_names`.

    Raises
    ------
    InputError
        If a labelled id has no verdict, a verdict id is not among the labelled ids, or a
        verdict label is not valid for the label kind.

    Examples
    --------
    >>> import numpy as np
    >>> ls = LabelSet(ids=["a", "b"], annotators=["h"], matrix=np.ones((2, 1)), items=[])
    >>> vs = [Verdict(item_id=i, label=x, judge_id="j") for i, x in [("b", 0), ("a", 1)]]
    >>> align_verdicts(ls, vs).tolist()
    [1.0, 0.0]
    """
    by_id = {v.item_id: v for v in verdicts if v.sample_index == 0}
    known = set(labels.ids)
    missing = [i for i in labels.ids if i not in by_id]
    unknown = sorted({v.item_id for v in verdicts if v.item_id not in known})
    problems: list[str] = []
    if missing:
        problems.append(f"{len(missing)} labelled items have no verdict (first {_first(missing)})")
    if unknown:
        problems.append(
            f"{len(unknown)} verdict ids are not in the labels (first {_first(unknown)})"
        )
    if problems:
        raise InputError(
            "; ".join(problems) + ". Check that the labels and verdicts files come from the "
            "same item set and that ids were not changed"
        )
    codes = {name: float(i) for i, name in enumerate(category_names(labels, verdicts))}
    values: list[float] = []
    for item_id in labels.ids:
        where = f"verdict for id {item_id!r}"
        label = _parse_label(labels.kind, by_id[item_id].label, where)
        if label is None:
            raise InputError(f"{where}: label is empty")
        values.append(codes[str(label)] if labels.kind in ("nominal", "pairwise") else float(label))
    return np.array(values, dtype=np.float64)


def _first(ids: list[str]) -> str:
    return ", ".join(ids[:5])


def load_trials(path: str | os.PathLike[str]) -> dict[str, list[int]]:
    r"""Group binary trials by task.

    Examples
    --------
    >>> import tempfile
    >>> p = Path(tempfile.mkdtemp()) / "trials.csv"
    >>> _ = p.write_text("id,label\na,pass\na,fail\n")
    >>> load_trials(p)
    {'a': [1, 0]}
    """
    trials: dict[str, list[int]] = {}
    for line, row in _read_records(path, empty_message="no trials found: add id,label rows"):
        where = f"{Path(path).name} line {line}"
        task = _record_id(row, where)
        label = parse_label("binary", row.get("label"), where=where)
        trials.setdefault(task, []).append(int(label))
    return trials
