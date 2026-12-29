"""Read a Promptfoo results export: the judge's verdicts and the human labels.

Written against the export format of Promptfoo 0.128.0. See ``docs/integrations/promptfoo.md``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from judge_checker.adapters._save import save_for_validate
from judge_checker.errors import InputError
from judge_checker.io import parse_binary_label, read_records
from judge_checker.models import Item, LabelSet, Verdict

__all__ = ["PromptfooResults", "load_promptfoo"]

_HUMAN = "human"  # the assertion type Promptfoo gives a manual rating
_ERROR = 2  # failureReason when the row errored; 1 only means that an assertion failed


@dataclass(frozen=True)
class PromptfooResults:
    """What :func:`load_promptfoo` read; every row of the export is accounted for once.

    ``items``, ``verdicts`` and ``labels`` hold the rows with one readable judge verdict. Rows
    nobody rated are among them with a missing (``nan``) label, and are also listed in
    ``unrated``. The other lists name rows that are left out, because they have no judge
    verdict to compare.

    Attributes
    ----------
    items, verdicts, labels
        Aligned by id. Ids are ``test-<testIdx>-prompt-<promptIdx>``, counted from 0.
    unrated
        A judge verdict but no human label: no manual pass/fail rating, or with ``human`` no label
        in the test's metadata.
    errored
        Promptfoo marked the row as an error, so there was nothing to judge.
    judge_errors
        The judge itself failed. Promptfoo stores this as a failed assertion.
    no_verdict
        No matching judge assertion, or one with weight 0, whose verdict Promptfoo overwrites.
    several_judges
        More than one matching judge assertion; choose one with ``metric``.

    Examples
    --------
    >>> empty = LabelSet(ids=[], annotators=["human"], matrix=np.empty((0, 1)), items=[])
    >>> PromptfooResults([], [], empty, [], ["test-0-prompt-0"], [], [], []).n_rated
    0
    """

    items: list[Item]
    verdicts: list[Verdict]
    labels: LabelSet
    unrated: list[str]
    errored: list[str]
    judge_errors: list[str]
    no_verdict: list[str]
    several_judges: list[str]

    @property
    def n_rated(self) -> int:
        """Number of rows with both a judge verdict and a human label.

        Examples
        --------
        >>> labels = LabelSet(["a", "b"], ["human"], np.array([[1.0], [np.nan]]), [])
        >>> PromptfooResults([], [], labels, ["b"], [], [], [], []).n_rated
        1
        """
        return self.labels.n_items - len(self.unrated)

    def save(self, directory: str | os.PathLike[str]) -> tuple[Path, Path]:
        """Write ``labels.jsonl`` and ``verdicts.jsonl`` for ``validate`` and return the paths.

        Examples
        --------
        >>> import tempfile
        >>> labels = LabelSet(["a"], ["human"], np.array([[1.0]]), [])
        >>> verdicts = [Verdict(item_id="a", label=0, judge_id="llm-rubric")]
        >>> results = PromptfooResults([], verdicts, labels, [], [], [], [], [])
        >>> labels_path, verdicts_path = results.save(tempfile.mkdtemp())
        >>> labels_path.read_text().strip()
        '{"id": "a", "human_label": 1}'
        """
        return save_for_validate(self.labels, self.verdicts, directory)


def load_promptfoo(
    path: str | os.PathLike[str],
    *,
    assertion_type: str = "llm-rubric",
    metric: str | None = None,
    human: str | None = None,
) -> PromptfooResults:
    r"""Read the judge's verdicts and the human labels from a Promptfoo export.

    Accepts the ``.json`` and ``.jsonl`` files the ``promptfoo`` command writes, and the JSON
    downloaded from its web viewer. Export after rating: ratings are saved in Promptfoo's
    database, not in files written earlier.

    A manual rating overrides the row's overall result, so the overall result is never read.
    The judge's label is its own assertion's ``pass`` and the human's is the ``pass`` of the
    ``human`` assertion the viewer adds. Each combination of test, repeat, provider and prompt
    is a separate item, because each has its own output.

    Parameters
    ----------
    path
        The export.
    assertion_type
        The judge assertion to check, such as ``"llm-rubric"`` (default), ``"g-eval"`` or
        ``"factuality"``. Its negated form (``not-llm-rubric``) counts too.
    metric
        Only read judge assertions with this ``metric`` name. Needed when a test has several
        assertions of this type.
    human
        Read the human labels from this key of each test's ``metadata``, such as
        ``"expected_label"`` in Promptfoo's LLM-as-a-judge guide, instead of from the manual
        ratings. Such a label describes one fixed answer, not whatever a live model replied.

    Raises
    ------
    InputError
        For a file that is not a Promptfoo export, a malformed or duplicate row, or an export
        with no matching judge assertion. With ``human``, also when no test has that key, a label
        is not pass or fail, or one label would cover different outputs of the same test.

    Examples
    --------
    The judge failed this answer and a person passed it. The overall result says pass:

    >>> import tempfile
    >>> judge = {"pass": False, "reason": "Rude", "assertion": {"type": "llm-rubric"}}
    >>> human = {"pass": True, "assertion": {"type": "human"}}
    >>> row = {
    ...     "testIdx": 0, "promptIdx": 0, "success": True, "failureReason": 1,
    ...     "response": {"output": "No."},
    ...     "gradingResult": {"pass": True, "componentResults": [judge, human]},
    ... }
    >>> export = Path(tempfile.mkdtemp()) / "results.json"
    >>> _ = export.write_text(json.dumps({"results": {"version": 3, "results": [row]}}))
    >>> results = load_promptfoo(export)
    >>> results.verdicts[0].label, results.labels.matrix.tolist()
    (0, [[1.0]])
    """
    name = Path(path).name
    rows = _read_rows(Path(path))
    if not rows:
        raise InputError(f"{name}: the export has no results")
    items: list[Item] = []
    verdicts: list[Verdict] = []
    labels: list[float] = []
    unrated: list[str] = []
    errored: list[str] = []
    judge_errors: list[str] = []
    no_verdict: list[str] = []
    several: list[str] = []
    seen: set[str] = set()
    types: set[str] = set()
    matched = False
    outputs: dict[object, Item] = {}
    if human is not None:
        _check_key(rows, human, name)
    for row in rows:
        item_id = _row_id(row, name)
        where = f"{name} {item_id}"
        if item_id in seen:
            raise InputError(f"{where}: this test and prompt appear twice; export one eval only")
        seen.add(item_id)
        if row.get("failureReason") == _ERROR:
            errored.append(item_id)
            continue
        components = _components(row)
        types.update(_type(c) for c in components)
        judges = [
            c
            for c in components
            if _type(c).removeprefix("not-") == assertion_type.removeprefix("not-")
            and (metric is None or _assertion(c).get("metric") == metric)
        ]
        matched = matched or bool(judges)
        if len(judges) > 1:
            several.append(item_id)
            continue
        if judges and _dict(judges[0].get("metadata")).get("graderError") is True:
            judge_errors.append(item_id)
            continue
        if not judges or _assertion(judges[0]).get("weight") == 0:
            no_verdict.append(item_id)
            continue
        item = _item(row, item_id)
        if human is None:
            label = _rating(components, where)
        else:
            value = _test_metadata(row).get(human)
            label = parse_binary_label(value, where=f"{where} metadata {human!r}")
            if label is not None:
                _check_same_output(outputs, row, item, human, name)
        if label is None:
            unrated.append(item_id)
        labels.append(np.nan if label is None else label)
        reason = judges[0].get("reason")
        verdicts.append(
            Verdict(
                item_id=item_id,
                label=_passed(judges[0], where, "judge assertion"),
                raw=reason if isinstance(reason, str) else None,
                judge_id=metric or assertion_type,
            )
        )
        items.append(item)
    if not matched and len(errored) < len(rows):
        wanted = repr(assertion_type) + (f" with metric {metric!r}" if metric else "")
        found = ", ".join(sorted(types - {"", _HUMAN})) or "none"
        raise InputError(
            f"{name}: no {wanted} assertion in the results (assertion types found: {found}); "
            "choose the judge with assertion_type and metric"
        )
    return PromptfooResults(
        items=items,
        verdicts=verdicts,
        labels=LabelSet(
            ids=[item.id for item in items],
            annotators=[human or _HUMAN],
            matrix=np.array(labels, dtype=np.float64).reshape(-1, 1),
            items=items,
        ),
        unrated=unrated,
        errored=errored,
        judge_errors=judge_errors,
        no_verdict=no_verdict,
        several_judges=several,
    )


def _read_rows(path: Path) -> list[dict[str, Any]]:
    """Return one dict per output, whichever of the three export shapes the file has."""
    name = path.name
    if path.suffix.lower() == ".jsonl":
        return [record for _, record in read_records(path)]
    if path.suffix.lower() != ".json":
        raise InputError(
            f"{name}: unsupported file type {path.suffix!r}; export .json or .jsonl from Promptfoo"
        )
    if not path.is_file():
        raise InputError(f"{name}: file not found ({path})")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        json.dumps(data, ensure_ascii=False).encode("utf-8")  # a lone surrogate fails here
    except json.JSONDecodeError as exc:
        raise InputError(f"{name} line {exc.lineno}: invalid JSON ({exc.msg})") from exc
    except UnicodeError as exc:
        raise InputError(f"{name}: contains text that is not valid Unicode ({exc})") from exc
    rows = _dict(_dict(data).get("results")).get("results")
    if rows is None and isinstance(_dict(data).get("body"), list):
        rows = _table_rows(data["body"])
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise InputError(
            f"{name}: not a Promptfoo export; expected results.results (from the promptfoo "
            "command) or head and body (downloaded from the web viewer)"
        )
    return rows


def _table_rows(body: list[Any]) -> list[Any]:
    """Flatten the web viewer's table: a row per test, a cell (or null) per prompt column."""
    return [
        {**cell, "testIdx": _dict(row).get("testIdx"), "promptIdx": column}
        for row in body
        for column, cell in enumerate(_dict(row).get("outputs") or [])
        if isinstance(cell, dict)
    ]


def _row_id(row: dict[str, Any], name: str) -> str:
    test, prompt = row.get("testIdx"), row.get("promptIdx")
    if type(test) is not int or type(prompt) is not int:
        raise InputError(
            f"{name}: a result has no testIdx or promptIdx; export the eval again with a "
            "current Promptfoo version"
        )
    return f"test-{test}-prompt-{prompt}"


def _components(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the row's assertion results.

    Promptfoo already lists the members of an assert-set here, next to a result for the set
    that holds a second copy of them, so nested results must not be read as well.
    """
    components = _dict(row.get("gradingResult")).get("componentResults")
    return [c for c in components if isinstance(c, dict)] if isinstance(components, list) else []


def _dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _assertion(component: dict[str, Any]) -> dict[str, Any]:
    return _dict(component.get("assertion"))


def _type(component: dict[str, Any]) -> str:
    return str(_assertion(component).get("type") or "")


def _passed(component: dict[str, Any], where: str, what: str) -> int:
    value = component.get("pass")
    if not isinstance(value, bool):
        raise InputError(f"{where}: the {what} has pass={value!r}; expected true or false")
    return int(value)


def _rating(components: list[dict[str, Any]], where: str) -> int | None:
    """Return the pass or fail given in the web viewer, or None if nobody rated the output."""
    ratings = [c for c in components if _type(c) == _HUMAN]
    if len(ratings) > 1:
        raise InputError(f"{where}: {len(ratings)} manual ratings; expected at most one")
    return _passed(ratings[0], where, "manual rating") if ratings else None


def _test_metadata(row: dict[str, Any]) -> dict[str, Any]:
    """Return the metadata written in the test; a provider can overwrite the row's own copy."""
    return _dict(_dict(row.get("testCase")).get("metadata"))


def _check_key(rows: list[dict[str, Any]], key: str, name: str) -> None:
    keys = {found for row in rows for found in _test_metadata(row)}
    if key not in keys:
        raise InputError(
            f"{name}: no test has {key!r} in its metadata (keys found: "
            f"{', '.join(sorted(keys)) or 'none'}); name the key that holds the human label"
        )


def _check_same_output(
    outputs: dict[object, Item], row: dict[str, Any], item: Item, key: str, name: str
) -> None:
    """Refuse to use one test's label for several outputs. Repeats share a repeatGroupId."""
    first = outputs.setdefault(row.get("repeatGroupId") or row.get("testIdx"), item)
    if first.output != item.output:
        raise InputError(
            f"{name}: {first.id} and {item.id} are different outputs of one test, so its "
            f"{key!r} label cannot describe both; put the labelled answer in the test and use "
            "one prompt with the echo provider, or rate each output in promptfoo view"
        )


def _text(value: object) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _item(row: dict[str, Any], item_id: str) -> Item:
    """Build the item; the table has the prompt and provider as text, the others as objects."""
    prompt, provider = row.get("prompt"), row.get("provider")
    raw = prompt.get("raw") if isinstance(prompt, dict) else prompt
    output = _dict(row.get("response")).get("output")
    metadata = {
        "provider": provider.get("id") if isinstance(provider, dict) else provider,
        "vars": row.get("vars") or _dict(row.get("testCase")).get("vars"),
        "repeat_group": row.get("repeatGroupId"),
        "repeat_index": row.get("repeatIndex"),
    }
    return Item(
        id=item_id,
        input=None if raw is None else _text(raw),
        output="" if output is None else _text(output),
        metadata={key: value for key, value in metadata.items() if value is not None},
    )
