"""Read exported MLflow traces: a judge's own verdicts and, if recorded, human feedback.

Written against the trace format of MLflow 3.19.0. See ``docs/integrations/mlflow.md``.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from judge_checker.adapters._save import save_for_validate
from judge_checker.errors import InputError
from judge_checker.io import read_records
from judge_checker.models import Item, LabelSet, Verdict

__all__ = ["MlflowResults", "load_mlflow"]

_HUMAN, _LLM, _CODE = "HUMAN", "LLM_JUDGE", "CODE"
_VALUES: dict[str | float, int] = {"yes": 1, "no": 0}  # and true and false, see _label
_RUN = "mlflow.assessment.sourceRunId"
# Set on feedback about a whole conversation, which MLflow stores on the first trace of it.
_SESSION = ("mlflow.trace.session", "mlflow.assessment.onlineScoringSessionId")


@dataclass(frozen=True)
class MlflowResults:
    """What :func:`load_mlflow` read; every trace in the file is accounted for once.

    ``items``, ``verdicts`` and ``labels`` hold the traces the judge passed or failed.
    ``unrated``, ``unused_ratings``, ``overridden``, ``updated`` and ``no_output`` point at some
    of them. The other fields name traces that are left out, because they have no verdict to
    compare.

    Attributes
    ----------
    items, verdicts, labels
        Aligned by trace id. ``labels`` has a column for each reviewer.
    unrated
        A judge verdict but no human label; the label is missing (``nan``).
    unused_ratings
        Human feedback that is not used as a label, by trace id, with the reasons.
    overridden
        Someone replaced the judge's feedback. The verdict is the judge's original.
    updated
        The judge's feedback was changed in place. MLflow does not keep the earlier value, so
        the verdict may not be the judge's own.
    no_output
        A verdict, but no output in the file, so the item's output is empty.
    judge_errors
        The judge failed.
    no_verdict
        The judge's feedback has no value.
    not_judged
        No feedback from this judge on the trace as a whole.
    several_judges
        More than one result from this judge; ``run_id`` may tell them apart.
    other_values
        The judge's value by trace id where it is neither pass nor fail, such as ``"unknown"``.

    Examples
    --------
    >>> empty = LabelSet(ids=[], annotators=["human"], matrix=np.empty((0, 1)), items=[])
    >>> MlflowResults([], [], empty, [], {}, [], [], [], ["tr-1"], [], [], [], {}).n_rated
    0
    """

    items: list[Item]
    verdicts: list[Verdict]
    labels: LabelSet
    unrated: list[str]
    unused_ratings: dict[str, list[str]]
    overridden: list[str]
    updated: list[str]
    no_output: list[str]
    judge_errors: list[str]
    no_verdict: list[str]
    not_judged: list[str]
    several_judges: list[str]
    other_values: dict[str, Any]

    @property
    def n_rated(self) -> int:
        """Number of traces with both a judge verdict and a human label.

        Examples
        --------
        >>> labels = LabelSet(["a", "b"], ["ann"], np.array([[1.0], [np.nan]]), [])
        >>> MlflowResults([], [], labels, ["b"], {}, [], [], [], [], [], [], [], {}).n_rated
        1
        """
        return self.labels.n_items - len(self.unrated)

    def save(self, directory: str | os.PathLike[str]) -> tuple[Path, Path]:
        """Write ``labels.jsonl`` and ``verdicts.jsonl`` for ``validate`` and return the paths.

        Several reviewers get a ``human_label_<reviewer>`` column each.

        Raises
        ------
        InputError
            If there are no human labels to write and the directory already has a
            ``labels.jsonl``, which may hold labels you filled in.

        Examples
        --------
        >>> import tempfile
        >>> labels = LabelSet(["tr-1"], ["ann", "bo"], np.array([[1.0, np.nan]]), [])
        >>> verdicts = [Verdict(item_id="tr-1", label=0, judge_id="correctness")]
        >>> results = MlflowResults([], verdicts, labels, [], {}, [], [], [], [], [], [], [], {})
        >>> labels_path, verdicts_path = results.save(tempfile.mkdtemp())
        >>> labels_path.read_text().strip()
        '{"id": "tr-1", "human_label_ann": 1, "human_label_bo": null}'
        """
        existing = Path(directory) / "labels.jsonl"
        if self.n_rated == 0 and existing.exists():
            raise InputError(
                f"{existing} already exists and may hold your labels; save to another directory"
            )
        return save_for_validate(self.labels, self.verdicts, directory)


def load_mlflow(
    path: str | os.PathLike[str],
    *,
    judge: str | None = None,
    human: str | None = None,
    run_id: str | None = None,
    values: Mapping[str | float, int] | None = None,
) -> MlflowResults:
    r"""Read a judge's verdicts, and human feedback if recorded, from exported MLflow traces.

    Accepts what ``mlflow traces search --output jsonl`` (or ``json``) and ``mlflow traces get``
    print, and files with one ``Trace.to_json()`` per line. MLflow itself is not needed.

    MLflow keeps the judge's and people's feedback side by side on the trace, often under one
    name. They are told apart by the source type MLflow records. If someone replaced the judge's
    feedback, the verdict is still the judge's original, and the replacement is not used as a
    human label: people replace the verdicts they disagree with, so replacements alone would
    make any judge look bad.

    Parameters
    ----------
    path
        The exported traces: ``.jsonl`` with a trace per line, or ``.json``.
    judge
        Name of the judge's feedback. Not needed when only one name has feedback from an LLM
        judge.
    human
        Name of the human feedback. By default the judge's name. Capital letters do not matter.
    run_id
        Only read the judge's results from this evaluation run. Needed when the same traces were
        evaluated more than once. Human feedback is read whatever its run.
    values
        How to read values other than true and ``"yes"`` (pass, 1) and false and ``"no"``
        (fail, 0), for example ``{"good": 1, "poor": 0}``. Used for the judge and for people.

    Raises
    ------
    InputError
        For a file that is not an MLflow trace export, a duplicate trace, an export that stops at
        a page, a file where the judge cannot be identified, or a judge of whole conversations.

    Examples
    --------
    The judge passed this answer and a person failed it:

    >>> import tempfile
    >>> def feedback(source: str, value: object) -> dict[str, Any]:
    ...     return {
    ...         "assessment_name": "correctness", "feedback": {"value": value},
    ...         "source": {"source_type": source, "source_id": "x"},
    ...     }
    >>> marks = [feedback("LLM_JUDGE", "yes"), feedback("HUMAN", False)]
    >>> trace = {"info": {"trace_id": "tr-1", "assessments": marks}, "data": {"spans": []}}
    >>> export = Path(tempfile.mkdtemp()) / "traces.jsonl"
    >>> _ = export.write_text(json.dumps(trace))
    >>> results = load_mlflow(export)
    >>> results.verdicts[0].label, results.labels.matrix.tolist()
    (1, [[0.0]])
    """
    name = Path(path).name
    known = _known_values(values)
    traces = _read_traces(Path(path))
    feedback = [a for trace in traces for a in _assessments(trace, name) if "feedback" in a]
    judge, kind = _find_judge(judge, feedback, name)
    judge_feedback = [a for a in feedback if _is_judge(a, judge, kind)]
    runs = {str(r) for a in judge_feedback if (r := _metadata(a).get(_RUN))}
    if run_id is not None and run_id not in runs:
        raise InputError(f"{name}: no {judge!r} feedback from run {run_id!r}; found: {_list(runs)}")
    if any(key in _metadata(a) for a in judge_feedback for key in _SESSION):
        raise InputError(
            f"{name}: {judge!r} judges whole conversations, which this adapter does not read"
        )
    if human is not None:
        people = {str(a["assessment_name"]) for a in feedback if _source(a) == _HUMAN}
        if _key(human) not in map(_key, people):
            raise InputError(f"{name}: no human feedback named {human!r}; found: {_list(people)}")
    items: list[Item] = []
    verdicts: list[Verdict] = []
    labels: list[dict[str, int]] = []
    unrated: list[str] = []
    unused_ratings: dict[str, list[str]] = {}
    overridden: list[str] = []
    updated: list[str] = []
    no_output: list[str] = []
    judge_errors: list[str] = []
    no_verdict: list[str] = []
    not_judged: list[str] = []
    several: list[str] = []
    other_values: dict[str, Any] = {}
    seen: set[str] = set()
    for trace in traces:
        item_id = trace["info"]["trace_id"]
        if item_id in seen:
            raise InputError(f"{name} {item_id}: this trace appears twice")
        seen.add(item_id)
        assessments = _assessments(trace, name)
        root = _root_span(trace)
        results = [
            a
            for a in assessments
            if _is_judge(a, judge, kind)
            and _on_whole_trace(a, root)
            and (run_id is None or _metadata(a).get(_RUN) == run_id)
        ]
        # A result the judge itself replaced with a newer one is not a second verdict.
        replaced = {a.get("overrides") for a in results} - {None}
        results = [a for a in results if a.get("assessment_id") not in replaced]
        if len(results) != 1:
            (several if results else not_judged).append(item_id)
            continue
        result = results[0]
        if _error(result):
            judge_errors.append(item_id)
            continue
        value = _dict(result["feedback"]).get("value")
        if value is None:
            no_verdict.append(item_id)
            continue
        label = _label(value, known)
        if label is None:
            other_values[item_id] = value
            continue
        if result.get("valid") is False:
            overridden.append(item_id)
        if result.get("last_update_time") != result.get("create_time"):
            updated.append(item_id)
        ratings, unused = _ratings(assessments, human or judge, root, known)
        labels.append(ratings)
        if not ratings:
            unrated.append(item_id)
        if unused:
            unused_ratings[item_id] = unused
        rationale = result.get("rationale")
        raw = rationale if isinstance(rationale, str) else None
        verdicts.append(Verdict(item_id=item_id, label=label, raw=raw, judge_id=judge))
        output = _attribute(root, "mlflow.spanOutputs")
        if output is None:
            no_output.append(item_id)
        items.append(_item(trace, assessments, root, output or ""))
    if other_values and not verdicts:
        found = _list({repr(value) for value in other_values.values()})
        raise InputError(
            f"{name}: {judge!r} never gave yes, no, true or false; values found: {found}. Say "
            "which count as a pass (1) or a fail (0) with values"
        )
    if several and not verdicts and len(runs) > 1 and run_id is None:
        raise InputError(
            f"{name}: {judge!r} judged these traces in several runs; choose one with run_id "
            f"(found: {_list(runs)})"
        )
    reviewers = sorted({reviewer for ratings in labels for reviewer in ratings}) or ["human"]
    matrix = [[ratings.get(reviewer, np.nan) for reviewer in reviewers] for ratings in labels]
    return MlflowResults(
        items=items,
        verdicts=verdicts,
        labels=LabelSet(
            ids=[item.id for item in items],
            annotators=reviewers,
            matrix=np.array(matrix, dtype=np.float64).reshape(-1, len(reviewers)),
            items=items,
        ),
        unrated=unrated,
        unused_ratings=unused_ratings,
        overridden=overridden,
        updated=updated,
        no_output=no_output,
        judge_errors=judge_errors,
        no_verdict=no_verdict,
        not_judged=not_judged,
        several_judges=several,
        other_values=other_values,
    )


def _known_values(values: Mapping[str | float, int] | None) -> dict[str | float, int]:
    if any(isinstance(value, bool) for value in values or {}):
        raise InputError("values must not list True or False; they are always a pass and a fail")
    if any(label not in (0, 1) for label in (values or {}).values()):
        raise InputError("values must map each value to 1 (pass) or 0 (fail)")
    extra = {_key(v) if isinstance(v, str) else v: label for v, label in (values or {}).items()}
    return {**_VALUES, **extra}


def _read_traces(path: Path) -> list[dict[str, Any]]:
    """Return the traces, whichever of the export shapes the file has."""
    name, suffix = path.name, path.suffix.lower()
    if suffix not in (".jsonl", ".json"):
        raise InputError(f"{name}: unsupported file type {suffix!r}; export .jsonl or .json")
    if suffix == ".jsonl":
        traces: Any = [record for _, record in read_records(path)]
    else:
        data = _read_json(path)
        if _dict(data).get("next_page_token"):
            raise InputError(
                f"{name}: the export stops after one page and more traces follow; export them all "
                "(see docs/integrations/mlflow.md)"
            )
        traces = data.get("traces", [data]) if isinstance(data, dict) else data
    if not isinstance(traces, list) or not all(
        isinstance(_dict(_dict(trace).get("info")).get("trace_id"), str) for trace in traces
    ):
        raise InputError(f"{name}: not an MLflow 3 trace export; expected info.trace_id")
    if not traces:
        raise InputError(f"{name}: the export has no traces")
    return traces


def _read_json(path: Path) -> Any:
    name = path.name
    if not path.is_file():
        raise InputError(f"{name}: file not found ({path})")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        json.dumps(data, ensure_ascii=False).encode("utf-8")  # a lone surrogate fails here
    except json.JSONDecodeError as exc:
        raise InputError(f"{name} line {exc.lineno}: invalid JSON ({exc.msg})") from exc
    except UnicodeError as exc:
        raise InputError(f"{name}: contains text that is not valid Unicode ({exc})") from exc
    return data


def _assessments(trace: dict[str, Any], name: str) -> list[dict[str, Any]]:
    info = trace["info"]
    assessments = info.get("assessments") or []
    for a in assessments:
        if not _dict(a).get("assessment_name") or not _source(a):
            raise InputError(
                f"{name} {info['trace_id']}: an assessment has no name or source; export whole "
                "traces, without --extract-fields"
            )
    return list(assessments)


def _find_judge(judge: str | None, feedback: list[dict[str, Any]], name: str) -> tuple[str, str]:
    """Return the judge's feedback name and the source type its verdicts have."""
    sources: dict[str, set[str]] = {}
    for a in feedback:
        if _source(a) in (_LLM, _CODE):
            sources.setdefault(str(a["assessment_name"]), set()).add(_source(a))
    llm = {n for n, types in sources.items() if _LLM in types}
    if judge is None:
        if len(llm) != 1:
            problem = "several LLM judges" if llm else "no feedback from an LLM judge"
            raise InputError(
                f"{name}: {problem}; choose the judge with judge (found: {_list(llm or sources)})"
            )
        judge = next(iter(llm))
    elif judge not in sources:
        raise InputError(f"{name}: no judge feedback named {judge!r}; found: {_list(sources)}")
    return judge, _LLM if judge in llm else _CODE


def _is_judge(a: dict[str, Any], judge: str, kind: str) -> bool:
    """Tell whether this is a result of the judge.

    MLflow stores an exception in any scorer, LLM judges included, with the source type CODE.
    """
    if "feedback" not in a or a["assessment_name"] != judge:
        return False
    return _source(a) == kind or (_source(a) == _CODE and _error(a))


def _ratings(
    assessments: list[dict[str, Any]],
    human: str,
    root: dict[str, Any],
    known: Mapping[str | float, int],
) -> tuple[dict[str, int], list[str]]:
    """Return each reviewer's label, and why any other human feedback is not used."""
    by_id = {a.get("assessment_id"): a for a in assessments}
    given: dict[str, set[int]] = {}
    unused: list[str] = []
    for a in assessments:
        if "feedback" not in a or _source(a) != _HUMAN or _key(a["assessment_name"]) != _key(human):
            continue
        if a.get("valid") is False:  # replaced by newer feedback, which is read instead
            continue
        reviewer = str(_dict(a["source"]).get("source_id") or "").strip() or "human"
        value = _dict(a["feedback"]).get("value")
        label = _label(value, known)
        if _is_correction(a, by_id):
            unused.append(f"{reviewer}: replaces a verdict")
        elif not _on_whole_trace(a, root):
            unused.append(f"{reviewer}: on a single span")
        elif label is None:
            unused.append(f"{reviewer}: {value!r} is neither pass nor fail")
        else:
            given.setdefault(reviewer, set()).add(label)
    # MLflow's own UI signs everyone as "User", so these can also be two people.
    unused += [f"{reviewer}: both pass and fail" for reviewer in given if len(given[reviewer]) > 1]
    return {reviewer: min(both) for reviewer, both in given.items() if len(both) == 1}, unused


def _is_correction(a: dict[str, Any], by_id: Mapping[Any, dict[str, Any]]) -> bool:
    """Tell whether human feedback replaces, directly or not, feedback that is not human.

    Feedback that replaces something no longer in the file counts as a correction too, because
    nothing shows that it was not one.
    """
    passed = set()
    while target := a.get("overrides"):
        if target in passed or target not in by_id or _source(by_id[target]) != _HUMAN:
            return True
        passed.add(target)
        a = by_id[target]
    return False


def _label(value: object, known: Mapping[str | float, int]) -> int | None:
    """Return 1, 0 or None. A number counts only when listed: 1 can be the worst of 1 to 5."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, str):
        return known.get(_key(value))
    return known.get(value) if isinstance(value, int | float) else None


def _root_span(trace: dict[str, Any]) -> dict[str, Any]:
    spans = _dict(trace.get("data")).get("spans") or []
    return next((s for s in map(_dict, spans) if s and not s.get("parent_span_id")), {})


def _on_whole_trace(a: dict[str, Any], root: dict[str, Any]) -> bool:
    """Tell whether feedback is on the trace or its root span, not on a step inside it.

    Spans have their id in base64 and assessments in hexadecimal. Without spans in the file the
    two kinds of feedback cannot be told apart.
    """
    span_id = a.get("span_id")
    if not span_id or not root:
        return True
    root_id = str(root.get("span_id"))
    try:
        return span_id in (root_id, base64.b64decode(root_id, validate=True).hex())
    except binascii.Error:
        return bool(span_id == root_id)


def _attribute(span: dict[str, Any], key: str) -> str | None:
    """Return a span attribute as text; MLflow stores each one as JSON in a string."""
    value = _dict(span.get("attributes")).get(key)
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return str(value)
    return _text(value)


def _item(
    trace: dict[str, Any], assessments: list[dict[str, Any]], root: dict[str, Any], output: str
) -> Item:
    """Build the item, without any feedback, so that whoever labels it does not see a verdict."""
    info = trace["info"]
    expected = {
        str(a["assessment_name"]): _expectation(_dict(a["expectation"]))
        for a in assessments
        if "expectation" in a and a.get("valid") is not False
    }
    tags = {k: v for k, v in _dict(info.get("tags")).items() if not k.startswith("mlflow.")}
    metadata = {"state": info.get("state"), "tags": tags, "expectations": expected}
    return Item(
        id=info["trace_id"],
        input=_attribute(root, "mlflow.spanInputs"),
        output=output,
        reference=_text(expected.get("expected_response")),
        metadata={key: value for key, value in metadata.items() if value},
    )


def _expectation(expectation: dict[str, Any]) -> Any:
    """Return the expected value; MLflow stores lists and objects as JSON in a string."""
    if "serialized_value" not in expectation:
        return expectation.get("value")
    text = _dict(expectation["serialized_value"]).get("value")
    try:
        return json.loads(str(text))
    except json.JSONDecodeError:
        return text


def _source(a: dict[str, Any]) -> str:
    return str(_dict(a.get("source")).get("source_type") or "")


def _metadata(a: dict[str, Any]) -> dict[str, Any]:
    return _dict(a.get("metadata"))


def _error(a: dict[str, Any]) -> bool:
    return _dict(a["feedback"]).get("error") is not None


def _key(name: str) -> str:
    """Return the form in which MLflow compares names and yes/no values."""
    return str(name).strip().lower()


def _dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _text(value: object) -> str | None:
    if value is None or isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _list(names: Iterable[str]) -> str:
    return ", ".join(sorted(names)) or "none"
