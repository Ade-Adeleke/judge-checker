"""Read a DeepEval test run saved on disk: one metric's own verdicts.

Written against the test run format of DeepEval 4.3.7. See ``docs/integrations/deepeval.md``.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from judge_checker.adapters._save import save_for_validate
from judge_checker.errors import InputError
from judge_checker.models import Item, LabelSet, Verdict

__all__ = ["DeepEvalResults", "load_deepeval"]

# Each list numbers its test cases from 0, so the id needs to say which list it is.
_CASES = {"testCases": "test-case", "conversationalTestCases": "conversation"}


@dataclass(frozen=True)
class DeepEvalResults:
    """What :func:`load_deepeval` read; every test case in the file is accounted for once.

    ``items``, ``verdicts`` and ``labels`` hold the test cases the metric passed or failed.
    ``no_output`` points at some of them. The other lists name test cases that are left out,
    because they have no verdict to compare.

    Attributes
    ----------
    items, verdicts, labels
        Aligned by id. Ids are ``test-case-<order>`` or ``conversation-<order>``, counted from 0.
        Every label is missing (``nan``), because DeepEval's file has no human verdicts.
    no_output
        A verdict, but no output was saved with the test case, so the item's output is empty.
    judge_errors
        The metric failed or timed out. DeepEval stores this as a failed metric.
    no_verdict
        The metric ran without passing or failing: it has no threshold, or gave no score.
    not_run
        No result from this metric: it was skipped, or not used for this test case.
    several_judges
        More than one result from metrics with this name.

    Examples
    --------
    >>> empty = LabelSet(ids=[], annotators=["human"], matrix=np.empty((0, 1)), items=[])
    >>> DeepEvalResults([], [], empty, [], ["test-case-0"], [], [], []).judge_errors
    ['test-case-0']
    """

    items: list[Item]
    verdicts: list[Verdict]
    labels: LabelSet
    no_output: list[str]
    judge_errors: list[str]
    no_verdict: list[str]
    not_run: list[str]
    several_judges: list[str]

    def save(self, directory: str | os.PathLike[str]) -> tuple[Path, Path]:
        """Write ``labels.jsonl`` and ``verdicts.jsonl`` for ``validate`` and return the paths.

        Fill in ``human_label`` in ``labels.jsonl`` before running ``validate``.

        Raises
        ------
        InputError
            If the directory already has a ``labels.jsonl``, which may hold your labels.

        Examples
        --------
        >>> import tempfile
        >>> labels = LabelSet(["test-case-0"], ["human"], np.array([[np.nan]]), [])
        >>> verdicts = [Verdict(item_id="test-case-0", label=0, judge_id="Correctness [GEval]")]
        >>> results = DeepEvalResults([], verdicts, labels, [], [], [], [], [])
        >>> labels_path, verdicts_path = results.save(tempfile.mkdtemp())
        >>> labels_path.read_text().strip()
        '{"id": "test-case-0", "human_label": null}'
        """
        existing = Path(directory) / "labels.jsonl"
        if existing.exists():
            raise InputError(
                f"{existing} already exists and may hold your labels; save to another directory"
            )
        return save_for_validate(self.labels, self.verdicts, directory)


def load_deepeval(path: str | os.PathLike[str], *, metric: str | None = None) -> DeepEvalResults:
    r"""Read one metric's verdicts from a test run DeepEval saved as JSON.

    Accepts the ``test_run_<time>.json`` files DeepEval writes to its ``results_folder``, and
    ``.deepeval/.latest_run_full.json``. DeepEval itself is not needed.

    The verdict is the metric's own ``success``, as DeepEval recorded it. It is not worked out
    again from the score: before DeepEval 4.2.0 a lower score was better for some metrics, and
    the file does not say which. The test case's overall ``success`` is never read, because it
    combines all metrics. The file has no human verdicts, so every label is missing until you
    fill in the saved ``labels.jsonl``.

    Parameters
    ----------
    path
        The saved test run.
    metric
        Name of the metric to check, as in the file, such as ``"Correctness [GEval]"``. Not
        needed when the test run has only one.

    Raises
    ------
    InputError
        For a file that is not a DeepEval test run, a malformed or duplicate test case, a test
        run where the metric cannot be identified, or a metric that never passed or failed.

    Examples
    --------
    The second test case has a failed metric only because the judge could not be reached:

    >>> import tempfile
    >>> judged = {"name": "Correctness [GEval]", "score": 0.9, "threshold": 0.5, "success": True}
    >>> failed = {"name": "Correctness [GEval]", "success": False, "error": "Rate limit"}
    >>> cases = [
    ...     {"order": 0, "input": "2+2?", "actualOutput": "4", "metricsData": [judged]},
    ...     {"order": 1, "input": "3+3?", "actualOutput": "6", "metricsData": [failed]},
    ... ]
    >>> run = Path(tempfile.mkdtemp()) / "test_run.json"
    >>> _ = run.write_text(json.dumps({"testCases": cases}))
    >>> results = load_deepeval(run)
    >>> [(v.item_id, v.label) for v in results.verdicts], results.judge_errors
    ([('test-case-0', 1)], ['test-case-1'])
    """
    name = Path(path).name
    cases = _read_cases(Path(path))
    names = {str(m["name"]) for _, case in cases for m in _metrics(case) if m.get("name")}
    judge = _find_judge(metric, names, name)
    items: list[Item] = []
    verdicts: list[Verdict] = []
    no_output: list[str] = []
    judge_errors: list[str] = []
    no_verdict: list[str] = []
    not_run: list[str] = []
    several: list[str] = []
    seen: set[str] = set()
    for kind, case in cases:
        order = case.get("order")
        if type(order) is not int:
            raise InputError(f"{name}: a test case has no order")
        item_id = f"{_CASES[kind]}-{order}"
        if item_id in seen:
            raise InputError(f"{name} {item_id}: this test case appears twice")
        seen.add(item_id)
        results = [m for m in _metrics(case) if m.get("name") == judge]
        if len(results) != 1:
            (several if results else not_run).append(item_id)
            continue
        result = results[0]
        if result.get("error") is not None:
            judge_errors.append(item_id)
            continue
        success = result.get("success")
        if success is None or _is_missing(result.get("score")):
            no_verdict.append(item_id)
            continue
        if not isinstance(success, bool):
            raise InputError(
                f"{name} {item_id}: the metric has success={success!r}; expected true or false"
            )
        reason = result.get("reason")
        raw = reason if isinstance(reason, str) else None
        verdicts.append(Verdict(item_id=item_id, label=int(success), raw=raw, judge_id=judge))
        output = _conversation(case) if kind == "conversationalTestCases" else _output(case)
        if output is None:
            no_output.append(item_id)
        items.append(_item(case, item_id, output or ""))
    if no_verdict and not verdicts:
        raise InputError(
            f"{name}: {judge!r} never passed or failed a test case; give the metric a threshold "
            "in DeepEval and run it again"
        )
    return DeepEvalResults(
        items=items,
        verdicts=verdicts,
        labels=LabelSet(
            ids=[item.id for item in items],
            annotators=["human"],
            matrix=np.full((len(items), 1), np.nan),
            items=items,
        ),
        no_output=no_output,
        judge_errors=judge_errors,
        no_verdict=no_verdict,
        not_run=not_run,
        several_judges=several,
    )


def _read_cases(path: Path) -> list[tuple[str, dict[str, Any]]]:
    """Return every test case with the name of the list it is in."""
    name = path.name
    if not path.is_file():
        raise InputError(f"{name}: file not found ({path})")
    content = path.read_bytes()
    if content.startswith(b"SQLite format 3\0"):
        raise InputError(
            f"{name}: this is DeepEval's SQLite store; export one test run as JSON first (see "
            "docs/integrations/deepeval.md)"
        )
    try:
        data = json.loads(content.decode("utf-8-sig"))
        json.dumps(data, ensure_ascii=False).encode("utf-8")  # a lone surrogate fails here
    except json.JSONDecodeError as exc:
        raise InputError(f"{name} line {exc.lineno}: invalid JSON ({exc.msg})") from exc
    except UnicodeError as exc:
        raise InputError(f"{name}: contains text that is not valid Unicode ({exc})") from exc
    run = _dict(data)
    run = _dict(run.get("testRunData")) or run  # how .latest_test_run.json wraps it
    if not any(isinstance(run.get(kind), list) for kind in _CASES):
        raise InputError(
            f"{name}: not a DeepEval test run; expected testCases or conversationalTestCases"
        )
    cases = [(kind, case) for kind in _CASES for case in run.get(kind) or []]
    if not cases:
        raise InputError(f"{name}: the test run has no test cases")
    if not all(isinstance(case, dict) for _, case in cases):
        raise InputError(f"{name}: test cases must be objects")
    return cases


def _find_judge(metric: str | None, names: set[str], name: str) -> str:
    found = ", ".join(repr(n) for n in sorted(names))
    if not names:
        raise InputError(f"{name}: no test case has a metric result")
    if metric is None and len(names) > 1:
        raise InputError(f"{name}: several metrics; choose the judge with metric (found: {found})")
    if metric is not None and metric not in names:
        raise InputError(f"{name}: no metric named {metric!r}; metrics found: {found}")
    return metric or names.pop()


def _metrics(case: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the results for the test case itself.

    Metrics on its trace are already copied here, and metrics on single spans judge a step
    rather than the output, so nothing is read from ``trace``.
    """
    metrics = case.get("metricsData")
    return [m for m in metrics if isinstance(m, dict)] if isinstance(metrics, list) else []


def _is_missing(score: object) -> bool:
    return score is None or (isinstance(score, float) and math.isnan(score))


def _output(case: dict[str, Any]) -> str | None:
    return _text(case.get("actualOutput"))


def _conversation(case: dict[str, Any]) -> str | None:
    """Return the turns as text, with a ``role:`` in front of each."""
    turns = [_dict(turn) for turn in case.get("turns") or []]
    return "\n\n".join(f"{t.get('role')}: {t.get('content')}" for t in turns) or None


def _item(case: dict[str, Any], item_id: str, output: str) -> Item:
    """Build the item, without the score, so that whoever labels it does not see the verdict."""
    fields = {
        "name": "name",
        "context": "context",
        "retrieval_context": "retrievalContext",
        "tools_called": "toolsCalled",
        "metadata": "metadata",
    }
    return Item(
        id=item_id,
        input=_text(case.get("input", case.get("scenario"))),
        output=output,
        reference=_text(case.get("expectedOutput", case.get("expectedOutcome"))),
        metadata={key: case[field] for key, field in fields.items() if case.get(field) is not None},
    )


def _dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _text(value: object) -> str | None:
    if value is None or isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)
