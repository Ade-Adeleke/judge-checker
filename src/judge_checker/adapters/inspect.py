"""Read an Inspect evaluation log: a model grader's verdicts and, if recorded, human grades.

Written against log format version 2 as Inspect 0.3.297 defines it. See
``docs/integrations/inspect.md``.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import re
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from judge_checker.adapters._save import save_for_validate
from judge_checker.errors import InputError
from judge_checker.models import Item, LabelSet, Verdict

__all__ = ["InspectResults", "load_inspect"]

_LOG_VERSION = 2
_GRADES: dict[str | float, int] = {"C": 1, "I": 0}  # Inspect's CORRECT and INCORRECT
_GRADERS = ("model_graded_qa", "model_graded_fact")
_WITHDRAWN = ("excluded", "zeroed")  # Score.reason set by exclude_samples() and zero_samples()
# Before 0.3.245 a grader reply with no readable grade was stored as "I" with this explanation.
_NO_GRADE = "Grade not found in model output: "


@dataclass(frozen=True)
class InspectResults:
    """What :func:`load_inspect` read; every sample in the log is accounted for once.

    ``items``, ``verdicts`` and ``labels`` hold the samples with a pass or fail from the judge.
    ``unrated`` and ``edited`` point at some of them. The other lists name samples that are left
    out, because they have no verdict to compare.

    Attributes
    ----------
    items, verdicts, labels
        Aligned by id. Ids are ``<sample id>_epoch_<epoch>``, as Inspect names its sample files.
    unrated
        A judge verdict but no human grade; the label is missing (``nan``).
    edited
        Someone changed the judge's score after the run. The verdict is the judge's original.
    errored
        The sample has an error, from the solver or a scorer.
    unscored
        The judge gave no readable grade, or has no score of its own for the sample.
    withdrawn
        The sample was invalidated, excluded or zeroed after the run.
    other_grades
        The judge's grade by id where it is neither pass nor fail, such as ``"P"`` (partial).

    Examples
    --------
    >>> empty = LabelSet(ids=[], annotators=["human"], matrix=np.empty((0, 1)), items=[])
    >>> InspectResults([], [], empty, [], [], ["q1_epoch_1"], [], [], {}).n_rated
    0
    """

    items: list[Item]
    verdicts: list[Verdict]
    labels: LabelSet
    unrated: list[str]
    edited: list[str]
    errored: list[str]
    unscored: list[str]
    withdrawn: list[str]
    other_grades: dict[str, Any]

    @property
    def n_rated(self) -> int:
        """Number of samples with both a judge verdict and a human grade.

        Examples
        --------
        >>> labels = LabelSet(["a", "b"], ["human"], np.array([[1.0], [np.nan]]), [])
        >>> InspectResults([], [], labels, ["b"], [], [], [], [], {}).n_rated
        1
        """
        return self.labels.n_items - len(self.unrated)

    def save(self, directory: str | os.PathLike[str]) -> tuple[Path, Path]:
        """Write ``labels.jsonl`` and ``verdicts.jsonl`` for ``validate`` and return the paths.

        Examples
        --------
        >>> import tempfile
        >>> labels = LabelSet(["a"], ["human"], np.array([[np.nan]]), [])
        >>> verdicts = [Verdict(item_id="a", label=0, judge_id="model_graded_qa")]
        >>> results = InspectResults([], verdicts, labels, ["a"], [], [], [], [], {})
        >>> labels_path, verdicts_path = results.save(tempfile.mkdtemp())
        >>> labels_path.read_text().strip()
        '{"id": "a", "human_label": null}'
        """
        return save_for_validate(self.labels, self.verdicts, directory)


def load_inspect(
    path: str | os.PathLike[str],
    *,
    scorer: str | None = None,
    human: str | None = None,
    grades: Mapping[str | float, int] | None = None,
) -> InspectResults:
    r"""Read a model grader's verdicts, and human grades if recorded, from an Inspect log.

    Accepts ``.eval`` and ``.json`` logs. Before Python 3.14, ``.eval`` logs need the ``inspect``
    extra (``pip install "judge-checker[inspect]"``). Inspect itself is not needed.

    The verdict is the grade the judge gave. If its score was edited later, the original is read
    from the score's history. An edit is not used as a human label: people edit the scores they
    disagree with, so edits alone would make any judge look bad. Each epoch of a sample is a
    separate item, because each has its own output.

    Parameters
    ----------
    path
        The log.
    scorer
        Name of the judge's score. Not needed when the log has exactly one score from
        ``model_graded_qa`` or ``model_graded_fact``.
    human
        Name of the score that holds the human grades. Without it every label is missing.
    grades
        How to read grades other than ``"C"`` (pass, 1) and ``"I"`` (fail, 0), for example
        ``{"P": 0}`` to count partial credit as a fail. Used for both scores.

    Raises
    ------
    InputError
        For a file that is not an Inspect log, a malformed or duplicate sample, a log where the
        judge cannot be identified, or a human grade that is neither pass nor fail.

    Examples
    --------
    The judge passed this answer and a person failed it:

    >>> import tempfile
    >>> sample = {
    ...     "id": "q1", "epoch": 1, "input": "Capital of Australia?", "target": "Canberra",
    ...     "output": {"completion": "Sydney"},
    ...     "scores": {"model_graded_qa": {"value": "C"}, "human": {"value": "I"}},
    ... }
    >>> log = Path(tempfile.mkdtemp()) / "log.json"
    >>> _ = log.write_text(json.dumps({"version": 2, "eval": {}, "samples": [sample]}))
    >>> results = load_inspect(log, human="human")
    >>> results.verdicts[0].label, results.labels.matrix.tolist()
    (1, [[0.0]])
    """
    name = Path(path).name
    if any(label not in (0, 1) for label in (grades or {}).values()):
        raise InputError("grades must map each grade to 1 (pass) or 0 (fail)")
    known = {**_GRADES, **(grades or {})}
    header, samples = _read_log(Path(path))
    if not samples:
        raise InputError(f"{name}: the log has no samples")
    names = {score for sample in samples for score in _dict(sample.get("scores"))}
    judge = _find_judge(scorer, names, header, name)
    if human is not None and human not in names:
        raise InputError(f"{name}: no score named {human!r}; scores found: {_listed(names)}")
    items: list[Item] = []
    verdicts: list[Verdict] = []
    labels: list[float] = []
    unrated: list[str] = []
    edited: list[str] = []
    errored: list[str] = []
    unscored: list[str] = []
    withdrawn: list[str] = []
    other_grades: dict[str, Any] = {}
    seen: set[str] = set()
    for sample in samples:
        item_id = _sample_id(sample, name)
        if item_id in seen:
            raise InputError(f"{name} {item_id}: this sample and epoch appear twice")
        seen.add(item_id)
        scores = _dict(sample.get("scores"))
        score = _dict(scores.get(judge))
        if sample.get("invalidation") or score.get("reason") in _WITHDRAWN:
            withdrawn.append(item_id)
            continue
        if sample.get("error"):
            errored.append(item_id)
            continue
        original = _original(score)
        explanation = original.get("explanation")
        raw = explanation if isinstance(explanation, str) else None
        if _is_unscored(original) or (raw or "").startswith(_NO_GRADE):
            unscored.append(item_id)
            continue
        label = _label(original["value"], known)
        if label is None:
            other_grades[item_id] = original["value"]
            continue
        if original is not score:
            edited.append(item_id)
        rating = _dict(scores.get(human)) if human is not None else {}
        if _is_unscored(rating):
            unrated.append(item_id)
            labels.append(np.nan)
        else:
            human_label = _label(rating["value"], known)
            if human_label is None:
                raise InputError(
                    f"{name} {item_id}: the human grade is {rating['value']!r}; expected 'C' or "
                    "'I', or a grade listed in grades"
                )
            labels.append(human_label)
        verdicts.append(Verdict(item_id=item_id, label=label, raw=raw, judge_id=judge))
        items.append(_item(sample, item_id, header))
    if unscored and not names:
        raise InputError(f"{name}: the log has no scores; score it first with inspect score")
    if other_grades and not verdicts:
        found = _listed({repr(value) for value in other_grades.values()})
        raise InputError(
            f"{name}: {judge!r} never gave 'C' or 'I'; grades found: {found}. Say which count as "
            "a pass (1) or a fail (0) with grades"
        )
    return InspectResults(
        items=items,
        verdicts=verdicts,
        labels=LabelSet(
            ids=[item.id for item in items],
            annotators=[human or "human"],
            matrix=np.array(labels, dtype=np.float64).reshape(-1, 1),
            items=items,
        ),
        unrated=unrated,
        edited=edited,
        errored=errored,
        unscored=unscored,
        withdrawn=withdrawn,
        other_grades=other_grades,
    )


def _read_log(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return the log's header and its samples, whichever of the two formats the file has."""
    name, suffix = path.name, path.suffix.lower()
    if suffix not in (".eval", ".json"):
        raise InputError(f"{name}: unsupported file type {suffix!r}; use an .eval or .json log")
    if not path.is_file():
        raise InputError(f"{name}: file not found ({path})")
    if suffix == ".eval":
        header, *samples = _read_eval(path)
    else:
        header = _parse(path.read_bytes(), name)
        samples = header.pop("samples", None) or []
    version = header.get("version")
    if not isinstance(header.get("eval"), dict) or type(version) is not int:
        raise InputError(f"{name}: not an Inspect log; expected eval and version")
    if version > _LOG_VERSION:
        raise InputError(
            f"{name}: log format version {version} is newer than {_LOG_VERSION}, the latest this "
            "adapter reads"
        )
    if not isinstance(samples, list) or not all(isinstance(s, dict) for s in samples):
        raise InputError(f"{name}: samples must be a list of objects")
    return header, samples


def _read_eval(path: Path) -> Iterator[dict[str, Any]]:
    """Yield the header, then each sample, from the zip file an ``.eval`` log is."""
    zipfile = _zipfile()
    try:
        with zipfile.ZipFile(path) as archive:
            members = dict.fromkeys(archive.namelist())  # a rewritten member is listed twice
            # An interrupted run has no header.json, only the start record.
            header = "header.json" if "header.json" in members else "_journal/start.json"
            if any(re.search(r"_epoch_\d+/sample\.json$", m) for m in members):
                raise InputError(
                    f"{path.name}: the log stores its samples in chunks, which this adapter does "
                    "not read"
                )
            samples = [m for m in members if re.search(r"^samples/.*_epoch_\d+\.json$", m, re.S)]
            for member in (header, *samples):
                yield _parse(archive.read(member), f"{path.name} {member}")
    except NotImplementedError as exc:
        raise InputError(
            f'{path.name}: reading this .eval log needs pip install "judge-checker[inspect]"'
        ) from exc
    except (zipfile.BadZipFile, KeyError) as exc:
        raise InputError(f"{path.name}: not a readable .eval log ({exc})") from exc


def _zipfile() -> Any:
    """Return a ``zipfile`` module that reads Zstandard, which Inspect compresses with."""
    if sys.version_info < (3, 14):
        try:
            return importlib.import_module("backports.zstd.zipfile")
        except ImportError:
            pass  # older logs use Deflate, which the standard module reads
    return importlib.import_module("zipfile")


def _parse(data: bytes, where: str) -> dict[str, Any]:
    """Parse a JSON object. Inspect writes an unscored value as ``NaN``, which Python accepts."""
    try:
        value = json.loads(data.decode("utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise InputError(f"{where} line {exc.lineno}: invalid JSON ({exc.msg})") from exc
    except UnicodeDecodeError as exc:
        raise InputError(f"{where}: not valid UTF-8 ({exc.reason})") from exc
    if not isinstance(value, dict):
        raise InputError(f"{where}: not an Inspect log; expected a JSON object")
    return value


def _find_judge(scorer: str | None, names: set[str], header: dict[str, Any], name: str) -> str:
    if scorer is not None:
        if names and scorer not in names:
            raise InputError(f"{name}: no score named {scorer!r}; scores found: {_listed(names)}")
        return scorer
    # The results name the scorer behind each score. A run that stopped early has no results,
    # but then a score has its scorer's name, plus a number when the name is already taken.
    results = _dict(header.get("results")).get("scores")
    scorers = {s.get("name"): s.get("scorer") for s in results or [] if isinstance(s, dict)}
    judges = {n for n in names if re.sub(r"\d+$", "", str(scorers.get(n, n))) in _GRADERS}
    if names and len(judges) != 1:
        problem = "several model graders" if judges else "no model_graded_qa or model_graded_fact"
        raise InputError(
            f"{name}: {problem} in the log; choose the judge with scorer (scores found: "
            f"{_listed(names)})"
        )
    return judges.pop() if judges else _GRADERS[0]


def _original(score: dict[str, Any]) -> dict[str, Any]:
    """Return the score as the judge gave it.

    The first edit of a score stores the original in front of itself. A history of one entry
    means the score was added by hand, so the judge gave none.
    """
    history = score.get("history")
    if not isinstance(history, list) or not history:
        return score
    first = _dict(history[0])
    return {} if len(history) == 1 or first.get("provenance") else first


def _is_unscored(score: dict[str, Any]) -> bool:
    value = score.get("value")
    return value is None or (isinstance(value, float) and math.isnan(value))


def _label(value: object, grades: Mapping[str | float, int]) -> int | None:
    return grades.get(value) if isinstance(value, str | int | float) else None


def _sample_id(sample: dict[str, Any], name: str) -> str:
    sample_id, epoch = sample.get("id"), sample.get("epoch")
    if type(sample_id) not in (int, str) or type(epoch) is not int:
        raise InputError(f"{name}: a sample has no id or epoch")
    return f"{sample_id}_epoch_{epoch}"


def _item(sample: dict[str, Any], item_id: str, header: dict[str, Any]) -> Item:
    output = _dict(sample.get("output"))
    completion = output.get("completion")
    if completion is None:  # not stored by older versions
        choices = output.get("choices")
        message = _dict(choices[0]).get("message") if choices else None
        completion = _content(_dict(message).get("content"))
    metadata = {
        "model": _dict(header.get("eval")).get("model"),
        "sample_id": sample["id"],
        "epoch": sample["epoch"],
        "metadata": sample.get("metadata") or None,
    }
    return Item(
        id=item_id,
        input=_input(sample.get("input")),
        output=completion,
        reference=_target(sample.get("target")),
        metadata={key: value for key, value in metadata.items() if value is not None},
    )


def _input(value: object) -> str | None:
    """Return the prompt as text; a conversation gets a ``role:`` in front of each message."""
    if not isinstance(value, list):
        return value if isinstance(value, str) else None
    messages = [_dict(message) for message in value]
    if len(messages) == 1:
        return _content(messages[0].get("content"))
    return "\n\n".join(f"{m.get('role')}: {_content(m.get('content'))}" for m in messages)


def _content(value: object) -> str:
    """Return a message's text without the reasoning; an image is shown as ``[image]``."""
    if not isinstance(value, list):
        return value if isinstance(value, str) else ""
    parts = [part for part in map(_dict, value) if part.get("type") != "reasoning"]
    return "\n".join(
        str(part.get("text") or "") if part.get("type") == "text" else f"[{part.get('type')}]"
        for part in parts
    )


def _target(value: object) -> str | None:
    if isinstance(value, list):
        return str(value[0]) if len(value) == 1 else json.dumps(value, ensure_ascii=False)
    return value if isinstance(value, str) and value else None


def _dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _listed(names: set[str]) -> str:
    return ", ".join(sorted(names)) or "none"
