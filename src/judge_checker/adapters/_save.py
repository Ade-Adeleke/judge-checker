"""Write what an adapter read as the two files ``validate`` needs."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from judge_checker.judges.runner import save_verdicts
from judge_checker.models import LabelSet, Verdict


def save_for_validate(
    labels: LabelSet, verdicts: Sequence[Verdict], directory: str | os.PathLike[str]
) -> tuple[Path, Path]:
    """Write ``labels.jsonl`` and ``verdicts.jsonl`` and return their paths.

    One annotator is written as ``human_label``, several as ``human_label_<annotator>`` each. A
    missing label is written as ``null``.

    Examples
    --------
    >>> import tempfile
    >>> labels = LabelSet(["a"], ["human"], np.array([[1.0]]), [])
    >>> verdicts = [Verdict(item_id="a", label=0, judge_id="j")]
    >>> [path.name for path in save_for_validate(labels, verdicts, tempfile.mkdtemp())]
    ['labels.jsonl', 'verdicts.jsonl']
    """
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    labels_path, verdicts_path = out / "labels.jsonl", out / "verdicts.jsonl"
    several = len(labels.annotators) > 1
    columns = [f"human_label_{name}" if several else "human_label" for name in labels.annotators]
    rows = [
        {"id": item_id}
        | {
            column: None if np.isnan(label) else int(label)
            for column, label in zip(columns, row, strict=True)
        }
        for item_id, row in zip(labels.ids, labels.matrix, strict=True)
    ]
    labels_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    save_verdicts(verdicts, verdicts_path)
    return labels_path, verdicts_path
