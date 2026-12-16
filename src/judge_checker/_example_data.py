"""Locate the bundled synthetic example files."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

EXAMPLE_FILES = (
    "labels.jsonl",
    "verdicts.jsonl",
    "ordinal_labels.jsonl",
    "ordinal_verdicts.jsonl",
    "pairwise_labels.jsonl",
    "pairwise_verdicts.jsonl",
    "multi_labels.jsonl",
    "multi_verdicts.jsonl",
    "corrected_labels.jsonl",
    "corrected_verdicts.jsonl",
    "corrected_test_verdicts.jsonl",
)


def example_source() -> Path:
    """Return the folder holding the example files.

    An installed wheel carries them in ``judge_checker/_examples``. A source checkout (including
    an editable install) uses the repository's ``examples/`` folder.

    Examples
    --------
    >>> (example_source() / "labels.jsonl").is_file()
    True
    """
    packaged = Path(str(resources.files("judge_checker"))) / "_examples"
    if (packaged / EXAMPLE_FILES[0]).is_file():
        return packaged
    return Path(__file__).resolve().parents[2] / "examples"
