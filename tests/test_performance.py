"""End-to-end timing at 100k items (file loading included).

Times are CPU seconds (``time.process_time``), so a busy machine does not fail them, and the
bound is generous: it only catches order-of-magnitude slowdowns.
"""

import json
import time
from pathlib import Path

import numpy as np

from judge_checker import validate

N = 100_000
BUDGET_SECONDS = 30.0  # normal runs take 3-4 CPU seconds


def write_files(
    tmp_path: Path, human: np.ndarray, judge: np.ndarray, names: list[str] | None = None
) -> tuple[Path, Path]:
    """Write ``human`` (items x annotators) and ``judge`` (items) as JSONL; ``names`` map codes."""
    labels, verdicts = tmp_path / "labels.jsonl", tmp_path / "verdicts.jsonl"

    def text(code: int | float) -> str | int:
        return names[int(code)] if names else int(code)

    cols = [f"human_label_a{a}" for a in range(human.shape[1])] if human.shape[1] > 1 else None
    with labels.open("w") as f:
        for i in range(human.shape[0]):
            row: dict[str, object] = {"id": f"i{i}"}
            for a in range(human.shape[1]):
                row[cols[a] if cols else "human_label"] = text(human[i, a])
            f.write(json.dumps(row) + "\n")
    with verdicts.open("w") as f:
        for i in range(judge.shape[0]):
            f.write(json.dumps({"id": f"i{i}", "judge_label": text(judge[i])}) + "\n")
    return labels, verdicts


def test_binary_100k_with_bootstrap_is_seconds(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    truth = rng.random(N) < 0.6
    judge = np.where(rng.random(N) < 0.85, truth, ~truth)
    labels, verdicts = write_files(tmp_path, truth[:, None], judge, ["fail", "pass"])
    start = time.process_time()
    card = validate(labels, verdicts, bootstrap=1000)
    assert time.process_time() - start < BUDGET_SECONDS
    assert card.agreement.cohen_kappa.value > 0.5  # type: ignore[union-attr]


def test_ordinal_100k_is_seconds(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    truth = rng.integers(1, 6, size=N)
    judge = np.clip(truth + rng.integers(-1, 2, size=N), 1, 5)
    labels, verdicts = write_files(tmp_path, truth[:, None], judge)
    start = time.process_time()
    card = validate(labels, verdicts, scale="ordinal")
    assert time.process_time() - start < BUDGET_SECONDS
    assert card.agreement.weighted_kappa.value > 0.5  # type: ignore[union-attr]


def test_multi_annotator_100k_is_seconds(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    truth = rng.random(N) < 0.6
    human = np.where(rng.random((N, 3)) < 0.9, truth[:, None], ~truth[:, None])
    judge = np.where(rng.random(N) < 0.85, truth, ~truth)
    labels, verdicts = write_files(tmp_path, human, judge, ["fail", "pass"])
    start = time.process_time()
    card = validate(labels, verdicts)
    assert time.process_time() - start < BUDGET_SECONDS
    assert card.human_agreement is not None
    assert card.human_agreement.fleiss_kappa.value > 0.5
