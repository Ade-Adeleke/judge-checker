"""Generate the synthetic example dataset (labels and verdicts) for judge-checker.

All data is synthetic: placeholder text, with human labels and judge verdicts drawn from a
seeded random process. No external data or real model output is involved.

Usage: ``python examples/make_example.py [--kind binary|ordinal|multi|pairwise|corrected]
[--n 200] [--seed 0] [--out DIR]``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def generate(
    n: int = 200,
    seed: int = 0,
    prevalence: float = 0.6,
    sensitivity: float = 0.9,
    specificity: float = 0.8,
    missing_rate: float = 0.03,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(label_rows, verdict_rows)`` for ``n`` synthetic items.

    The judge passes a truly-passing item with probability ``sensitivity`` and fails a
    truly-failing item with probability ``specificity``. A fraction ``missing_rate`` of the
    human labels is published as missing (``None``).
    """
    rng = np.random.default_rng(seed)
    truth = rng.random(n) < prevalence
    u = rng.random(n)
    judge_pass = np.where(truth, u < sensitivity, u >= specificity)
    missing = rng.random(n) < missing_rate
    labels: list[dict[str, Any]] = []
    verdicts: list[dict[str, Any]] = []
    for i in range(n):
        item_id = f"item-{i + 1:03d}"
        human = None if missing[i] else ("pass" if truth[i] else "fail")
        labels.append(
            {
                "id": item_id,
                "input": f"Synthetic question {i + 1}?",
                "output": f"Synthetic response {i + 1}.",
                "human_label": human,
            }
        )
        verdicts.append({"id": item_id, "judge_label": "pass" if judge_pass[i] else "fail"})
    return labels, verdicts


def generate_ordinal(
    n: int = 200, seed: int = 0, levels: int = 5, missing_rate: float = 0.03
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(label_rows, verdict_rows)`` for ``n`` synthetic items scored 1 to ``levels``.

    Human scores favour higher levels. The judge repeats the human score 70% of the time and is
    one level lower or higher 15% of the time each (clipped to the scale). A fraction
    ``missing_rate`` of the human labels is published as missing (``None``).
    """
    rng = np.random.default_rng(seed)
    scale = np.arange(1, levels + 1)
    human = rng.choice(scale, size=n, p=scale / scale.sum())
    shift = rng.choice([-1, 0, 1], size=n, p=[0.15, 0.7, 0.15])
    judge = np.clip(human + shift, 1, levels)
    missing = rng.random(n) < missing_rate
    labels: list[dict[str, Any]] = []
    verdicts: list[dict[str, Any]] = []
    for i in range(n):
        item_id = f"item-{i + 1:03d}"
        labels.append(
            {
                "id": item_id,
                "input": f"Synthetic question {i + 1}?",
                "output": f"Synthetic response {i + 1}.",
                "human_label": None if missing[i] else int(human[i]),
            }
        )
        verdicts.append({"id": item_id, "judge_label": int(judge[i])})
    return labels, verdicts


def generate_multi(
    n: int = 200,
    seed: int = 0,
    annotators: int = 3,
    annotator_accuracy: float = 0.9,
    judge_accuracy: float = 0.85,
    missing_rate: float = 0.05,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(label_rows, verdict_rows)`` with several annotators per item.

    Each of ``annotators`` annotators reports a hidden pass/fail truth correctly with
    probability ``annotator_accuracy`` (independently), and misses an item with probability
    ``missing_rate``; the columns are ``human_label_ann1``, ``human_label_ann2``, and so on.
    The judge is right with probability ``judge_accuracy``. With an even number of annotators
    some items tie.
    """
    rng = np.random.default_rng(seed)
    truth = rng.random(n) < 0.6
    correct = rng.random((n, annotators)) < annotator_accuracy
    said = np.where(correct, truth[:, None], ~truth[:, None])
    missing = rng.random((n, annotators)) < missing_rate
    judge = np.where(rng.random(n) < judge_accuracy, truth, ~truth)
    labels: list[dict[str, Any]] = []
    verdicts: list[dict[str, Any]] = []
    for i in range(n):
        item_id = f"item-{i + 1:03d}"
        row: dict[str, Any] = {
            "id": item_id,
            "input": f"Synthetic question {i + 1}?",
            "output": f"Synthetic response {i + 1}.",
        }
        for a in range(annotators):
            row[f"human_label_ann{a + 1}"] = (
                None if missing[i, a] else ("pass" if said[i, a] else "fail")
            )
        labels.append(row)
        verdicts.append({"id": item_id, "judge_label": "pass" if judge[i] else "fail"})
    return labels, verdicts


def generate_pairwise(
    n: int = 200, seed: int = 0, missing_rate: float = 0.03
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(label_rows, verdict_rows)`` for ``n`` synthetic A/B/tie comparisons.

    Each item has two responses (``output`` is A, ``output_b`` is B). The human label is
    ``A`` 40% of the time, ``B`` 40% and ``tie`` 20%. The judge repeats it 75% of the time and
    otherwise picks one of the other two labels uniformly. A fraction ``missing_rate`` of the
    human labels is published as missing (``None``).
    """
    rng = np.random.default_rng(seed)
    names = np.array(["A", "B", "tie"])
    human = rng.choice(3, size=n, p=[0.4, 0.4, 0.2])
    wrong = (human + rng.integers(1, 3, size=n)) % 3
    judge = np.where(rng.random(n) < 0.75, human, wrong)
    missing = rng.random(n) < missing_rate
    labels: list[dict[str, Any]] = []
    verdicts: list[dict[str, Any]] = []
    for i in range(n):
        item_id = f"item-{i + 1:03d}"
        labels.append(
            {
                "id": item_id,
                "input": f"Synthetic question {i + 1}?",
                "output": f"Synthetic response A{i + 1}.",
                "output_b": f"Synthetic response B{i + 1}.",
                "human_label": None if missing[i] else str(names[human[i]]),
            }
        )
        verdicts.append({"id": item_id, "judge_label": str(names[judge[i]])})
    return labels, verdicts


def generate_corrected(
    n_cal: int = 300,
    n_test: int = 2000,
    seed: int = 0,
    cal_prevalence: float = 0.6,
    test_prevalence: float = 0.4,
    sensitivity: float = 0.9,
    specificity: float = 0.8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(calibration_labels, calibration_verdicts, test_verdicts)`` for correction.

    The calibration items have human labels and judge verdicts. The test items have judge
    verdicts only, and a different true pass rate (``test_prevalence``), so the judge's raw
    pass rate on them (``sensitivity * p + (1 - specificity) * (1 - p)``, here 0.48) is biased
    and the corrected rate should be close to ``test_prevalence`` (here 0.4).
    """
    rng = np.random.default_rng(seed)

    def judge_passes(truth: Any) -> Any:
        u = rng.random(len(truth))
        return np.where(truth, u < sensitivity, u >= specificity)

    truth = rng.random(n_cal) < cal_prevalence
    judge = judge_passes(truth)
    test_truth = rng.random(n_test) < test_prevalence
    test_judge = judge_passes(test_truth)
    labels: list[dict[str, Any]] = []
    verdicts: list[dict[str, Any]] = []
    for i in range(n_cal):
        item_id = f"item-{i + 1:03d}"
        labels.append(
            {
                "id": item_id,
                "input": f"Synthetic question {i + 1}?",
                "output": f"Synthetic response {i + 1}.",
                "human_label": "pass" if truth[i] else "fail",
            }
        )
        verdicts.append({"id": item_id, "judge_label": "pass" if judge[i] else "fail"})
    test = [
        {"id": f"test-{i + 1:04d}", "judge_label": "pass" if test_judge[i] else "fail"}
        for i in range(n_test)
    ]
    return labels, verdicts, test


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    """Write the example files (``--kind`` binary, ordinal, multi, pairwise or corrected)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=None, help="items (default 200; 300 corrected)")
    parser.add_argument("--n-test", type=int, default=2000, help="test items (corrected only)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--kind",
        choices=["binary", "ordinal", "multi", "pairwise", "corrected"],
        default="binary",
    )
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    prefix = "" if args.kind == "binary" else f"{args.kind}_"
    args.out.mkdir(parents=True, exist_ok=True)
    if args.kind == "corrected":
        n_cal = 300 if args.n is None else args.n
        labels, verdicts, test = generate_corrected(n_cal=n_cal, n_test=args.n_test, seed=args.seed)
        _write(args.out / "corrected_test_verdicts.jsonl", test)
    else:
        make = {
            "binary": generate,
            "ordinal": generate_ordinal,
            "multi": generate_multi,
            "pairwise": generate_pairwise,
        }[args.kind]
        labels, verdicts = make(n=200 if args.n is None else args.n, seed=args.seed)
    _write(args.out / f"{prefix}labels.jsonl", labels)
    _write(args.out / f"{prefix}verdicts.jsonl", verdicts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
