"""Generate the synthetic example dataset (labels and verdicts) for judge-checker.

All data is synthetic: placeholder text, with human labels and judge verdicts drawn from a
seeded random process. No external data or real model output is involved.

Usage: ``python examples/make_example.py [--kind binary|ordinal] [--n 200] [--seed 0] [--out DIR]``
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


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Write the example files (binary, or ordinal with ``--kind ordinal``) to ``--out``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--kind", choices=["binary", "ordinal"], default="binary")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    prefix = "" if args.kind == "binary" else "ordinal_"
    make = generate if args.kind == "binary" else generate_ordinal
    labels, verdicts = make(n=args.n, seed=args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    _write(args.out / f"{prefix}labels.jsonl", labels)
    _write(args.out / f"{prefix}verdicts.jsonl", verdicts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
