from pathlib import Path

import numpy as np

import judge_checker
from judge_checker import (
    align_verdicts,
    binary_agreement,
    load_labels,
    load_verdicts,
)

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_example_dataset_end_to_end() -> None:
    labels = load_labels(EXAMPLES / "labels.jsonl")
    judge = align_verdicts(labels, load_verdicts(EXAMPLES / "verdicts.jsonl"))
    res = binary_agreement(labels.matrix[:, 0], judge)
    assert res.confusion.n + res.confusion.n_excluded == 200
    assert res.confusion.n_excluded == int(np.isnan(labels.matrix[:, 0]).sum())
    assert 0.0 < res.cohen_kappa.value < 1.0
    assert abs(res.sensitivity.value - 0.9) < 0.15
    assert abs(res.specificity.value - 0.8) < 0.15


def test_top_level_exports() -> None:
    for name in ("binary_agreement", "confusion_matrix", "BinaryAgreement", "ConfusionMatrix"):
        assert hasattr(judge_checker, name)
        assert name in judge_checker.__all__
