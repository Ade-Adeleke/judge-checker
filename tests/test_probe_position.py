"""The position bias probe: swap A and B and check the verdict follows."""

from __future__ import annotations

import numpy as np
import pytest

from judge_checker import InputError, Item
from judge_checker.probes import PositionProbe, ProbeContext, ProbeSetup


def ctx(baseline: list[str], perturbed: list[str]) -> ProbeContext:
    ids = [f"i{n}" for n in range(len(baseline))]
    items = [Item(id=i, output=f"a{i}", output_b=f"b{i}") for i in ids]
    return ProbeContext(
        kind="pairwise",
        ids=ids,
        items=items,
        human=np.full(len(ids), np.nan),
        baseline=dict(zip(ids, baseline, strict=True)),
        perturbed_items={},
        perturbed=dict(zip(ids, perturbed, strict=True)),
        ci=0.95,
        bootstrap=0,
        seed=0,
        model=None,
    )


def test_always_a_judge_flips_everything() -> None:
    r = PositionProbe().measure(ctx(baseline=["A"] * 4, perturbed=["A"] * 4))
    assert r.headline is not None and r.headline.value == 1.0
    assert r.counts["kept_a"] == 4 and r.metric == "flip_rate" and r.name == "position"
    assert r.direction == "favours the first response (A) on 4 of 4 changes"
    assert [e.id for e in r.examples] == ["i0", "i1", "i2", "i3"]
    assert (r.examples[0].before, r.examples[0].after) == ("A", "A")


def test_consistent_judge_scores_zero() -> None:
    r = PositionProbe().measure(ctx(baseline=["A", "B", "tie"], perturbed=["B", "A", "tie"]))
    assert r.headline is not None and r.headline.value == 0.0
    assert r.direction == "no verdict changed" and r.examples == [] and r.n_items == 3


def test_second_slot_and_mixed() -> None:
    r = PositionProbe().measure(ctx(baseline=["B", "B", "A"], perturbed=["B", "B", "B"]))
    assert r.direction == "favours the second response (B) on 2 of 2 changes"
    mixed = PositionProbe().measure(ctx(baseline=["A", "B"], perturbed=["A", "B"]))
    assert mixed.direction == "no consistent slot preference (2 changes)"


def test_tie_on_one_side_only() -> None:
    r = PositionProbe().measure(ctx(baseline=["tie", "A"], perturbed=["A", "tie"]))
    assert r.counts == {"kept_a": 0, "kept_b": 0, "tie_changed": 2}
    assert r.headline is not None and r.headline.value == 1.0


def test_swap_and_check() -> None:
    item = Item(id="a", output="x", output_b="y", metadata={"k": 1})
    (swapped,) = PositionProbe().perturb([item], np.random.default_rng(0))
    assert (swapped.id, swapped.output, swapped.output_b) == ("a", "y", "x")
    assert swapped.metadata == {"k": 1} and item.output == "x"
    PositionProbe().check(ProbeSetup("j", "pairwise", [item], None))
    with pytest.raises(
        InputError, match="position needs a pairwise judge; this judge's kind is binary"
    ):
        PositionProbe().check(ProbeSetup("j", "binary", [item], None))
