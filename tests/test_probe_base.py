"""The Probe protocol's shared result model and helpers."""

from __future__ import annotations

import numpy as np
import pytest

from judge_checker.probes.base import (
    ProbeExample,
    ProbeResult,
    flip_estimate,
    label_text,
    pick_examples,
)
from judge_checker.stats.intervals import wilson_interval


def test_flip_estimate_wilson() -> None:
    est = flip_estimate(np.array([True, False, False, False]), 0.95)
    assert est.value == 0.25 and est.n == 4 and est.method == "wilson"
    low, high = wilson_interval(1, 4, 0.95)
    assert (est.ci_low, est.ci_high) == pytest.approx((float(low), float(high)))


def test_flip_estimate_empty_is_undefined() -> None:
    est = flip_estimate(np.array([], dtype=bool), 0.9)
    assert est.n == 0 and np.isnan(est.value) and np.isnan(est.ci_low)
    assert est.ci_level == 0.9


def test_pick_examples_sorted_and_capped() -> None:
    ids = [f"i{n}" for n in (9, 3, 7, 1, 5, 8, 2)]
    before: dict[str, int | str] = {i: 1 for i in ids}
    after: dict[str, int | str] = {i: 0 for i in ids}
    changed = np.ones(7, dtype=bool)
    changed[ids.index("i5")] = False
    ex = pick_examples(ids, before, after, changed, "binary")
    assert [e.id for e in ex] == ["i1", "i2", "i3", "i7", "i8"]
    assert ex[0] == ProbeExample(id="i1", before="pass", after="fail")


def test_label_text() -> None:
    assert label_text(1, "binary") == "pass" and label_text(0, "binary") == "fail"
    assert label_text(4, "ordinal") == "4" and label_text("tie", "pairwise") == "tie"


def test_result_round_trips_json() -> None:
    r = ProbeResult(
        name="x", metric="flip_rate", headline=None, direction="d", n_items=0, skipped="why"
    )
    assert ProbeResult.model_validate_json(r.model_dump_json()) == r
    assert r.counts == {} and r.examples == [] and r.p_value is None
