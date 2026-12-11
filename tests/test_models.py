import json
import math

import numpy as np
import pytest
from pydantic import ValidationError

from judge_checker import Estimate, Item, LabelSet, Verdict


def test_item_defaults() -> None:
    a = Item(id="a", output="x")
    b = Item(id="b", output="y")
    assert a.metadata == {}
    a.metadata["k"] = 1
    assert b.metadata == {}


def test_item_requires_output() -> None:
    with pytest.raises(ValidationError):
        Item(id="a")  # type: ignore[call-arg]


def test_verdict_defaults_sample_index_zero() -> None:
    v = Verdict(item_id="a", label=1, judge_id="j")
    assert v.sample_index == 0


def test_verdict_rejects_negative_sample_index() -> None:
    with pytest.raises(ValidationError):
        Verdict(item_id="a", label=1, judge_id="j", sample_index=-1)


def test_estimate_round_trips_json() -> None:
    e = Estimate(value=0.5, ci_low=0.4, ci_high=0.6, method="wilson", n=100)
    assert Estimate.model_validate_json(e.model_dump_json()) == e


def test_estimate_rejects_inverted_interval() -> None:
    with pytest.raises(ValidationError):
        Estimate(value=0.5, ci_low=0.9, ci_high=0.1, method="m", n=1)


@pytest.mark.parametrize("level", [0.0, 1.0])
def test_estimate_rejects_ci_level_outside_unit_interval(level: float) -> None:
    with pytest.raises(ValidationError):
        Estimate(value=0.5, ci_low=0.4, ci_high=0.6, method="m", n=1, ci_level=level)


def test_labelset_shape_check() -> None:
    with pytest.raises(ValueError, match="shape"):
        LabelSet(ids=["a", "b", "c"], annotators=["human"], matrix=np.zeros((2, 1)), items=[])


def test_labelset_n_items() -> None:
    ls = LabelSet(
        ids=["a", "b"], annotators=["human"], matrix=np.array([[1.0], [np.nan]]), items=[]
    )
    assert ls.n_items == 2


def test_estimate_nan_round_trips_json() -> None:
    nan = float("nan")
    e = Estimate(value=nan, ci_low=nan, ci_high=nan, method="m", n=0)
    back = Estimate.model_validate_json(e.model_dump_json())
    assert math.isnan(back.value) and math.isnan(back.ci_low) and math.isnan(back.ci_high)


def test_estimate_json_is_strict() -> None:
    nan = float("nan")
    text = Estimate(value=nan, ci_low=nan, ci_high=nan, method="m", n=0).model_dump_json()

    def reject(token: str) -> None:
        raise AssertionError(f"non-strict JSON token {token}")

    parsed = json.loads(text, parse_constant=reject)
    assert (parsed["value"], parsed["ci_low"], parsed["ci_high"]) == (None, None, None)


def test_estimate_null_reads_back_as_nan() -> None:
    text = '{"value": null, "ci_low": null, "ci_high": null, "method": "m", "n": 0}'
    e = Estimate.model_validate_json(text)
    assert math.isnan(e.value) and math.isnan(e.ci_low) and math.isnan(e.ci_high)
