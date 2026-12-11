import json
import math
import time

import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score

from judge_checker import InputError
from judge_checker.stats.categorical import CategoricalAgreement, categorical_agreement


def from_table(table: list[list[int]], levels: list[int]) -> tuple[np.ndarray, np.ndarray]:
    human, judge = [], []
    for i, row in enumerate(table):
        for j, count in enumerate(row):
            human += [levels[i]] * count
            judge += [levels[j]] * count
    return np.array(human, dtype=float), np.array(judge, dtype=float)


HAND = [[5, 1, 0], [1, 4, 1], [0, 1, 5]]


def test_ordinal_hand_worked_example() -> None:
    res = categorical_agreement(*from_table(HAND, [1, 2, 3]), scale="ordinal", bootstrap=200)
    assert res.percent_agreement.value == pytest.approx(14 / 18)
    assert res.cohen_kappa.value == pytest.approx(2 / 3)
    assert res.weighted_kappa is not None and res.weighted_kappa.value == pytest.approx(5 / 6)
    assert res.confusion == HAND and res.levels == ["1", "2", "3"] and res.n_excluded == 0
    for est in (res.percent_agreement, res.cohen_kappa, res.weighted_kappa, res.krippendorff_alpha):
        assert est.n == 18
        assert est.ci_low <= est.value <= est.ci_high
    assert res.alpha_level == "ordinal" and res.scale == "ordinal"
    assert "not chance-corrected" in res.percent_agreement.method
    assert "quadratic" in res.weighted_kappa.method
    assert "bootstrap percentile interval over 200 item resamples" in res.krippendorff_alpha.method


def test_ordinal_infers_contiguous_scale_and_handles_gap() -> None:
    human = np.array([1, 1, 2, 5, 5, 2, 1, 5], dtype=float)  # nobody uses 3 or 4
    judge = np.array([1, 2, 2, 5, 4, 2, 1, 5], dtype=float)
    res = categorical_agreement(human, judge, scale="ordinal", bootstrap=100)
    assert res.levels == ["1", "2", "3", "4", "5"]
    assert res.confusion[0][0] == 2 and len(res.confusion) == 5


def test_declared_levels_wider_than_data() -> None:
    human, judge = from_table(HAND, [1, 2, 3])
    res = categorical_agreement(
        human, judge, scale="ordinal", levels=[1, 2, 3, 4, 5], bootstrap=100
    )
    assert res.levels == ["1", "2", "3", "4", "5"]
    assert res.weighted_kappa is not None
    expected = cohen_kappa_score(human, judge, labels=[1, 2, 3, 4, 5], weights="quadratic")
    assert res.weighted_kappa.value == pytest.approx(expected, abs=1e-12)
    # quadratic weights are scale-free, so unused levels do not change the value
    assert res.weighted_kappa.value == pytest.approx(5 / 6)


def test_judge_value_outside_declared_levels_errors() -> None:
    with pytest.raises(InputError, match="7"):
        categorical_agreement([1, 2, 3], [1, 2, 7], scale="ordinal", levels=[1, 2, 3, 4, 5])


def test_ordinal_rejects_non_whole_values() -> None:
    with pytest.raises(InputError, match="whole"):
        categorical_agreement([1, 2, 3], [1, 2.5, 3], scale="ordinal")


def test_nominal_has_no_weighted_kappa_and_uses_nominal_alpha() -> None:
    res = categorical_agreement(
        *from_table(HAND, [0, 1, 2]), scale="nominal", names=["a", "b", "c"], bootstrap=100
    )
    assert res.weighted_kappa is None and res.alpha_level == "nominal"
    assert res.levels == ["a", "b", "c"]


def test_missing_human_excluded_and_warned() -> None:
    human = np.array([1, 2, np.nan, 2, 1, np.nan], dtype=float)
    judge = np.array([1, 2, 1, 2, 2, 2], dtype=float)
    res = categorical_agreement(human, judge, scale="ordinal", bootstrap=100)
    assert res.n_excluded == 2 and res.percent_agreement.n == 4
    assert any("2 items" in w and "excluded" in w for w in res.warnings)


def test_single_category_everywhere_gives_undefined_with_warnings() -> None:
    res = categorical_agreement([3] * 10, [3] * 10, scale="ordinal", bootstrap=100)
    for est in (res.cohen_kappa, res.weighted_kappa, res.krippendorff_alpha):
        assert est is not None and math.isnan(est.value) and math.isnan(est.ci_low)
    assert any("kappa" in w and "undefined" in w for w in res.warnings)
    assert any("alpha" in w and "undefined" in w for w in res.warnings)


def test_single_category_rater_gives_zero_kappa_with_undefined_interval() -> None:
    res = categorical_agreement([1] * 10 + [2] * 10, [1] * 20, scale="nominal", bootstrap=100)
    assert res.cohen_kappa.value == 0.0
    assert math.isnan(res.cohen_kappa.ci_low) and math.isnan(res.cohen_kappa.ci_high)
    assert any("single category" in w for w in res.warnings)


def test_alpha_interval_is_seeded() -> None:
    args = from_table(HAND, [1, 2, 3])
    a = categorical_agreement(*args, scale="ordinal", bootstrap=300, seed=1)
    assert a == categorical_agreement(*args, scale="ordinal", bootstrap=300, seed=1)
    assert a != categorical_agreement(*args, scale="ordinal", bootstrap=300, seed=2)


def test_bootstrap_zero_leaves_alpha_interval_undefined_with_warning() -> None:
    res = categorical_agreement(*from_table(HAND, [1, 2, 3]), scale="ordinal", bootstrap=0)
    assert math.isfinite(res.krippendorff_alpha.value)
    assert math.isnan(res.krippendorff_alpha.ci_low)
    assert any("no analytic interval for alpha" in w for w in res.warnings)
    assert res.cohen_kappa.ci_low < res.cohen_kappa.value  # kappa intervals stay analytic


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ci": 0},
        {"ci": 1},
        {"ci": float("nan")},
        {"bootstrap": 50},
        {"bootstrap": True},
        {"bootstrap": 10**9},
        {"seed": -1},
        {"seed": None},
    ],
)
def test_bad_options_are_input_errors(kwargs: dict[str, object]) -> None:
    with pytest.raises(InputError):
        categorical_agreement([1, 2], [1, 2], scale="ordinal", **kwargs)  # type: ignore[arg-type]


def test_dropped_resamples_are_counted_in_a_warning() -> None:
    res = categorical_agreement(
        *from_table([[99, 0], [0, 1]], [1, 2]), scale="nominal", bootstrap=500
    )
    assert any("dropped" in w and "alpha" in w and "of 500" in w for w in res.warnings)
    assert math.isfinite(res.krippendorff_alpha.ci_low)


def test_json_round_trip_with_undefined_values() -> None:
    res = categorical_agreement([3] * 6, [3] * 6, scale="ordinal", bootstrap=100)
    text = res.model_dump_json()
    json.loads(text, parse_constant=lambda t: (_ for _ in ()).throw(AssertionError(t)))
    assert CategoricalAgreement.model_validate_json(text).model_dump_json() == text


def test_100k_items_with_1000_resamples_is_fast() -> None:
    rng = np.random.default_rng(0)
    human = rng.integers(1, 6, size=100_000).astype(float)
    judge = np.clip(human + rng.integers(-1, 2, size=100_000), 1, 5).astype(float)
    start = time.perf_counter()
    categorical_agreement(human, judge, scale="ordinal", bootstrap=1000)
    assert time.perf_counter() - start < 2.0
