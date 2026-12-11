import math
import time

import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.inter_rater import cohens_kappa

from judge_checker import InputError
from judge_checker.stats.agreement import (
    agreement_statistics,
    binary_agreement,
    kappa_standard_error,
)


def arrays(tp: int, fn: int, fp: int, tn: int) -> tuple[np.ndarray, np.ndarray]:
    human = np.array([1] * (tp + fn) + [0] * (fp + tn), dtype=float)
    judge = np.array([1] * tp + [0] * fn + [1] * fp + [0] * tn, dtype=float)
    return human, judge


RANDOM_TABLES = [
    tuple(int(x) for x in np.random.default_rng(s).integers(3, 80, size=4)) for s in range(20)
]


def test_hand_worked_example() -> None:
    res = binary_agreement(*arrays(40, 10, 20, 30))
    expected = {
        "percent_agreement": (0.7, 100),
        "cohen_kappa": (0.4, 100),
        "sensitivity": (0.8, 50),
        "specificity": (0.6, 50),
        "false_pass_rate": (0.4, 50),
        "false_fail_rate": (0.2, 50),
    }
    for name, (value, n) in expected.items():
        est = getattr(res, name)
        assert est.value == pytest.approx(value), name
        assert est.n == n, name
        assert est.ci_low <= est.value <= est.ci_high, name
        assert est.ci_level == 0.95
    assert res.warnings == []


@pytest.mark.parametrize("table", RANDOM_TABLES)
def test_kappa_matches_sklearn(table: tuple[int, int, int, int]) -> None:
    human, judge = arrays(*table)
    assert binary_agreement(human, judge).cohen_kappa.value == pytest.approx(
        cohen_kappa_score(human, judge), abs=1e-12
    )


@pytest.mark.parametrize("table", RANDOM_TABLES)
def test_kappa_standard_error_matches_statsmodels(table: tuple[int, int, int, int]) -> None:
    tp, fn, fp, tn = table
    ref = cohens_kappa(np.array([[tp, fn], [fp, tn]]), return_results=True)
    assert kappa_standard_error(tp, fn, fp, tn) == pytest.approx(ref.std_kappa, abs=1e-10)


def test_statistics_are_vectorised() -> None:
    tables = np.array([[40, 10, 20, 30], [5, 5, 5, 5], [9, 1, 2, 8]])
    stats = agreement_statistics(*tables.T)
    for i, row in enumerate(tables):
        scalar = agreement_statistics(*row)
        for key, values in stats.items():
            assert values[i] == pytest.approx(float(scalar[key]), nan_ok=True)


def test_perfect_agreement() -> None:
    res = binary_agreement(*arrays(30, 0, 0, 20))
    assert res.cohen_kappa.value == 1.0
    assert (res.cohen_kappa.ci_low, res.cohen_kappa.ci_high) == (1.0, 1.0)
    assert res.warnings == []


def test_negative_kappa_interval_inside_unit_range() -> None:
    res = binary_agreement(*arrays(2, 28, 27, 3))
    k = res.cohen_kappa
    assert k.value < 0
    assert -1.0 <= k.ci_low <= k.value <= k.ci_high <= 1.0


def test_always_pass_judge_has_zero_kappa_and_warning() -> None:
    res = binary_agreement(*arrays(30, 0, 20, 0))
    assert res.cohen_kappa.value == 0.0
    assert res.specificity.value == 0.0
    assert any("same verdict" in w for w in res.warnings)


def test_kappa_undefined_when_everyone_says_pass() -> None:
    human = np.ones(10)
    res = binary_agreement(human, human)
    assert math.isnan(res.cohen_kappa.value)
    assert math.isnan(res.cohen_kappa.ci_low) and math.isnan(res.cohen_kappa.ci_high)
    assert any("kappa" in w and "undefined" in w for w in res.warnings)


def test_empty_human_fail_class() -> None:
    res = binary_agreement(*arrays(8, 2, 0, 0))
    assert math.isnan(res.specificity.value) and res.specificity.n == 0
    assert math.isnan(res.false_pass_rate.value)
    assert any("fail" in w for w in res.warnings)
    assert res.sensitivity.value == pytest.approx(0.8)


def test_excluded_items_warn() -> None:
    human, judge = arrays(4, 1, 2, 3)
    human = np.concatenate([human, [np.nan, np.nan]])
    judge = np.concatenate([judge, [1.0, 1.0]])
    res = binary_agreement(human, judge)
    assert res.confusion.n_excluded == 2
    assert any("2 items" in w and "excluded" in w for w in res.warnings)


def test_ci_level_changes_interval_width() -> None:
    narrow = binary_agreement(*arrays(40, 10, 20, 30), ci=0.9).sensitivity
    wide = binary_agreement(*arrays(40, 10, 20, 30), ci=0.99).sensitivity
    assert wide.ci_high - wide.ci_low > narrow.ci_high - narrow.ci_low
    assert wide.ci_level == 0.99


def test_methods_are_named() -> None:
    res = binary_agreement(*arrays(40, 10, 20, 30))
    assert "not chance-corrected" in res.percent_agreement.method
    assert "kappa" in res.cohen_kappa.method.lower()
    assert "Wilson" in res.sensitivity.method


def test_scale_200k_items_is_fast() -> None:
    rng = np.random.default_rng(0)
    human = (rng.random(200_000) < 0.5).astype(float)
    judge = np.where(rng.random(200_000) < 0.85, human, 1 - human)
    start = time.perf_counter()
    binary_agreement(human, judge)
    assert time.perf_counter() - start < 1.0


@pytest.mark.parametrize("bootstrap", [0, 200])
@pytest.mark.parametrize(
    ("human", "judge"),
    [
        ([1.0] * 20, [1.0] * 10 + [0.0] * 10),  # humans all one class
        ([1.0] * 10 + [0.0] * 10, [1.0] * 20),  # always-pass judge
    ],
)
def test_single_class_rater_gives_zero_kappa_with_undefined_interval(
    human: list[float], judge: list[float], bootstrap: int
) -> None:
    k = binary_agreement(human, judge, bootstrap=bootstrap).cohen_kappa
    assert k.value == 0.0
    assert math.isnan(k.ci_low) and math.isnan(k.ci_high)
    res = binary_agreement(human, judge, bootstrap=bootstrap)
    assert any("kappa" in w and "single class" in w for w in res.warnings)


@pytest.mark.parametrize("ci", [0, 1, 1.5, -0.1, float("nan")])
def test_bad_ci_is_an_input_error(ci: float) -> None:
    with pytest.raises(InputError, match="ci"):
        binary_agreement(*arrays(40, 10, 20, 30), ci=ci)


@pytest.mark.parametrize("bootstrap", [100.5, True, 10**9])
def test_bad_bootstrap_is_an_input_error(bootstrap: object) -> None:
    with pytest.raises(InputError, match="bootstrap"):
        binary_agreement(*arrays(40, 10, 20, 30), bootstrap=bootstrap)  # type: ignore[arg-type]


@pytest.mark.parametrize("seed", [-1, None, True, 1.5])
def test_bad_seed_is_an_input_error(seed: object) -> None:
    with pytest.raises(InputError, match="seed"):
        binary_agreement(*arrays(40, 10, 20, 30), bootstrap=100, seed=seed)  # type: ignore[arg-type]
