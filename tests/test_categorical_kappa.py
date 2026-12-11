import math

import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.inter_rater import cohens_kappa

from judge_checker import InputError
from judge_checker.stats.agreement import binary_agreement, kappa_standard_error
from judge_checker.stats.categorical import (
    contingency_table,
    kappa_standard_error_table,
    kappa_statistic,
    quadratic_weights,
)


def random_data(
    seed: int, k: int, n: int = 200, missing: float = 0.05, skip: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Human and judge scores on levels 1..k, the judge a noisy copy; ``skip`` is never used."""
    rng = np.random.default_rng(seed)
    levels = np.arange(1, k + 1)
    pool = levels[levels != skip] if skip else levels
    human = rng.choice(pool, size=n).astype(float)
    judge = np.clip(human + rng.integers(-1, 2, size=n), pool.min(), pool.max())
    if skip:
        judge = np.where(judge == skip, human, judge)
    human[rng.random(n) < missing] = np.nan
    return human, judge.astype(float), levels.astype(float)


def test_table_hand_worked() -> None:
    human = [1, 1, 2, 3, 3, 2]
    judge = [1, 2, 2, 3, 2, 2]
    table, excluded = contingency_table(human, judge, [1, 2, 3])
    np.testing.assert_array_equal(table, [[1, 1, 0], [0, 2, 0], [0, 1, 1]])
    assert excluded == 0


def test_table_excludes_missing_human_and_counts() -> None:
    table, excluded = contingency_table([1, np.nan, 2, np.nan], [1, 1, 2, 2], [1, 2])
    np.testing.assert_array_equal(table, [[1, 0], [0, 1]])
    assert excluded == 2


@pytest.mark.parametrize(
    ("human", "judge", "levels", "match"),
    [
        ([1, 2, 3], [1, 2], [1, 2, 3], r"3.*2|2.*3"),
        (np.ones((2, 2)), np.ones((2, 2)), [1, 2], "1-D"),
        ([1, 2, 3], [1, 2, np.nan], [1, 2, 3], "index 2"),
        ([1, 2, 3], [1, 2, 7], [1, 2, 3, 4, 5], r"7.*1.*5|7"),
        ([np.nan, np.nan], [1, 2], [1, 2], "missing"),
        ([1, 2], [1, 2], [2, 1], "ascending"),
    ],
)
def test_table_errors(human: object, judge: object, levels: object, match: str) -> None:
    with pytest.raises(InputError, match=match):
        contingency_table(human, judge, levels)  # type: ignore[arg-type]


def test_quadratic_weights_use_values_not_ranks() -> None:
    w = quadratic_weights([1, 2, 4, 5])
    assert w[1, 2] == pytest.approx((4 - 2) ** 2 / 16)
    assert w[0, 3] == 1.0 and np.allclose(np.diag(w), 0)
    assert quadratic_weights([3]).tolist() == [[0.0]]


@pytest.mark.parametrize("seed", range(20))
def test_unweighted_kappa_matches_sklearn(seed: int) -> None:
    human, judge, levels = random_data(seed, k=2 + seed % 5)
    table, _ = contingency_table(human, judge, levels)
    keep = ~np.isnan(human)
    expected = cohen_kappa_score(human[keep], judge[keep], labels=levels)
    assert float(kappa_statistic(table)) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("seed", range(20))
def test_quadratic_weighted_kappa_matches_sklearn_with_full_scale(seed: int) -> None:
    human, judge, levels = random_data(seed, k=5, skip=3)  # nobody uses level 3
    table, _ = contingency_table(human, judge, levels)
    keep = ~np.isnan(human)
    expected = cohen_kappa_score(human[keep], judge[keep], labels=levels, weights="quadratic")
    got = float(kappa_statistic(table, quadratic_weights(levels)))
    assert got == pytest.approx(expected, abs=1e-12)


def test_quadratic_kappa_hand_worked() -> None:
    # 18 items; rows and columns each hold 6 per level, so expected agreement is flat.
    # Observed weighted disagreement = 4 * 0.25 / 18 = 1/18; expected = 3 * (1/9) = 1/3.
    # kappa_w = 1 - (1/18) / (1/3) = 5/6; unweighted: (14/18 - 1/3) / (2/3) = 2/3.
    table = np.array([[5, 1, 0], [1, 4, 1], [0, 1, 5]])
    assert float(kappa_statistic(table, quadratic_weights([1, 2, 3]))) == pytest.approx(5 / 6)
    assert float(kappa_statistic(table)) == pytest.approx(2 / 3)


def test_kappa_is_vectorised() -> None:
    rng = np.random.default_rng(0)
    tables = rng.integers(0, 20, size=(3, 4, 4))
    w = quadratic_weights(np.arange(4))
    stacked = kappa_statistic(tables, w)
    for i in range(3):
        assert stacked[i] == pytest.approx(float(kappa_statistic(tables[i], w)))


@pytest.mark.parametrize("seed", range(20))
def test_standard_error_matches_statsmodels(seed: int) -> None:
    k = 2 + seed % 4
    human, judge, levels = random_data(seed, k=k)
    table, _ = contingency_table(human, judge, levels)
    quad = cohens_kappa(table, weights=levels, wt="quadratic", return_results=True)
    assert kappa_standard_error_table(table, quadratic_weights(levels)) == pytest.approx(
        quad.std_kappa, abs=1e-8
    )
    plain = cohens_kappa(table, weights=1 - np.eye(k), return_results=True)
    assert kappa_standard_error_table(table) == pytest.approx(plain.std_kappa, abs=1e-8)


def test_kappa_undefined_for_single_category_and_empty_table() -> None:
    assert math.isnan(float(kappa_statistic(np.array([[10]]))))
    assert math.isnan(float(kappa_statistic(np.zeros((3, 3), dtype=int))))
    assert math.isnan(kappa_standard_error_table(np.array([[10]])))


def test_two_by_two_matches_binary_agreement() -> None:
    tp, fn, fp, tn = 40, 10, 20, 30
    human = np.array([1] * (tp + fn) + [0] * (fp + tn), dtype=float)
    judge = np.array([1] * tp + [0] * fn + [1] * fp + [0] * tn, dtype=float)
    table, _ = contingency_table(human, judge, [0, 1])
    binary = binary_agreement(human, judge)
    assert float(kappa_statistic(table)) == pytest.approx(binary.cohen_kappa.value)
    assert kappa_standard_error_table(table) == pytest.approx(kappa_standard_error(tp, fn, fp, tn))
