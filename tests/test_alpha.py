import math

import krippendorff
import numpy as np
import pytest

from judge_checker.stats.bootstrap import bootstrap_cells
from judge_checker.stats.categorical import contingency_table, krippendorff_alpha_from_tables

LEVEL_SETS = {
    "nominal": [0.0, 1.0, 2.0, 3.0],
    "ordinal": [1.0, 2.0, 4.0, 5.0],  # a gap on purpose
    "interval": [1.0, 2.0, 4.0, 5.0],
}


def random_pair(
    seed: int, levels: list[float], n: int, missing: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    human = rng.choice(levels, size=n).astype(float)
    judge = np.where(rng.random(n) < 0.7, human, rng.choice(levels, size=n))
    human[rng.random(n) < missing] = np.nan
    return human, judge


@pytest.mark.parametrize("level", ["nominal", "ordinal", "interval"])
@pytest.mark.parametrize("seed", range(10))
def test_alpha_matches_krippendorff_package(level: str, seed: int) -> None:
    levels = LEVEL_SETS[level]
    human, judge = random_pair(seed, levels, n=30 + seed * 30)
    table, _ = contingency_table(human, judge, levels)
    expected = krippendorff.alpha(
        reliability_data=np.vstack([human, judge]), level_of_measurement=level
    )
    got = float(krippendorff_alpha_from_tables(table, levels, level))  # type: ignore[arg-type]
    assert got == pytest.approx(expected, abs=1e-10)


def test_alpha_perfect_agreement_is_one() -> None:
    table = np.diag([5, 7, 3])
    for level in ("nominal", "ordinal", "interval"):
        assert float(krippendorff_alpha_from_tables(table, [1, 2, 3], level)) == pytest.approx(1.0)  # type: ignore[arg-type]


def test_alpha_undefined_for_single_category_or_one_pairable_item() -> None:
    assert math.isnan(float(krippendorff_alpha_from_tables([[10]], [1], "nominal")))
    one_item = np.array([[0, 1], [0, 0]])
    assert math.isnan(float(krippendorff_alpha_from_tables(one_item, [1, 2], "nominal")))
    assert math.isnan(float(krippendorff_alpha_from_tables(np.zeros((2, 2)), [1, 2], "nominal")))


def test_alpha_is_vectorised() -> None:
    rng = np.random.default_rng(0)
    tables = rng.integers(1, 30, size=(4, 3, 3))
    for level in ("nominal", "ordinal", "interval"):
        stacked = krippendorff_alpha_from_tables(tables, [1, 2, 3], level)  # type: ignore[arg-type]
        for i in range(4):
            single = krippendorff_alpha_from_tables(tables[i], [1, 2, 3], level)  # type: ignore[arg-type]
            assert stacked[i] == pytest.approx(float(single))


def test_bootstrap_cells_shape_sum_and_seed() -> None:
    counts = np.array([[20, 3, 0], [2, 15, 4], [0, 1, 10]])
    a = bootstrap_cells(counts, 50, np.random.default_rng(1))
    assert a.shape == (50, 3, 3) and (a.sum(axis=(1, 2)) == counts.sum()).all()
    np.testing.assert_array_equal(a, bootstrap_cells(counts, 50, np.random.default_rng(1)))
    assert not np.array_equal(a, bootstrap_cells(counts, 50, np.random.default_rng(2)))
