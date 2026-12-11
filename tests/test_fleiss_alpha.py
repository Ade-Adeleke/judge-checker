import math

import krippendorff
import numpy as np
import pytest
from statsmodels.stats.inter_rater import fleiss_kappa as sm_fleiss

from judge_checker.errors import InputError
from judge_checker.stats.categorical import (
    contingency_table,
    krippendorff_alpha_from_coincidence,
    krippendorff_alpha_from_tables,
)
from judge_checker.stats.humans import (
    coincidence_from_counts,
    fleiss_kappa,
    level_index,
    rating_counts,
)

WIKIPEDIA = [
    [0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0], [2, 2, 8, 1, 1],
    [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0], [0, 2, 2, 3, 7],
]  # fmt: skip
LEVEL_SETS = {
    "nominal": [0.0, 1.0, 2.0, 3.0],
    "ordinal": [1.0, 2.0, 4.0, 5.0],  # a gap on purpose
    "interval": [1.0, 2.0, 4.0, 5.0],
}


def test_fleiss_textbook_table() -> None:
    assert fleiss_kappa(WIKIPEDIA) == pytest.approx(0.210, abs=5e-4)
    assert fleiss_kappa(WIKIPEDIA) == pytest.approx(sm_fleiss(np.array(WIKIPEDIA)), abs=1e-12)


@pytest.mark.parametrize("seed", range(8))
def test_fleiss_matches_statsmodels(seed: int) -> None:
    rng = np.random.default_rng(seed)
    ratings = rng.integers(0, 3, size=(40, 4))
    counts = np.stack([(ratings == c).sum(axis=1) for c in range(3)], axis=1)
    assert fleiss_kappa(counts) == pytest.approx(sm_fleiss(counts), abs=1e-12)


def test_fleiss_two_raters_is_scott_pi() -> None:
    assert fleiss_kappa([[2, 0], [2, 0], [1, 1], [0, 2]]) == pytest.approx(7 / 15)


def test_fleiss_unequal_ratings_rejected() -> None:
    with pytest.raises(InputError, match="same number"):
        fleiss_kappa([[2, 0], [1, 0]])


def test_fleiss_all_one_category_is_nan() -> None:
    assert math.isnan(fleiss_kappa([[3, 0], [3, 0]]))


def reliability(seed: int, levels: list[float]) -> np.ndarray:
    rng = np.random.default_rng(seed)
    data = rng.choice(levels, size=(5, 40)).astype(float)
    data[rng.random(data.shape) < 0.2] = np.nan
    data[:2, 0] = levels[0]  # keep at least two ratings in some unit
    return data


@pytest.mark.parametrize("level", ["nominal", "ordinal", "interval"])
@pytest.mark.parametrize("seed", range(6))
def test_alpha_matches_krippendorff_package_with_missing(level: str, seed: int) -> None:
    levels = LEVEL_SETS[level]
    data = reliability(seed, levels)
    counts = rating_counts(level_index(data.T, levels), len(levels))
    got = float(krippendorff_alpha_from_coincidence(coincidence_from_counts(counts), levels, level))  # type: ignore[arg-type]
    expected = krippendorff.alpha(
        reliability_data=data, value_domain=levels, level_of_measurement=level
    )
    assert got == pytest.approx(expected, abs=1e-9)


def test_coincidence_of_two_columns_matches_table_form() -> None:
    rng = np.random.default_rng(3)
    two = rng.integers(1, 4, size=(50, 2)).astype(float)
    levels = [1.0, 2.0, 3.0]
    o = coincidence_from_counts(rating_counts(level_index(two, levels), 3))
    table, _ = contingency_table(two[:, 0], two[:, 1], levels)
    assert np.allclose(o, table + table.T)
    for level in ("nominal", "ordinal", "interval"):
        a = krippendorff_alpha_from_coincidence(o, levels, level)  # type: ignore[arg-type]
        b = krippendorff_alpha_from_tables(table, levels, level)  # type: ignore[arg-type]
        assert float(a) == pytest.approx(float(b), abs=1e-12)


def test_level_index_marks_missing_and_rejects_off_scale() -> None:
    idx = level_index([[1, np.nan], [3, 2]], [1, 2, 3])
    assert idx.tolist() == [[0, -1], [2, 1]]
    with pytest.raises(InputError, match="7"):
        level_index([[1, 7]], [1, 2, 3])
