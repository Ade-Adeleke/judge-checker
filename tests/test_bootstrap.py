import math
import time

import numpy as np
import pytest

from judge_checker import InputError
from judge_checker.stats.agreement import binary_agreement
from judge_checker.stats.bootstrap import bootstrap_tables, percentile_interval


def arrays(tp: int, fn: int, fp: int, tn: int) -> tuple[np.ndarray, np.ndarray]:
    human = np.array([1] * (tp + fn) + [0] * (fp + tn), dtype=float)
    judge = np.array([1] * tp + [0] * fn + [1] * fp + [0] * tn, dtype=float)
    return human, judge


def test_tables_sum_to_n_and_have_right_shape() -> None:
    t = bootstrap_tables(40, 10, 20, 30, 500, np.random.default_rng(0))
    assert t.shape == (500, 4)
    assert (t.sum(axis=1) == 100).all()


def test_tables_are_deterministic_for_a_seed() -> None:
    a = bootstrap_tables(40, 10, 20, 30, 50, np.random.default_rng(1))
    b = bootstrap_tables(40, 10, 20, 30, 50, np.random.default_rng(1))
    c = bootstrap_tables(40, 10, 20, 30, 50, np.random.default_rng(2))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_resampling_matches_naive_item_bootstrap_in_distribution() -> None:
    cells = (25, 5, 10, 20)
    n, reps = sum(cells), 4000
    fast = bootstrap_tables(*cells, reps, np.random.default_rng(0))
    labels = np.repeat(np.arange(4), cells)
    idx = np.random.default_rng(1).integers(0, n, size=(reps, n))
    naive = np.stack([(labels[idx] == k).sum(axis=1) for k in range(4)], axis=1)
    for k in range(4):
        sd = fast[:, k].std()
        assert abs(fast[:, k].mean() - naive[:, k].mean()) < 4 * math.sqrt(2) * sd / math.sqrt(reps)
        assert fast[:, k].std() == pytest.approx(naive[:, k].std(), rel=0.1)


def test_percentile_interval_ignores_nan_and_counts_them() -> None:
    low, high, dropped = percentile_interval([np.nan, 1.0, 2.0, 3.0, np.nan], level=0.5)
    assert (low, high, dropped) == (1.5, 2.5, 2)


def test_percentile_interval_all_nan() -> None:
    low, high, dropped = percentile_interval([np.nan, np.nan])
    assert math.isnan(low) and math.isnan(high) and dropped == 2


def test_binary_agreement_bootstrap_is_reproducible() -> None:
    h, j = arrays(40, 10, 20, 30)
    a = binary_agreement(h, j, bootstrap=500, seed=3)
    b = binary_agreement(h, j, bootstrap=500, seed=3)
    c = binary_agreement(h, j, bootstrap=500, seed=4)
    assert a == b
    assert a.cohen_kappa != c.cohen_kappa


def test_bootstrap_close_to_analytic_on_large_sample() -> None:
    h, j = arrays(2000, 400, 600, 2000)
    analytic = binary_agreement(h, j).cohen_kappa
    boot = binary_agreement(h, j, bootstrap=2000, seed=0).cohen_kappa
    assert boot.ci_low == pytest.approx(analytic.ci_low, abs=0.02)
    assert boot.ci_high == pytest.approx(analytic.ci_high, abs=0.02)


def test_bootstrap_point_estimates_unchanged() -> None:
    h, j = arrays(40, 10, 20, 30)
    base, boot = binary_agreement(h, j), binary_agreement(h, j, bootstrap=300)
    for name in ("percent_agreement", "cohen_kappa", "sensitivity", "specificity"):
        assert getattr(boot, name).value == getattr(base, name).value


def test_bootstrap_with_rare_class_drops_undefined_replicates_and_warns() -> None:
    h, j = arrays(150, 20, 1, 1)
    res = binary_agreement(h, j, bootstrap=1000, seed=0)
    assert any("dropped" in w and "bootstrap" in w for w in res.warnings)
    assert math.isfinite(res.cohen_kappa.ci_low) and math.isfinite(res.cohen_kappa.ci_high)


@pytest.mark.parametrize("b", [10, 99, -5])
def test_bootstrap_rejects_tiny_b(b: int) -> None:
    with pytest.raises(InputError, match="100"):
        binary_agreement(*arrays(40, 10, 20, 30), bootstrap=b)


def test_bootstrap_method_string_mentions_bootstrap() -> None:
    res = binary_agreement(*arrays(40, 10, 20, 30), bootstrap=200)
    for name in ("percent_agreement", "cohen_kappa", "sensitivity", "false_fail_rate"):
        assert "bootstrap percentile interval over 200 item resamples" in getattr(res, name).method
    assert "not chance-corrected" in res.percent_agreement.method


def test_bootstrap_100k_items_under_one_second_with_2000_resamples() -> None:
    rng = np.random.default_rng(0)
    human = (rng.random(100_000) < 0.5).astype(float)
    judge = np.where(rng.random(100_000) < 0.85, human, 1 - human)
    start = time.perf_counter()
    binary_agreement(human, judge, bootstrap=2000)
    assert time.perf_counter() - start < 1.0
