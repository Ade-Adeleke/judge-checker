import math

import numpy as np
import pytest
from scipy.stats import norm

from judge_checker.errors import InputError
from judge_checker.stats.correction import label_budget, rogan_gladen


def planning_half_width(
    p: float, n: int, q0: float, m0: int, q1: float, m1: int, level: float = 0.95
) -> float:
    """The unadjusted delta-method half-width the budget plans with (Eq. 15)."""
    theta, _ = rogan_gladen(p, q0, q1)
    z = float(norm.ppf(1 - (1 - level) / 2))
    variance = (
        p * (1 - p) / n + (1 - theta) ** 2 * q0 * (1 - q0) / m0 + theta**2 * q1 * (1 - q1) / m1
    )
    return z * math.sqrt(variance) / (q0 + q1 - 1)


def eq8_half_width(
    p: float, n: int, q0: float, m0: int, q1: float, m1: int, level: float = 0.95
) -> float:
    """The half-width of the interval the result reports (Eq. 8, before clipping)."""
    z = float(norm.ppf(1 - (1 - level) / 2))
    n_t, m0_t, m1_t = n + z * z, m0 + 2.0, m1 + 2.0
    p_t = (n * p + z * z / 2) / n_t
    q0_t, q1_t = (m0 * q0 + 1) / m0_t, (m1 * q1 + 1) / m1_t
    theta = (p_t + q0_t - 1) / (q0_t + q1_t - 1)
    variance = (
        p_t * (1 - p_t) / n_t
        + (1 - theta) ** 2 * q0_t * (1 - q0_t) / m0_t
        + theta**2 * q1_t * (1 - q1_t) / m1_t
    )
    return z * math.sqrt(variance) / (q0_t + q1_t - 1)


def test_budget_equal_split_hand_worked() -> None:
    # The unadjusted variance needs 196 more of each class; the reported (adjusted) interval is
    # a little wider, so the budget adds the few labels that bring *that* interval to 0.05.
    b = label_budget(0.6, 2000, 0.8, 100, 0.9, 100, 0.05)
    assert b.attainable is True
    assert 196 <= b.extra_pass <= 220 and 196 <= b.extra_fail <= 220
    assert b.extra_total == b.extra_pass + b.extra_fail
    assert b.target_half_width == 0.05
    assert eq8_half_width(0.6, 2000, 0.8, 100 + b.extra_fail, 0.9, 100 + b.extra_pass) <= 0.05
    # and it is not wasteful: one label fewer of each misses the target
    assert eq8_half_width(0.6, 2000, 0.8, 99 + b.extra_fail, 0.9, 99 + b.extra_pass) > 0.05


def test_budget_unattainable_when_test_noise_dominates() -> None:
    b = label_budget(0.6, 2000, 0.8, 100, 0.9, 100, 0.03)
    assert b.attainable is False
    assert b.extra_total == 0
    assert "test items" in b.note


def test_budget_fixed_class_already_past_its_optimum() -> None:
    b = label_budget(0.6, 2000, 0.8, 100, 0.9, 5000, 0.05)
    assert b.extra_pass == 0
    assert 53 <= b.extra_fail <= 60
    assert b.attainable is True
    assert eq8_half_width(0.6, 2000, 0.8, 100 + b.extra_fail, 0.9, 5000) <= 0.05


def test_budget_nothing_needed_when_already_narrow() -> None:
    b = label_budget(0.6, 2000, 0.8, 5000, 0.9, 5000, 0.05)
    assert b.extra_total == 0
    assert b.attainable is True


@pytest.mark.parametrize(("n", "half"), [(399, 0.0499761560), (400, 0.0499146519)])
def test_budget_when_only_the_adjusted_interval_meets_the_target(n: int, half: float) -> None:
    # 1980 of 2000 correct in each calibration class and 200 test passes.
    # The planning variance left for calibration is negative at 399 items and positive at 400.
    args = (200 / n, n, 0.99, 2000, 0.99, 2000)
    assert eq8_half_width(*args) == pytest.approx(half)
    assert half < 0.05 < planning_half_width(*args)

    b = label_budget(*args, target_half_width=0.05)
    assert b.extra_test == 0
    assert b.attainable is True
    assert (b.extra_pass, b.extra_fail, b.extra_total) == (0, 0, 0)
    assert "target is met" in b.note


def test_budget_property_applying_labels_meets_target() -> None:
    rng = np.random.default_rng(5)
    checked = 0
    for _ in range(40):
        p = float(rng.uniform(0.2, 0.8))
        q0, q1 = (float(x) for x in rng.uniform(0.6, 0.97, size=2))
        n = int(rng.integers(2000, 20000))
        m0, m1 = (int(x) for x in rng.integers(20, 400, size=2))
        target = float(rng.uniform(0.03, 0.1))
        b = label_budget(p, n, q0, m0, q1, m1, target)
        if not b.attainable:
            continue
        checked += 1
        width = eq8_half_width(p, n, q0, m0 + b.extra_fail, q1, m1 + b.extra_pass)
        assert width <= target + 1e-9
        assert b.extra_total == b.extra_pass + b.extra_fail
    assert checked >= 10


def test_budget_boundary_q_hats_get_a_finite_budget() -> None:
    b = label_budget(0.5, 2000, 1.0, 50, 1.0, 50, 0.05)
    assert b.attainable is True
    assert eq8_half_width(0.5, 2000, 1.0, 50 + b.extra_fail, 1.0, 50 + b.extra_pass) <= 0.05


def test_budget_one_boundary_class_still_asks_for_its_labels() -> None:
    # Sensitivity of 1 from only 5 human-pass items is very uncertain.
    b = label_budget(0.5, 5000, 0.8, 100, 1.0, 5, 0.05)
    assert b.attainable is True and b.extra_pass > 0
    assert eq8_half_width(0.5, 5000, 0.8, 100 + b.extra_fail, 1.0, 5 + b.extra_pass) <= 0.05


def test_budget_boundary_with_an_impossible_target_is_unattainable() -> None:
    b = label_budget(0.5, 100, 1.0, 50, 1.0, 50, 0.001)
    assert b.attainable is False
    assert "test items" in b.note


def test_budget_unreliable_judge() -> None:
    b = label_budget(0.5, 2000, 0.4, 50, 0.5, 50, 0.05)
    assert b.attainable is False
    assert "chance" in b.note


@pytest.mark.parametrize("bad", [0.0, 1.5, -0.1])
def test_budget_rejects_bad_target(bad: float) -> None:
    with pytest.raises(InputError, match="target_half_width"):
        label_budget(0.6, 2000, 0.8, 100, 0.9, 100, bad)


def test_budget_reports_test_set_bottleneck() -> None:
    b = label_budget(0.5, 800, 0.9, 300, 0.9, 300, 0.05)
    assert b.attainable is True
    assert "test set" in b.note.lower()
    assert b.extra_test == 164
    assert eq8_half_width(0.5, 964, 0.9, 300, 0.9, 300) <= 0.05
    assert eq8_half_width(0.5, 963, 0.9, 300, 0.9, 300) > 0.05


def test_budget_calibration_limited() -> None:
    b = label_budget(0.5, 5000, 0.9, 100, 0.9, 100, 0.05)
    assert b.attainable is True
    assert b.extra_test is None


def test_budget_test_items_can_reach_target_without_more_labels() -> None:
    b = label_budget(0.5, 400, 0.9, 300, 0.9, 300, 0.05)
    assert b.attainable is False
    assert b.extra_test == 564


def test_budget_neither_strategy_alone_can_reach_target() -> None:
    b = label_budget(0.5, 400, 0.9, 100, 0.9, 100, 0.05)
    assert b.attainable is False
    assert b.extra_test is None


def test_budget_note_when_both_sources_limit_target() -> None:
    b = label_budget(0.5, 100, 0.8, 30, 0.8, 30, 0.03)
    assert b.attainable is False
    assert b.extra_test is None
    assert "both more calibration labels and more test items" in b.note
    assert "wider target" in b.note
