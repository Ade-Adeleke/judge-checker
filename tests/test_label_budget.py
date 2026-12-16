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


def test_budget_equal_split_hand_worked() -> None:
    b = label_budget(0.6, 2000, 0.8, 100, 0.9, 100, 0.05)
    assert b.attainable is True
    assert (b.extra_pass, b.extra_fail, b.extra_total) == (196, 196, 392)
    assert b.target_half_width == 0.05


def test_budget_unattainable_when_test_noise_dominates() -> None:
    b = label_budget(0.6, 2000, 0.8, 100, 0.9, 100, 0.03)
    assert b.attainable is False
    assert b.extra_total == 0
    assert "test items" in b.note


def test_budget_fixed_class_already_past_its_optimum() -> None:
    b = label_budget(0.6, 2000, 0.8, 100, 0.9, 5000, 0.05)
    assert (b.extra_pass, b.extra_fail) == (0, 53)
    assert b.attainable is True


def test_budget_nothing_needed_when_already_narrow() -> None:
    b = label_budget(0.6, 2000, 0.8, 5000, 0.9, 5000, 0.05)
    assert b.extra_total == 0
    assert b.attainable is True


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
        width = planning_half_width(p, n, q0, m0 + b.extra_fail, q1, m1 + b.extra_pass)
        assert width <= target + 1e-9
        assert b.extra_total == b.extra_pass + b.extra_fail
    assert checked >= 10


def test_budget_boundary_q_hats() -> None:
    b = label_budget(0.5, 2000, 1.0, 50, 1.0, 50, 0.05)
    assert b.extra_total == 0
    assert "boundary" in b.note


def test_budget_unreliable_judge() -> None:
    b = label_budget(0.5, 2000, 0.4, 50, 0.5, 50, 0.05)
    assert b.attainable is False
    assert "chance" in b.note


@pytest.mark.parametrize("bad", [0.0, 1.5, -0.1])
def test_budget_rejects_bad_target(bad: float) -> None:
    with pytest.raises(InputError, match="target_half_width"):
        label_budget(0.6, 2000, 0.8, 100, 0.9, 100, bad)
