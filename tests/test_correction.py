import math

import numpy as np
import pytest

from judge_checker.errors import InputError
from judge_checker.stats.correction import (
    adjusted_wald_interval,
    bootstrap_corrected,
    reliability,
    rogan_gladen,
    youden_j,
)


def test_rogan_gladen_hand_worked() -> None:
    value, clipped = rogan_gladen(0.6, 0.8, 0.9)
    assert value == pytest.approx(0.4 / 0.7, abs=1e-12)
    assert clipped is False


def test_rogan_gladen_perfect_judge_returns_raw_rate() -> None:
    assert rogan_gladen(0.37, 1.0, 1.0) == (pytest.approx(0.37), False)


def test_rogan_gladen_clips_high_and_low() -> None:
    assert rogan_gladen(0.95, 0.8, 0.9) == (1.0, True)
    assert rogan_gladen(0.1, 0.8, 0.9) == (0.0, True)


@pytest.mark.parametrize(("q0", "q1"), [(0.5, 0.5), (0.3, 0.4)])
def test_rogan_gladen_undefined_when_j_not_positive(q0: float, q1: float) -> None:
    value, clipped = rogan_gladen(0.5, q0, q1)
    assert math.isnan(value)
    assert clipped is False


def test_youden_j() -> None:
    assert youden_j(0.8, 0.9) == pytest.approx(0.7)
    assert youden_j(0.3, 0.4) == pytest.approx(-0.3)


def test_reliability_threshold_and_reason() -> None:
    assert reliability(0.7) == (True, None)
    assert reliability(0.2) == (True, None)
    ok, reason = reliability(0.19)
    assert ok is False
    assert reason is not None
    assert "0.19" in reason and "0.2" in reason and "labels" in reason
    assert reliability(0.19, min_youden=0.1) == (True, None)
    for j in (0.0, -0.3):
        ok, reason = reliability(j)
        assert ok is False
        assert reason is not None and "chance" in reason


@pytest.mark.parametrize("bad", [1.0, -0.1])
def test_reliability_rejects_bad_threshold(bad: float) -> None:
    with pytest.raises(InputError, match="min_youden"):
        reliability(0.5, min_youden=bad)


def test_eq8_hand_worked() -> None:
    low, high = adjusted_wald_interval(0.6, 200, 0.8, 100, 0.9, 100)
    assert (low, high) == (pytest.approx(0.44985859, abs=1e-6), pytest.approx(0.69095183, abs=1e-6))
    low, high = adjusted_wald_interval(0.6, 200, 0.8, 100, 0.9, 100, level=0.90)
    assert (low, high) == (pytest.approx(0.47022130, abs=1e-6), pytest.approx(0.67288443, abs=1e-6))


def test_eq8_boundary_q_hats_stay_finite() -> None:
    low, high = adjusted_wald_interval(0.5, 100, 1.0, 50, 1.0, 50)
    assert (low, high) == (pytest.approx(0.39628617, abs=1e-6), pytest.approx(0.60371383, abs=1e-6))


def test_eq8_endpoints_clipped_to_unit_interval() -> None:
    _, high = adjusted_wald_interval(1.0, 20, 0.9, 50, 0.95, 50)
    assert high == 1.0
    low, _ = adjusted_wald_interval(0.0, 20, 0.9, 50, 0.95, 50)
    assert low == 0.0
    for p in (0.0, 0.3, 1.0):
        lo, hi = adjusted_wald_interval(p, 20, 0.9, 50, 0.95, 50)
        assert 0.0 <= lo <= hi <= 1.0


def test_eq8_width_responds_to_level_and_data() -> None:
    def width(level: float, n: int, m: int) -> float:
        lo, hi = adjusted_wald_interval(0.6, n, 0.8, m, 0.9, m, level)
        return hi - lo

    assert width(0.99, 200, 100) > width(0.95, 200, 100) > width(0.90, 200, 100)
    assert width(0.95, 2000, 1000) < width(0.95, 200, 100)


def test_eq8_undefined_when_adjusted_j_not_positive() -> None:
    low, high = adjusted_wald_interval(0.5, 100, 0.5, 10, 0.4, 10)
    assert math.isnan(low) and math.isnan(high)


@pytest.mark.parametrize(
    ("kwargs", "name"),
    [
        ({"n": 0}, "n"),
        ({"m0": 0}, "m0"),
        ({"m1": 0}, "m1"),
        ({"p": 1.2}, "p"),
        ({"q1": -0.1}, "q1"),
        ({"q0": 1.5}, "q0"),
        ({"level": 1.0}, "level"),
    ],
)
def test_eq8_rejects_bad_inputs(kwargs: dict[str, float], name: str) -> None:
    args = {"p": 0.6, "n": 200, "q0": 0.8, "m0": 100, "q1": 0.9, "m1": 100, "level": 0.95}
    args.update(kwargs)
    with pytest.raises(InputError, match=name):
        adjusted_wald_interval(**args)  # type: ignore[arg-type]


def test_bootstrap_is_seeded_and_ordered() -> None:
    def run(seed: int) -> tuple[float, float, int]:
        return bootstrap_corrected(
            90, 10, 20, 80, 1200, 2000, 0.95, 400, np.random.default_rng(seed)
        )

    assert run(3) == run(3)
    assert run(3) != run(4)
    low, high, _ = run(3)
    assert low <= high


def test_bootstrap_close_to_analytic_at_large_n() -> None:
    # p = 0.6, q0 = 0.8, q1 = 0.9 with 2000 calibration items of each human class.
    low, high, _ = bootstrap_corrected(
        1800, 200, 400, 1600, 12000, 20000, 0.95, 2000, np.random.default_rng(0)
    )
    a_low, a_high = adjusted_wald_interval(0.6, 20000, 0.8, 2000, 0.9, 2000)
    assert low == pytest.approx(a_low, abs=0.02)
    assert high == pytest.approx(a_high, abs=0.02)


def test_bootstrap_counts_dropped_draws() -> None:
    low, high, dropped = bootstrap_corrected(
        26, 24, 24, 26, 1000, 2000, 0.95, 500, np.random.default_rng(0)
    )
    assert dropped > 0
    assert math.isfinite(low) and math.isfinite(high)


@pytest.mark.parametrize(
    ("p", "q0", "q1"), [(1.0, 0.65, 0.7), (0.0, 0.65, 0.7), (1.0, 0.7, 0.3 + 0.05)]
)
def test_eq8_both_endpoints_stay_in_the_unit_interval(p: float, q0: float, q1: float) -> None:
    # A weak judge and an extreme test rate push the raw estimate far outside [0, 1].
    low, high = adjusted_wald_interval(p, 500, q0, 40, q1, 40)
    assert 0.0 <= low <= high <= 1.0
