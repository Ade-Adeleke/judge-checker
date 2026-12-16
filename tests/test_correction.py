import math

import pytest

from judge_checker.errors import InputError
from judge_checker.stats.correction import reliability, rogan_gladen, youden_j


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
