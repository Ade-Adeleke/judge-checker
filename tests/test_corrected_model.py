import math

import pytest

from judge_checker.errors import InputError
from judge_checker.stats.correction import (
    CorrectedPassRate,
    corrected_pass_rate,
    label_budget,
)
from judge_checker.stats.intervals import wilson_interval

SEPARATE = {"tp": 90, "fn": 10, "fp": 20, "tn": 80, "test_pass": 1200, "n_test": 2000}


def test_separate_test_set_hand_worked() -> None:
    r = corrected_pass_rate(**SEPARATE)
    assert (r.m_pass, r.m_fail, r.n_calibration, r.n_test) == (100, 100, 200, 2000)
    assert r.sensitivity.value == pytest.approx(0.9)
    assert r.specificity.value == pytest.approx(0.8)
    assert r.raw_pass_rate.value == pytest.approx(0.6)
    assert r.corrected.value == pytest.approx(0.4 / 0.7, abs=1e-9)
    assert r.youden_j == pytest.approx(0.7)
    assert r.reliable is True and r.clipped is False and r.test_is_calibration is False
    assert r.corrected.method.startswith("adjusted-wald")
    assert r.corrected.n == 2000
    assert r.corrected.ci_low < r.corrected.value < r.corrected.ci_high
    assert r.corrected_analytic == r.corrected
    assert r.warnings == []


def test_same_set_is_the_human_pass_rate() -> None:
    r = corrected_pass_rate(90, 10, 20, 80)
    assert r.test_is_calibration is True
    assert r.corrected.value == pytest.approx(0.5)
    low, high = wilson_interval(100, 200, 0.95)
    assert (r.corrected.ci_low, r.corrected.ci_high) == (pytest.approx(low), pytest.approx(high))
    assert "wilson" in r.corrected.method and "calibration set" in r.corrected.method
    assert r.corrected.n == 200
    assert any("separate test set" in w for w in r.warnings)
    assert r.raw_pass_rate.value == pytest.approx(0.55)


def test_same_set_with_bootstrap_warns_and_ignores_it() -> None:
    r = corrected_pass_rate(90, 10, 20, 80, bootstrap=200)
    assert "bootstrap" not in r.corrected.method
    assert any("bootstrap" in w for w in r.warnings)


def test_bootstrap_replaces_reported_interval() -> None:
    a = corrected_pass_rate(**SEPARATE, bootstrap=500, seed=1)
    b = corrected_pass_rate(**SEPARATE, bootstrap=500, seed=1)
    c = corrected_pass_rate(**SEPARATE, bootstrap=500, seed=2)
    assert a.corrected.method == "bootstrap"
    assert a.corrected_analytic.method.startswith("adjusted-wald")
    assert a == b
    assert (a.corrected.ci_low, a.corrected.ci_high) != (c.corrected.ci_low, c.corrected.ci_high)
    assert a.corrected.value == pytest.approx(0.4 / 0.7, abs=1e-9)


def test_clipped_flag_and_warning() -> None:
    r = corrected_pass_rate(95, 5, 20, 80, 1940, 2000)
    assert r.corrected.value == 1.0
    assert r.clipped is True
    assert any("clipped" in w for w in r.warnings)


def test_unreliable_judge_keeps_numbers_but_flags() -> None:
    r = corrected_pass_rate(60, 40, 45, 55, 1000, 2000)
    assert r.reliable is False
    assert math.isfinite(r.corrected.value)
    assert any("Youden" in w for w in r.warnings)


def test_judge_at_chance_is_undefined() -> None:
    r = corrected_pass_rate(50, 50, 50, 50, 1000, 2000)
    assert math.isnan(r.corrected.value)
    assert math.isnan(r.corrected.ci_low) and math.isnan(r.corrected.ci_high)
    assert r.reliable is False
    assert any("chance" in w for w in r.warnings)


def test_missing_class_is_an_error() -> None:
    with pytest.raises(InputError, match=r"human-pass.*more"):
        corrected_pass_rate(0, 0, 20, 80, 10, 100)
    with pytest.raises(InputError, match=r"human-fail.*more"):
        corrected_pass_rate(20, 80, 0, 0, 10, 100)


@pytest.mark.parametrize(
    ("kwargs", "name"),
    [
        ({"tp": -1}, "tp"),
        ({"n_test": 0, "test_pass": 0}, "n_test"),
        ({"test_pass": 2001}, "test_pass"),
        ({"n_test": None}, "test_pass"),
        ({"test_pass": None}, "n_test"),
        ({"bootstrap": -1}, "bootstrap"),
        ({"level": 1.5}, "level"),
        ({"min_youden": 1.0}, "min_youden"),
    ],
)
def test_other_input_errors(kwargs: dict[str, int | None | float], name: str) -> None:
    args: dict[str, int | None | float] = dict(SEPARATE)
    args.update(kwargs)
    with pytest.raises(InputError, match=name):
        corrected_pass_rate(**args)  # type: ignore[arg-type]


def test_json_round_trip_with_nan_as_null() -> None:
    chance = corrected_pass_rate(50, 50, 50, 50, 1000, 2000)
    text = chance.model_dump_json()
    assert "null" in text and "NaN" not in text
    back = CorrectedPassRate.model_validate_json(text)
    assert math.isnan(back.corrected.value)
    assert back.model_dump_json() == text
    ok = corrected_pass_rate(**SEPARATE)
    assert CorrectedPassRate.model_validate_json(ok.model_dump_json()) == ok


def test_labels_needed_delegates_to_label_budget() -> None:
    r = corrected_pass_rate(**SEPARATE)
    expected = label_budget(
        r.raw_pass_rate.value,
        r.n_test,
        r.specificity.value,
        r.m_fail,
        r.sensitivity.value,
        r.m_pass,
        0.05,
        r.level,
    )
    assert r.labels_needed(0.05) == expected
    assert expected.attainable is True


@pytest.mark.parametrize(
    ("counts", "target"),
    [((396, 4, 60, 40, 3704, 4000), 0.05), ((392, 8, 8, 392, 52, 104), 0.1)],
)
def test_labels_needed_explains_a_wider_bootstrap_interval(
    counts: tuple[int, ...], target: float
) -> None:
    r = corrected_pass_rate(*counts, bootstrap=1000, seed=0)
    assert (r.corrected_analytic.ci_high - r.corrected_analytic.ci_low) / 2 < target
    assert (r.corrected.ci_high - r.corrected.ci_low) / 2 > target
    b = r.labels_needed(target)
    assert b.attainable and b.extra_test == b.extra_total == 0
    assert "adjusted Wald" in b.note and "bootstrap" in b.note
    assert corrected_pass_rate(*counts).labels_needed(target).note in b.note
    assert "bootstrap" not in r.labels_needed(0.15).note


def test_labels_needed_without_a_test_set_says_so() -> None:
    b = corrected_pass_rate(90, 10, 20, 80).labels_needed(0.05)
    assert b.attainable is False
    assert b.extra_total == 0
    assert "test set" in b.note


def test_bootstrap_drops_are_reported() -> None:
    r = corrected_pass_rate(1, 0, 0, 1, 1, 2, bootstrap=500)
    assert any("bootstrap draws" in w for w in r.warnings)
    clean = corrected_pass_rate(**SEPARATE, bootstrap=500)
    assert not any("bootstrap draws" in w for w in clean.warnings)


def test_same_set_does_not_blame_the_judge_for_the_human_rate() -> None:
    r = corrected_pass_rate(50, 50, 50, 50)
    assert r.corrected.value == pytest.approx(0.5)
    assert r.reliable is True
    assert not any("chance" in w or "Youden" in w for w in r.warnings)


def test_clipping_warning_mentions_sampling_noise() -> None:
    r = corrected_pass_rate(95, 5, 20, 80, 1940, 2000)
    text = " ".join(w for w in r.warnings if "clipped" in w)
    assert "sampling" in text and "different populations" in text


@pytest.mark.parametrize(("test_pass", "edge"), [(2000, 1.0), (0, 0.0)])
def test_zero_width_interval_is_explained(test_pass: int, edge: float) -> None:
    r = corrected_pass_rate(95, 5, 20, 80, test_pass, 2000)
    assert r.corrected.ci_low == r.corrected.ci_high == edge
    assert any("zero width" in w and "not" in w for w in r.warnings)
