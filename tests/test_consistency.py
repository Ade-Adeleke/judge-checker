"""Consistency statistics: flip rate and Fleiss' kappa across repeated runs."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from judge_checker import InputError
from judge_checker.models import Verdict
from judge_checker.stats.bootstrap import percentile_interval
from judge_checker.stats.consistency import Consistency, consistency, fleiss_bootstrap
from judge_checker.stats.humans import fleiss_kappa
from judge_checker.stats.intervals import wilson_interval


def runs_of(patterns: dict[str, list[object]], judge_id: str = "j") -> list[Verdict]:
    return [
        Verdict(item_id=i, label=label, sample_index=s, judge_id=judge_id)  # type: ignore[arg-type]
        for i, labels in patterns.items()
        for s, label in enumerate(labels)
    ]


HAND = {"a": [1, 1, 1], "b": [1, 1, 0], "c": [0, 0, 0], "d": [1, 0, 0]}


def test_flip_rate_hand_worked() -> None:
    c = consistency(runs_of(HAND), bootstrap=0)
    assert c.flip_rate.value == 0.5
    assert (c.n_items, c.runs, c.flip_rate.n) == (4, 3, 4)
    assert c.flip_rate.method == "wilson"
    low, high = wilson_interval(2, 4, 0.95)
    assert c.flip_rate.ci_low == pytest.approx(float(low))
    assert c.flip_rate.ci_high == pytest.approx(float(high))
    assert c.flipped_ids == ["b", "d"]


def coin_flips(runs: int, stable: int) -> dict[str, list[object]]:
    """``stable`` items that never change, and one item per pattern of ``runs`` fair coin flips."""
    patterns = {f"s{i}": [i % 2] * runs for i in range(stable)}
    return patterns | {f"c{p}": [p >> s & 1 for s in range(runs)] for p in range(2**runs)}


def test_rerun_flip_rate_hand_worked() -> None:
    """Items b and d differ in 2 of their 3 pairs of runs: (2/3 + 2/3) / 4 = 1/3."""
    c = consistency(runs_of(HAND), bootstrap=0)
    assert c.rerun_flip_rate is not None
    assert c.rerun_flip_rate.value == pytest.approx(1 / 3)
    assert c.rerun_flip_rate.n == 4
    assert math.isnan(c.rerun_flip_rate.ci_low) and math.isnan(c.rerun_flip_rate.ci_high)


@pytest.mark.parametrize(
    "runs, stable, any_change", [(2, 16, 0.10), (3, 32, 0.15), (5, 128, 0.1875)]
)
def test_rerun_flip_rate_does_not_grow_with_the_runs(
    runs: int, stable: int, any_change: float
) -> None:
    """One item in five is a coin flip, so one rerun changes 20% x 1/2 = 10% of the verdicts."""
    c = consistency(runs_of(coin_flips(runs, stable)))
    assert c.flip_rate.value == pytest.approx(any_change)
    assert c.rerun_flip_rate is not None
    assert c.rerun_flip_rate.value == pytest.approx(0.10)
    assert c.rerun_flip_rate.ci_low < 0.10 < c.rerun_flip_rate.ci_high


def test_rerun_flip_rate_is_the_mean_over_all_pairs_of_runs() -> None:
    rng = np.random.default_rng(3)
    verdicts = rng.integers(0, 3, size=(40, 4))
    c = consistency(runs_of({f"i{n}": row.tolist() for n, row in enumerate(verdicts)}), bootstrap=0)
    pairs = [(verdicts[:, a] != verdicts[:, b]).mean() for a in range(4) for b in range(a)]
    assert c.rerun_flip_rate is not None
    assert c.rerun_flip_rate.value == pytest.approx(np.mean(pairs))


def test_rerun_flip_rate_interval_resamples_items() -> None:
    differs = np.array([0.0] * 34 + [2 / 3] * 6)  # the six mixed patterns of three coin flips
    draws = np.random.default_rng(5).multinomial(40, np.full(40, 1 / 40), size=50) @ differs / 40
    low, high, _ = percentile_interval(draws, 0.9)
    patterns = dict(sorted(coin_flips(3, 32).items(), key=lambda kv: len(set(kv[1]))))
    e = consistency(runs_of(patterns), bootstrap=50, seed=5, level=0.9).rerun_flip_rate
    assert e is not None and (e.method, e.ci_level) == ("bootstrap", 0.9)
    assert (e.ci_low, e.ci_high) == (pytest.approx(low), pytest.approx(high))
    other = consistency(runs_of(patterns), bootstrap=50, seed=6, level=0.9).rerun_flip_rate
    assert other is not None and (other.ci_low, other.ci_high) != (e.ci_low, e.ci_high)


@pytest.mark.parametrize(
    "patterns",
    [
        {"a": [1, 1], "b": [1, 0], "c": [0, 0]},  # two runs: there is only one pair
        {"a": [1, 1, 1], "b": [0, 0, 0]},  # nothing changed: resampling could only give 0 to 0
    ],
)
def test_rerun_flip_rate_equals_the_flip_rate(patterns: dict[str, list[object]]) -> None:
    c = consistency(runs_of(patterns))
    assert c.rerun_flip_rate == c.flip_rate and c.flip_rate.method == "wilson"


def test_fleiss_hand_worked() -> None:
    assert consistency(runs_of(HAND), bootstrap=0).fleiss_kappa.value == pytest.approx(1 / 3)


def test_fleiss_two_runs_matches_the_known_table() -> None:
    pats = {"a": [1, 1], "b": [1, 1], "c": [1, 0], "d": [0, 0]}
    # categories sorted 0,1 -> counts [[0,2],[0,2],[1,1],[2,0]], a relabelling of the table
    assert consistency(runs_of(pats), bootstrap=0).fleiss_kappa.value == pytest.approx(
        0.467, abs=1e-3
    )


@pytest.mark.parametrize("seed", range(5))
def test_fleiss_matches_statsmodels(seed: int) -> None:
    from statsmodels.stats.inter_rater import fleiss_kappa as sm_fleiss

    rng = np.random.default_rng(seed)
    k = int(rng.integers(2, 5))
    runs = int(rng.choice([3, 5]))
    labels = rng.integers(0, k, size=(60, runs))
    verdicts = runs_of({f"i{n}": list(map(int, row)) for n, row in enumerate(labels)})
    cats = sorted(set(labels.ravel().tolist()))
    counts = np.array([[int((row == c).sum()) for c in cats] for row in labels])
    got = consistency(verdicts, bootstrap=0).fleiss_kappa.value
    assert got == pytest.approx(float(sm_fleiss(counts, method="fleiss")), abs=1e-12)


def test_text_and_numeric_labels() -> None:
    num = consistency(runs_of(HAND), bootstrap=0)
    txt = consistency(
        runs_of({k: ["pass" if x else "fail" for x in v] for k, v in HAND.items()}), bootstrap=0
    )
    assert txt.fleiss_kappa.value == pytest.approx(num.fleiss_kappa.value)
    assert txt.flip_rate.value == num.flip_rate.value
    assert txt.labels == ["fail", "pass"]
    assert num.labels == ["0", "1"]


def test_all_identical_verdicts() -> None:
    c = consistency(runs_of({"a": [1, 1, 1], "b": [1, 1, 1]}), bootstrap=50)
    assert c.flip_rate.value == 0.0
    assert math.isnan(c.fleiss_kappa.value)
    assert math.isnan(c.fleiss_kappa.ci_low) and math.isnan(c.fleiss_kappa.ci_high)
    assert any("every verdict" in w for w in c.warnings)


def test_incomplete_items_are_left_out_and_counted() -> None:
    pats = {"a": [1, 1, 0], "b": [1, 0, 0], "c": [0, 0, 0], "d": [1, 1]}
    c = consistency(runs_of(pats), bootstrap=0)
    assert (c.n_items, c.n_incomplete) == (3, 1)
    assert any("incomplete" in w or "fewer" in w for w in c.warnings)


def test_needs_two_runs_and_two_items() -> None:
    with pytest.raises(InputError, match="runs=3"):
        consistency(runs_of({"a": [1], "b": [0]}))
    with pytest.raises(InputError, match="items"):
        consistency(runs_of({"a": [1, 0, 1], "b": [1, 0]}))


def test_several_judges_need_judge_id() -> None:
    v = runs_of(HAND, "a") + runs_of({"a": [0, 0, 0], "b": [1, 1, 1]}, "b")
    with pytest.raises(InputError, match=r"judge_id="):
        consistency(v)
    c = consistency(v, judge_id="b", bootstrap=0)
    assert c.judge_id == "b" and c.n_items == 2
    with pytest.raises(InputError, match="a, b"):
        consistency(v, judge_id="zzz")


def _noisy(n: int = 80) -> list[Verdict]:
    rng = np.random.default_rng(3)
    base = rng.integers(0, 2, n)
    flips = rng.random((n, 3)) < 0.2
    return runs_of({f"i{k}": [int(base[k] ^ flips[k, r]) for r in range(3)] for k in range(n)})


def test_bootstrap_is_seeded_and_brackets_the_estimate() -> None:
    v = _noisy()
    a, b = consistency(v, seed=1), consistency(v, seed=1)
    assert a == b
    assert consistency(v, seed=2).fleiss_kappa != a.fleiss_kappa
    k = a.fleiss_kappa
    assert k.ci_low <= k.value <= k.ci_high
    assert k.method == "bootstrap"
    off = consistency(v, bootstrap=0).fleiss_kappa
    assert off.method == "fleiss" and math.isnan(off.ci_low) and math.isnan(off.ci_high)


def test_bootstrap_matches_a_plain_loop() -> None:
    counts = np.array([[3, 0], [2, 1], [0, 3], [1, 2], [3, 0], [0, 3]], dtype=np.int64)
    n = len(counts)
    low, high, dropped = fleiss_bootstrap(counts, 0.95, 200, np.random.default_rng(7))
    rng = np.random.default_rng(7)
    weights = rng.multinomial(n, [1 / n] * n, size=200)
    draws = []
    for w in weights:
        resampled = np.repeat(counts, w, axis=0)
        draws.append(fleiss_kappa(resampled))
    ref = percentile_interval(draws, 0.95)
    assert (low, high, dropped) == pytest.approx(ref, abs=1e-12)


def test_json_round_trip_with_nan_as_null() -> None:
    c = consistency(runs_of({"a": [1, 1, 1], "b": [1, 1, 1]}), bootstrap=10)
    text = c.model_dump_json()
    assert "NaN" not in text and json.loads(text)["fleiss_kappa"]["value"] is None
    back = Consistency.model_validate_json(text)
    assert math.isnan(back.fleiss_kappa.value)
    assert back.flip_rate == c.flip_rate


def test_flipped_ids_capped_at_ten() -> None:
    c = consistency(runs_of({f"i{n:02d}": [0, 1] for n in range(30)}), bootstrap=0)
    assert c.flipped_ids == [f"i{n:02d}" for n in range(10)]


def test_bad_arguments() -> None:
    v = runs_of(HAND)
    with pytest.raises(InputError, match="level"):
        consistency(v, level=1.5)
    with pytest.raises(InputError, match="bootstrap"):
        consistency(v, bootstrap=-1)
