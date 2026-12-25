import math
import time

import krippendorff
import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.inter_rater import fleiss_kappa as sm_fleiss

from judge_checker.errors import InputError
from judge_checker.stats.humans import combine_labels, human_agreement, rating_counts

NAN = float("nan")


def panel(n: int, m: int, seed: int, levels: int = 2, noise: float = 0.2, missing: float = 0.1):  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, levels, size=n)
    out = np.where(rng.random((n, m)) < noise, rng.integers(0, levels, size=(n, m)), truth[:, None])
    out = out.astype(float)
    out[rng.random((n, m)) < missing] = np.nan
    return out


def names(m: int) -> list[str]:
    return [f"ann{i}" for i in range(m)]


def test_two_annotators_ceiling_equals_kappa() -> None:
    mat = panel(80, 2, seed=1)
    res = human_agreement(mat, names(2), kind="binary", levels=[0, 1], bootstrap=100)
    both = ~np.isnan(mat).any(axis=1)
    expected = cohen_kappa_score(mat[both, 0], mat[both, 1])
    assert [a.kappa.value for a in res.per_annotator] == pytest.approx([expected, expected])
    assert res.ceiling.value == pytest.approx(expected)
    assert res.ceiling_kappa == "cohen_kappa"
    assert res.ceiling.n == int(both.sum())


def test_two_annotators_ordinal_uses_quadratic_weighted_kappa() -> None:
    mat = panel(120, 2, seed=2, levels=5, noise=0.5) + 1  # scores 1..5
    res = human_agreement(mat, names(2), kind="ordinal", levels=[1, 2, 3, 4, 5, 6], bootstrap=100)
    both = ~np.isnan(mat).any(axis=1)
    expected = cohen_kappa_score(
        mat[both, 0].astype(int), mat[both, 1].astype(int), weights="quadratic",
        labels=[1, 2, 3, 4, 5, 6],
    )  # fmt: skip
    assert res.ceiling.value == pytest.approx(expected)
    assert res.ceiling_kappa == "weighted_kappa"
    assert res.alpha_level == "ordinal"


def test_leave_one_out_three_annotators() -> None:
    mat = panel(60, 3, seed=3)
    res = human_agreement(mat, names(3), kind="binary", levels=[0, 1], bootstrap=100)
    for a, entry in enumerate(res.per_annotator):
        others = np.delete(mat, a, axis=1)
        cons = combine_labels(others).labels
        keep = ~np.isnan(mat[:, a]) & ~np.isnan(cons)
        assert entry.annotator == f"ann{a}"
        assert entry.kappa.value == pytest.approx(cohen_kappa_score(mat[keep, a], cons[keep]))
        assert entry.kappa.n == int(keep.sum())
    assert res.ceiling.value == pytest.approx(np.mean([e.kappa.value for e in res.per_annotator]))


def test_fleiss_uses_complete_items_only() -> None:
    mat = panel(70, 4, seed=4, levels=3, missing=0.1)
    res = human_agreement(mat, names(4), kind="nominal", levels=[0, 1, 2], bootstrap=100)
    full = ~np.isnan(mat).any(axis=1)
    counts = rating_counts(np.where(np.isnan(mat), -1, mat).astype(np.int64)[full], 3)
    assert res.fleiss_kappa.n == int(full.sum()) < 70
    assert res.fleiss_kappa.value == pytest.approx(sm_fleiss(counts), abs=1e-9)
    assert any("labelled by every annotator" in w for w in res.warnings)


def test_alpha_uses_items_with_two_labels() -> None:
    mat = panel(50, 3, seed=5, levels=3, missing=0.4)
    mat[0] = [1, NAN, NAN]  # a single label must not count
    res = human_agreement(mat, names(3), kind="nominal", levels=[0, 1, 2], bootstrap=100)
    expected = krippendorff.alpha(
        reliability_data=mat.T, value_domain=[0, 1, 2], level_of_measurement="nominal"
    )
    assert res.krippendorff_alpha.value == pytest.approx(expected, abs=1e-9)
    assert res.krippendorff_alpha.n == int((~np.isnan(mat)).sum(axis=1).__ge__(2).sum())


def test_no_complete_rows_fleiss_undefined() -> None:
    mat = panel(40, 3, seed=6, missing=0.0)
    mat[np.arange(40), np.arange(40) % 3] = np.nan  # every item misses one annotator
    res = human_agreement(mat, names(3), kind="binary", levels=[0, 1], bootstrap=100)
    assert math.isnan(res.fleiss_kappa.value) and math.isnan(res.fleiss_kappa.ci_low)
    assert any("Fleiss" in w and "no item" in w.lower() for w in res.warnings)
    assert not math.isnan(res.krippendorff_alpha.value)


def test_annotator_with_no_labels() -> None:
    mat = panel(40, 3, seed=7)
    mat[:, 2] = NAN
    res = human_agreement(mat, names(3), kind="binary", levels=[0, 1], bootstrap=100)
    assert math.isnan(res.per_annotator[2].kappa.value)
    assert not math.isnan(res.per_annotator[0].kappa.value)
    assert not math.isnan(res.ceiling.value)
    assert any("ann2" in w for w in res.warnings)


def test_seeded_determinism() -> None:
    mat = panel(60, 3, seed=8)
    kw = {"kind": "binary", "levels": [0, 1], "bootstrap": 200}
    a = human_agreement(mat, names(3), seed=1, **kw)  # type: ignore[arg-type]
    b = human_agreement(mat, names(3), seed=1, **kw)  # type: ignore[arg-type]
    c = human_agreement(mat, names(3), seed=2, **kw)  # type: ignore[arg-type]
    assert a == b
    assert a.fleiss_kappa.ci_low != c.fleiss_kappa.ci_low


def test_bootstrap_matches_plain_item_resampling() -> None:
    mat = panel(60, 4, seed=9, missing=0.0)
    res = human_agreement(mat, names(4), kind="binary", levels=[0, 1], bootstrap=2000, seed=0)
    rng = np.random.default_rng(123)
    reps = []
    for _ in range(2000):
        sample = mat[rng.integers(0, 60, size=60)]
        counts = rating_counts(sample.astype(np.int64), 2)
        reps.append(_fleiss(counts))
    low, high = np.nanpercentile(reps, [2.5, 97.5])
    assert res.fleiss_kappa.ci_low == pytest.approx(low, abs=0.04)
    assert res.fleiss_kappa.ci_high == pytest.approx(high, abs=0.04)


def _fleiss(counts: np.ndarray) -> float:
    from judge_checker.stats.humans import fleiss_kappa

    return fleiss_kappa(counts)


@pytest.mark.parametrize(
    "kwargs",
    [{"bootstrap": 0}, {"bootstrap": 50}, {"ci": 1.5}, {"seed": -1}, {"rule": "median"},
     {"min_labels": 0}],
)  # fmt: skip
def test_bad_options(kwargs: dict[str, object]) -> None:
    mat = panel(20, 3, seed=10)
    with pytest.raises(InputError):
        human_agreement(mat, names(3), kind="binary", levels=[0, 1], **{"bootstrap": 100, **kwargs})  # type: ignore[arg-type]


def test_needs_two_annotators_and_matching_names() -> None:
    mat = panel(20, 1, seed=11)
    with pytest.raises(InputError, match="at least 2"):
        human_agreement(mat, ["a"], kind="binary", levels=[0, 1], bootstrap=100)
    with pytest.raises(InputError, match="names"):
        human_agreement(panel(20, 3, 11), ["a"], kind="binary", levels=[0, 1], bootstrap=100)


def test_off_scale_label_is_an_error() -> None:
    mat = panel(20, 3, seed=12, levels=3)
    with pytest.raises(InputError, match="not on the scale"):
        human_agreement(mat, names(3), kind="binary", levels=[0, 1], bootstrap=100)


def test_many_items_many_annotators_is_fast() -> None:
    mat = panel(100_000, 5, seed=13, levels=5, noise=0.3)
    start = time.perf_counter()
    res = human_agreement(mat, names(5), kind="nominal", levels=[0, 1, 2, 3, 4], bootstrap=200)
    assert time.perf_counter() - start < 20
    assert 0 < res.fleiss_kappa.value < 1


def _like_for_like(mat: np.ndarray, judge: np.ndarray) -> float:
    kappas = []
    for a in range(mat.shape[1]):
        cons = combine_labels(np.delete(mat, a, axis=1)).labels
        keep = ~np.isnan(mat[:, a]) & ~np.isnan(cons)
        kappas.append(cohen_kappa_score(cons[keep], judge[keep]))
    return float(np.mean(kappas))


def test_judge_scored_against_the_same_leave_one_out_consensuses() -> None:
    mat = panel(80, 3, seed=14)
    judge = np.random.default_rng(14).integers(0, 2, size=80).astype(float)
    res = human_agreement(mat, names(3), kind="binary", levels=[0, 1], bootstrap=100, judge=judge)
    assert res.judge_like_for_like is not None
    assert res.judge_like_for_like.value == pytest.approx(_like_for_like(mat, judge))
    assert res.judge_like_for_like.n == res.ceiling.n
    assert human_agreement(mat, names(3), kind="binary", levels=[0, 1], bootstrap=100)\
        .judge_like_for_like is None  # fmt: skip


def test_judge_excludes_undefined_human_comparisons() -> None:
    # The first pair agrees perfectly. The third annotator always votes 0, so
    # neither comparison in the second pair contributes, even though the judge
    # has kappa -1 against the fourth annotator.
    mat = [[0, 0, NAN, NAN], [1, 1, NAN, NAN], [NAN, NAN, 0, 0], [NAN, NAN, 0, 1]]
    res = human_agreement(mat, names(4), kind="binary", levels=[0, 1], judge=[0, 1, 1, 0])
    assert res.ceiling.value == 1.0
    assert res.judge_like_for_like is not None
    assert res.judge_like_for_like.value == 1.0


def test_judge_excludes_undefined_human_comparisons_in_each_resample() -> None:
    # Any two rows leave a constant human or judge. Only permutations of all
    # three rows have a defined comparison, so the interval is a single point.
    mat = np.array([[0, 0], [0, 1], [1, 1]])
    judge = np.array([1, 0, 1])
    expected = _like_for_like(mat, judge)
    res = human_agreement(mat, names(2), kind="binary", levels=[0, 1], judge=judge)
    score = res.judge_like_for_like
    assert score is not None
    assert [score.value, score.ci_low, score.ci_high] == pytest.approx([expected] * 3)


@pytest.mark.parametrize("m", [3, 4, 5])
def test_equally_accurate_judge_matches_the_ceiling(m: int) -> None:
    rng = np.random.default_rng(m)
    n = 20_000
    truth = rng.integers(0, 2, size=n)
    mat = np.where(rng.random((n, m)) < 0.8, truth[:, None], 1 - truth[:, None]).astype(float)
    judge = np.where(rng.random(n) < 0.8, truth, 1 - truth).astype(float)
    res = human_agreement(mat, names(m), kind="binary", levels=[0, 1], bootstrap=100, judge=judge)
    assert res.judge_like_for_like is not None
    assert abs(res.judge_like_for_like.value - res.ceiling.value) < 0.03


def test_judge_must_line_up_and_be_complete() -> None:
    mat = panel(20, 3, seed=15)
    with pytest.raises(InputError, match="judge"):
        human_agreement(mat, names(3), kind="binary", levels=[0, 1], bootstrap=100, judge=[1, 0])
    with pytest.raises(InputError, match="judge"):
        human_agreement(
            mat, names(3), kind="binary", levels=[0, 1], bootstrap=100, judge=[NAN] * 20
        )


def test_min_labels_that_empties_the_ceiling_is_named_in_the_warning() -> None:
    mat = panel(30, 2, seed=16, missing=0.0)
    res = human_agreement(mat, names(2), kind="binary", levels=[0, 1], bootstrap=100, min_labels=2)
    assert math.isnan(res.ceiling.value)
    assert any("min_labels" in w and "--min-labels" in w for w in res.warnings)


def test_single_label_annotator_is_left_out_of_the_ceiling() -> None:
    mat = panel(60, 3, seed=17, missing=0.0)
    mat[1:, 2] = NAN  # annotator 2 labelled one item only
    res = human_agreement(mat, names(3), kind="binary", levels=[0, 1], bootstrap=100)
    first, second, third = (e.kappa.value for e in res.per_annotator)
    assert math.isnan(third)
    assert res.ceiling.value == pytest.approx((first + second) / 2)
    assert any("averages 2 of 3" in w for w in res.warnings)
    assert any("ann2" in w for w in res.warnings)
