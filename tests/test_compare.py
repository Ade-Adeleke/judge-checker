"""Tests for paired judge comparison: McNemar, Newcombe Method 10, paired bootstrap, API & CLI."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pytest
from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar
from typer.testing import CliRunner

import judge_checker
from judge_checker import (
    ComparisonCard,
    InputError,
    compare_binary,
    compare_categorical,
    compare_judges,
    mcnemar_exact,
    newcombe_paired_interval,
)
from judge_checker.cli import app
from judge_checker.stats.categorical import (
    kappa_statistic,
    krippendorff_alpha_from_tables,
    quadratic_weights,
)
from judge_checker.stats.compare import _categorical_paired_bootstrap
from judge_checker.stats.intervals import wilson_interval

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
runner = CliRunner()


# ---------------------------------------------------------------------------
# Exact McNemar test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("e", "f", "g", "h"),
    [
        (20, 0, 0, 10),
        (20, 5, 5, 10),
        (20, 2, 12, 16),
        (10, 1, 0, 5),
        (10, 0, 6, 5),
        (30, 12, 4, 25),
        (50, 25, 10, 40),
        (100, 150, 200, 100),
        (0, 7, 1, 0),
    ],
)
def test_mcnemar_exact_matches_statsmodels(e: int, f: int, g: int, h: int) -> None:
    expected = float(sm_mcnemar([[e, f], [g, h]], exact=True).pvalue)
    assert mcnemar_exact(f, g) == pytest.approx(expected, abs=1e-15)
    assert mcnemar_exact(f, g) == pytest.approx(mcnemar_exact(g, f), abs=1e-15)


@pytest.mark.parametrize(("a", "b"), [(-1, 2), (2, -1), (1.5, 2), (True, 1), (1, False)])
def test_mcnemar_exact_rejects_bad_inputs(a: object, b: object) -> None:
    with pytest.raises(InputError):
        mcnemar_exact(a, b)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Newcombe (1998) Method 10 paired Wilson score interval
# ---------------------------------------------------------------------------


def _independent_newcombe_m10(
    e: int, f: int, g: int, h: int, level: float = 0.95
) -> tuple[float, float]:
    n = e + f + g + h
    if n == 0:
        return math.nan, math.nan
    la, ua = (float(x) for x in wilson_interval(e + f, n, level))
    lb, ub = (float(x) for x in wilson_interval(e + g, n, level))
    pa, pb = (e + f) / n, (e + g) / n
    denom = float(e + g) * float(f + h) * float(e + f) * float(g + h)
    if denom == 0.0:
        phi = 0.0
    else:
        num = float(e) * float(h) - float(f) * float(g)
        phi = (max(num - n / 2.0, 0.0) if num > 0 else num) / math.sqrt(denom)
    dl = math.sqrt((pb - lb) ** 2 - 2 * phi * (pb - lb) * (ua - pa) + (ua - pa) ** 2)
    du = math.sqrt((ub - pb) ** 2 - 2 * phi * (ub - pb) * (pa - la) + (pa - la) ** 2)
    return max(-1.0, (pb - pa) - dl), min(1.0, (pb - pa) + du)


def test_newcombe_paired_matches_hand_formula_and_symmetries() -> None:
    # Newcombe (1998) Table II-style table: n=50, p_A=22/50=0.44, p_B=32/50=0.64, delta=+0.20.
    low, high = newcombe_paired_interval(20, 2, 12, 16)
    exp_low, exp_high = _independent_newcombe_m10(20, 2, 12, 16)
    assert low == pytest.approx(exp_low, abs=1e-12)
    assert high == pytest.approx(exp_high, abs=1e-12)
    assert 0.0 < low < 0.20 < high < 0.40

    # Swapping A and B negates and flips the interval exactly.
    swapped_low, swapped_high = newcombe_paired_interval(20, 12, 2, 16)
    assert swapped_low == pytest.approx(-high, abs=1e-15)
    assert swapped_high == pytest.approx(-low, abs=1e-15)

    # Complementing the event (e <-> h, f <-> g) also negates and flips exactly.
    comp_low, comp_high = newcombe_paired_interval(16, 12, 2, 20)
    assert comp_low == pytest.approx(-high, abs=1e-15)
    assert comp_high == pytest.approx(-low, abs=1e-15)


def test_newcombe_paired_correlation_direction_and_boundaries() -> None:
    # Zero discordance does NOT collapse to [0, 0] thanks to Newcombe's n/2 correction.
    low, high = newcombe_paired_interval(50, 0, 0, 50)
    assert low < 0.0 < high
    assert low == pytest.approx(-high, abs=1e-15)

    # Positive correlation narrows the interval compared to phi=0; negative widens it.
    low_pos, high_pos = newcombe_paired_interval(35, 5, 10, 35)
    la, ua = (float(x) for x in wilson_interval(40, 85, 0.95))
    lb, ub = (float(x) for x in wilson_interval(45, 85, 0.95))
    indep_width = math.hypot(45 / 85 - lb, ua - 40 / 85) + math.hypot(ub - 45 / 85, 40 / 85 - la)
    assert (high_pos - low_pos) < indep_width

    low_neg, high_neg = newcombe_paired_interval(2, 20, 20, 2)
    la2, ua2 = (float(x) for x in wilson_interval(22, 44, 0.95))
    indep_width2 = 2 * math.hypot(0.5 - la2, ua2 - 0.5)
    assert (high_neg - low_neg) > indep_width2

    # Empty table -> (nan, nan).
    el, eh = newcombe_paired_interval(0, 0, 0, 0)
    assert math.isnan(el) and math.isnan(eh)

    # Degenerate extremes stay within [-1, 1] and contain delta.
    l_all, h_all = newcombe_paired_interval(20, 0, 0, 0)
    assert l_all < 0.0 < h_all and l_all == pytest.approx(-h_all, abs=1e-15)
    l_min, h_min = newcombe_paired_interval(0, 10, 0, 0)
    assert l_min == -1.0 and -1.0 < h_min < 0.0
    l_max, h_max = newcombe_paired_interval(0, 0, 10, 0)
    assert h_max == 1.0 and 0.0 < l_max < 1.0

    # Large n (100k items -> n^4 = 1e20 > int64 max) does not overflow.
    l_big, h_big = newcombe_paired_interval(40_000, 10_000, 15_000, 35_000)
    assert 0.04 < l_big < 0.05 < h_big < 0.06


def test_newcombe_paired_rejects_bad_inputs() -> None:
    with pytest.raises(InputError):
        newcombe_paired_interval(-1, 1, 1, 1)
    with pytest.raises(InputError):
        newcombe_paired_interval(1, 1, 1, 1, level=1.0)
    with pytest.raises(InputError):
        newcombe_paired_interval(1, 1, 1, 1, level=0.0)
    with pytest.raises(InputError):
        newcombe_paired_interval(1, 1, 1, 1, level=True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Binary paired comparison
# ---------------------------------------------------------------------------


def test_compare_binary_hand_worked() -> None:
    # 10 items + 1 missing human label.
    # Human pass (6): items 0..5. A passes 4 (0,1,2,3), B passes 5 (0,1,2,3,4).
    # Human fail (4): items 6..9. A fails 2 (6,7), B fails 4 (6,7,8,9).
    # Both right: 0,1,2,3,6,7 (6). Only A right: none (0).
    # Only B right: 4,8,9 (3). Both wrong: 5 (1).
    human = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, float("nan")]
    a = [1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1]
    b = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]

    res = compare_binary(human, a, b, bootstrap=500, seed=42)
    pc = res.paired_correctness
    assert (pc.both_right, pc.only_a_right, pc.only_b_right, pc.both_wrong, pc.n_excluded) == (
        6,
        0,
        3,
        1,
        1,
    )
    assert pc.n == 10 and pc.n_discordant == 3
    assert res.percent_agreement.judge_a.value == pytest.approx(0.6)
    assert res.percent_agreement.judge_b.value == pytest.approx(0.9)
    assert res.percent_agreement.difference.value == pytest.approx(0.3)
    assert res.percent_agreement.p_value == pytest.approx(mcnemar_exact(0, 3))

    assert res.sensitivity.judge_a.value == pytest.approx(4 / 6)
    assert res.sensitivity.judge_b.value == pytest.approx(5 / 6)
    assert res.sensitivity.difference.value == pytest.approx(1 / 6)
    assert res.sensitivity.only_a == 0 and res.sensitivity.only_b == 1
    assert res.sensitivity.p_value == pytest.approx(mcnemar_exact(0, 1))

    assert res.specificity.judge_a.value == pytest.approx(0.5)
    assert res.specificity.judge_b.value == pytest.approx(1.0)
    assert res.specificity.difference.value == pytest.approx(0.5)
    assert res.specificity.only_a == 0 and res.specificity.only_b == 2

    # False-pass / false-fail differences are exact reflections of specificity / sensitivity.
    assert res.false_pass_rate.difference.value == pytest.approx(-res.specificity.difference.value)
    assert res.false_pass_rate.difference.ci_low == pytest.approx(
        -res.specificity.difference.ci_high
    )
    assert res.false_pass_rate.difference.ci_high == pytest.approx(
        -res.specificity.difference.ci_low
    )
    assert res.false_fail_rate.difference.value == pytest.approx(-res.sensitivity.difference.value)
    assert res.false_fail_rate.difference.ci_low == pytest.approx(
        -res.sensitivity.difference.ci_high
    )
    assert res.false_fail_rate.difference.ci_high == pytest.approx(
        -res.sensitivity.difference.ci_low
    )

    assert res.cohen_kappa.difference.value == pytest.approx(
        res.judge_b.cohen_kappa.value - res.judge_a.cohen_kappa.value
    )
    assert res.cohen_kappa.difference.ci_low <= res.cohen_kappa.difference.ci_high
    assert res.inter_judge.percent_agreement.value == pytest.approx(0.7)
    assert any("1 item with a missing human label" in w for w in res.warnings)

    # Exact determinism with the same seed.
    again = compare_binary(human, a, b, bootstrap=500, seed=42)
    assert again.model_dump_json() == res.model_dump_json()


def test_paired_bootstrap_tighter_than_independent_when_correlated() -> None:
    rng = np.random.default_rng(7)
    n = 300
    h = (rng.random(n) < 0.5).astype(int)
    # Judge A and B share the same base mistakes, plus B fixes a small subset -> strongly paired.
    base_err = rng.random(n) < 0.25
    a = np.where(base_err, 1 - h, h)
    b = np.where(base_err & (rng.random(n) < 0.6), 1 - h, h)

    res = compare_binary(h, a, b, bootstrap=2000, seed=3)
    paired_width = res.cohen_kappa.difference.ci_high - res.cohen_kappa.difference.ci_low

    # Independent normal CI width from separate Fleiss-Cohen-Everitt SEs:
    se_a = (res.judge_a.cohen_kappa.ci_high - res.judge_a.cohen_kappa.ci_low) / (2 * 1.959964)
    se_b = (res.judge_b.cohen_kappa.ci_high - res.judge_b.cohen_kappa.ci_low) / (2 * 1.959964)
    indep_width = 2 * 1.959964 * math.hypot(se_a, se_b)
    assert paired_width < 0.75 * indep_width
    assert res.cohen_kappa.difference.ci_low > 0.0


def test_compare_binary_edge_cases_and_errors() -> None:
    # Identical judges -> 0 discordant pairs, p=1.0, warning.
    ident = compare_binary([1, 1, 0, 0], [1, 0, 0, 1], [1, 0, 0, 1], bootstrap=0)
    assert ident.paired_correctness.n_discordant == 0
    assert ident.percent_agreement.p_value == 1.0
    assert ident.inter_judge.cohen_kappa.value == pytest.approx(1.0)
    assert math.isnan(ident.cohen_kappa.difference.ci_low)
    assert any("0 discordant pairs" in w for w in ident.warnings)
    assert any("no analytic interval" in w for w in ident.warnings)

    # All human pass -> specificity and false_pass_rate are nan; both kappa undefined if A constant.
    all_pass = compare_binary([1, 1, 1, 1], [1, 1, 1, 1], [1, 0, 1, 1], bootstrap=200, seed=0)
    assert math.isnan(all_pass.specificity.difference.value)
    assert math.isnan(all_pass.specificity.p_value)
    assert math.isnan(all_pass.false_pass_rate.difference.value)
    assert math.isnan(all_pass.cohen_kappa.difference.value)
    assert any("Humans marked no items fail" in w for w in all_pass.warnings)
    assert any("Judge A gave the same verdict" in w for w in all_pass.warnings)
    assert any("Cohen's kappa difference is undefined" in w for w in all_pass.warnings)

    # All human fail -> sensitivity and false_fail_rate are nan.
    all_fail = compare_binary([0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], bootstrap=200, seed=0)
    assert math.isnan(all_fail.sensitivity.difference.value)
    assert math.isnan(all_fail.sensitivity.p_value)
    assert any("Humans marked no items pass" in w for w in all_fail.warnings)
    assert any("Judge B gave the same verdict" in w for w in all_fail.warnings)

    # Constant Judge A (kappa=0) vs good Judge B (kappa>0) on balanced humans: delta_kappa valid!
    const_a = compare_binary(
        [1, 1, 1, 1, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 0, 0, 0, 0, 1],
        bootstrap=200,
        seed=0,
    )
    assert const_a.cohen_kappa.difference.value == pytest.approx(0.5)
    assert not math.isnan(const_a.cohen_kappa.difference.ci_low)

    # Input validation errors.
    with pytest.raises(InputError, match="same length"):
        compare_binary([1, 0], [1, 0, 1], [1, 0])
    with pytest.raises(InputError, match="judge_b verdict at index 1"):
        compare_binary([1, 0], [1, 0], [1, float("nan")])
    with pytest.raises(InputError, match="all human labels are missing"):
        compare_binary([float("nan"), float("nan")], [1, 0], [1, 0])
    with pytest.raises(InputError, match="bootstrap"):
        compare_binary([1, 0], [1, 0], [1, 0], bootstrap=50)


# ---------------------------------------------------------------------------
# Categorical paired comparison & sparse-matrix paired bootstrap check
# ---------------------------------------------------------------------------


def test_categorical_paired_bootstrap_matches_naive_loop() -> None:
    rng = np.random.default_rng(99)
    n, k, n_boot = 60, 4, 150
    lv = np.array([1.0, 2.0, 3.0, 4.0])
    hi = rng.integers(0, k, size=n)
    ai = np.clip(hi + rng.integers(-1, 2, size=n), 0, k - 1)
    bi = np.clip(hi + rng.integers(-1, 2, size=n), 0, k - 1)
    weights = quadratic_weights(lv)

    dk, dwk, da = _categorical_paired_bootstrap(hi, ai, bi, lv, weights, "ordinal", n_boot, seed=11)
    assert dwk is not None

    # Reconstruct the exact same multinomial draws over unique triples and loop manually.
    codes = (hi.astype(np.int64) * k + ai.astype(np.int64)) * k + bi.astype(np.int64)
    uniq, counts = np.unique(codes, return_counts=True)
    draws = np.random.default_rng(11).multinomial(n, counts / n, size=n_boot)
    u_h, u_a, u_b = uniq // (k * k), (uniq // k) % k, uniq % k
    for idx in range(n_boot):
        ta = np.zeros((k, k), dtype=np.float64)
        tb = np.zeros((k, k), dtype=np.float64)
        for j in range(len(uniq)):
            ta[u_h[j], u_a[j]] += draws[idx, j]
            tb[u_h[j], u_b[j]] += draws[idx, j]
        assert dk[idx] == pytest.approx(
            float(kappa_statistic(tb) - kappa_statistic(ta)), abs=1e-12, nan_ok=True
        )
        assert dwk[idx] == pytest.approx(
            float(kappa_statistic(tb, weights) - kappa_statistic(ta, weights)),
            abs=1e-12,
            nan_ok=True,
        )
        assert da[idx] == pytest.approx(
            float(
                krippendorff_alpha_from_tables(tb, lv, "ordinal")
                - krippendorff_alpha_from_tables(ta, lv, "ordinal")
            ),
            abs=1e-12,
            nan_ok=True,
        )


def test_compare_categorical_ordinal_and_nominal() -> None:
    human = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, float("nan")]
    a = [1, 1, 2, 3, 4, 2, 2, 3, 3, 4, 5]  # only uses 1..4
    b = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 5]  # uses 1..5, exact match

    ord_res = compare_categorical(human, a, b, scale="ordinal", bootstrap=200, seed=5)
    assert ord_res.levels == ["1", "2", "3", "4", "5"]
    assert ord_res.paired_correctness.n == 10
    assert ord_res.paired_correctness.n_excluded == 1
    assert ord_res.paired_correctness.only_b_right == 7
    assert ord_res.weighted_kappa is not None
    assert ord_res.weighted_kappa.difference.value > 0
    assert ord_res.krippendorff_alpha.difference.value > 0
    assert ord_res.inter_judge.weighted_kappa is not None
    assert ord_res.alpha_level == "ordinal"

    # Nominal scale: no weighted_kappa, custom names.
    nom_res = compare_categorical(
        [0, 1, 2, 0, 1, 2],
        [0, 0, 2, 0, 2, 2],
        [0, 1, 2, 0, 1, 2],
        scale="nominal",
        levels=[0, 1, 2],
        names=["safe", "spam", "unsafe"],
        bootstrap=0,
    )
    assert nom_res.weighted_kappa is None
    assert nom_res.inter_judge.weighted_kappa is None
    assert nom_res.alpha_level == "nominal"
    assert nom_res.levels == ["safe", "spam", "unsafe"]
    assert math.isnan(nom_res.cohen_kappa.difference.ci_low)
    assert any("no analytic intervals" in w for w in nom_res.warnings)

    # Constant Judge A vs varied Judge B: inter-judge kappa is 0 with undefined CI.
    one_const = compare_categorical(
        [1, 2, 3, 1, 2, 3], [2, 2, 2, 2, 2, 2], [1, 2, 3, 1, 2, 3], scale="ordinal", bootstrap=0
    )
    assert one_const.inter_judge.cohen_kappa.value == 0.0
    assert math.isnan(one_const.inter_judge.cohen_kappa.ci_low)

    # Constant judges & degenerate single-category warnings.
    deg = compare_categorical([1, 1, 1], [1, 1, 1], [1, 1, 1], scale="ordinal", bootstrap=0)
    assert math.isnan(deg.cohen_kappa.difference.value)
    assert math.isnan(deg.krippendorff_alpha.difference.value)
    assert any("Judge A used a single category" in w for w in deg.warnings)
    assert any("Judge B used a single category" in w for w in deg.warnings)
    assert any("Krippendorff's alpha difference is undefined" in w for w in deg.warnings)

    # Input validation errors.
    with pytest.raises(InputError, match="unknown scale"):
        compare_categorical([1, 2], [1, 2], [1, 2], scale="binary")  # type: ignore[arg-type]
    with pytest.raises(InputError, match="names has 2 entries"):
        compare_categorical([1, 2, 3], [1, 2, 3], [1, 2, 3], scale="ordinal", names=["a", "b"])
    with pytest.raises(InputError, match="item 'bad'"):
        compare_categorical(
            [1, 2], [1, 2], [1, 9], scale="ordinal", levels=[1, 2, 3], ids=["ok", "bad"]
        )


# ---------------------------------------------------------------------------
# High-level compare_judges API, multi-judge files, nominal remap, gates, report
# ---------------------------------------------------------------------------


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_compare_judges_two_files_and_single_multi_judge_file(tmp_path: Path) -> None:
    labels = _write_jsonl(
        tmp_path / "labels.jsonl",
        [{"id": f"i{i}", "human_label": "pass" if i < 10 else "fail"} for i in range(20)],
    )
    rows_a = [
        {"id": f"i{i}", "judge_label": "pass" if i < 7 or i >= 17 else "fail"} for i in range(20)
    ]
    rows_b = [
        {"id": f"i{i}", "judge_label": "pass" if i < 9 or i >= 19 else "fail"} for i in range(20)
    ]
    va = _write_jsonl(tmp_path / "baseline.jsonl", rows_a)
    vb = _write_jsonl(tmp_path / "candidate.jsonl", rows_b)

    # Two files without judge_id -> uses distinct file stems.
    card = compare_judges(labels, va, vb, bootstrap=200, seed=0, fail_under_delta_kappa=0.2)
    assert card.judge_a_id == "baseline" and card.judge_b_id == "candidate"
    assert card.verdicts_a_file == "baseline.jsonl" and card.verdicts_b_file == "candidate.jsonl"
    assert card.gates_passed is True
    assert card.gates[0].name == "delta_cohen_kappa >= 0.2"

    # Single multi-judge file (auto-selects when exactly 2 judges).
    combined = _write_jsonl(
        tmp_path / "all_verdicts.jsonl",
        [
            *[{**r, "judge_id": "alpha"} for r in rows_a],
            *[{**r, "judge_id": "beta"} for r in rows_b],
        ],
    )
    card_one = compare_judges(labels, combined, bootstrap=200, seed=0)
    assert card_one.judge_a_id == "alpha" and card_one.judge_b_id == "beta"
    assert card_one.verdicts_a_file == card_one.verdicts_b_file == "all_verdicts.jsonl"
    assert card_one.comparison.cohen_kappa.difference.value == pytest.approx(
        card.comparison.cohen_kappa.difference.value
    )

    # Strict JSON round-trip preserves exact fields and null <-> nan.
    raw_json = card.to_json()
    assert "NaN" not in raw_json
    reloaded = ComparisonCard.model_validate_json(raw_json)
    assert reloaded.to_json() == raw_json

    # Same file stems in different subdirectories fall back to judge_a / judge_b.
    sub_a, sub_b = tmp_path / "a", tmp_path / "b"
    sub_a.mkdir()
    sub_b.mkdir()
    va2 = _write_jsonl(sub_a / "verdicts.jsonl", rows_a)
    vb2 = _write_jsonl(sub_b / "verdicts.jsonl", rows_b)
    same_stem = compare_judges(labels, va2, vb2, bootstrap=0)
    assert (same_stem.judge_a_id, same_stem.judge_b_id) == ("judge_a", "judge_b")

    # Multi-judge errors: 1 judge, 3 judges without selection, partial selection, identical judges.
    with pytest.raises(InputError, match="only one judge"):
        compare_judges(labels, va)
    three = _write_jsonl(
        tmp_path / "three.jsonl",
        [
            *[{**r, "judge_id": "j1"} for r in rows_a],
            *[{**r, "judge_id": "j2"} for r in rows_b],
            *[{**r, "judge_id": "j3"} for r in rows_b],
        ],
    )
    with pytest.raises(InputError, match="3 judges"):
        compare_judges(labels, three)
    with pytest.raises(InputError, match="choose both"):
        compare_judges(labels, three, judge_a="j1")
    with pytest.raises(InputError, match="different judges"):
        compare_judges(labels, three, judge_a="j1", judge_b="j1")


def test_compare_judges_nominal_disjoint_judge_only_categories_do_not_collide(
    tmp_path: Path,
) -> None:
    # Humans only use "good" and "bad". Judge A uses "only_a", Judge B uses "only_b".
    # They MUST NOT collide onto the same integer code in inter-judge agreement!
    labels = _write_jsonl(
        tmp_path / "labels.jsonl",
        [
            {"id": "1", "human_label": "good"},
            {"id": "2", "human_label": "bad"},
            {"id": "3", "human_label": "good"},
            {"id": "4", "human_label": "bad"},
        ],
    )
    va = _write_jsonl(
        tmp_path / "a.jsonl",
        [
            {"id": "1", "judge_label": "good"},
            {"id": "2", "judge_label": "bad"},
            {"id": "3", "judge_label": "only_a"},
            {"id": "4", "judge_label": "only_a"},
        ],
    )
    vb = _write_jsonl(
        tmp_path / "b.jsonl",
        [
            {"id": "1", "judge_label": "good"},
            {"id": "2", "judge_label": "bad"},
            {"id": "3", "judge_label": "only_b"},
            {"id": "4", "judge_label": "only_b"},
        ],
    )
    card = compare_judges(labels, va, vb, scale="nominal", bootstrap=0)
    assert card.comparison.scale == "nominal"
    assert card.comparison.levels == ["bad", "good", "only_a", "only_b"]
    # Judges agree only on items 1 and 2 (2/4 = 0.5), NOT 4/4!
    assert card.comparison.inter_judge.percent_agreement.value == pytest.approx(0.5)
    assert any("categories no human used" in w for w in card.comparison.warnings)


def test_compare_judges_ordinal_pairwise_and_multi_annotator(tmp_path: Path) -> None:
    # Ordinal with explicit levels and delta_weighted_kappa gate.
    ord_card = compare_judges(
        EXAMPLES / "ordinal_labels.jsonl",
        EXAMPLES / "ordinal_verdicts.jsonl",
        EXAMPLES / "ordinal_verdicts.jsonl",
        scale="ordinal",
        levels=(1, 5),
        bootstrap=100,
        seed=0,
        fail_under_delta_kappa=0.0,
    )
    assert ord_card.gates_passed is True
    assert ord_card.gates[0].name == "delta_weighted_kappa >= 0.0"

    # Pairwise scale.
    pw_card = compare_judges(
        EXAMPLES / "pairwise_labels.jsonl",
        EXAMPLES / "pairwise_verdicts.jsonl",
        EXAMPLES / "pairwise_verdicts.jsonl",
        scale="pairwise",
        bootstrap=100,
        seed=0,
    )
    assert pw_card.label_kind == "pairwise"
    assert pw_card.comparison.scale == "nominal"
    assert pw_card.comparison.levels == ["A", "B", "tie"]

    # Multi-annotator consensus (majority, unanimous, single annotator).
    multi_card = compare_judges(
        EXAMPLES / "multi_labels.jsonl",
        EXAMPLES / "multi_verdicts.jsonl",
        EXAMPLES / "multi_verdicts.jsonl",
        combine="majority",
        min_labels=2,
        bootstrap=0,
    )
    assert "consensus (majority of 3 annotators" in multi_card.annotator
    assert any("tied or disagreed" in w for w in multi_card.comparison.warnings)

    one_ann = compare_judges(
        EXAMPLES / "multi_labels.jsonl",
        EXAMPLES / "multi_verdicts.jsonl",
        EXAMPLES / "multi_verdicts.jsonl",
        annotator="ann1",
        bootstrap=0,
    )
    assert one_ann.annotator == "ann1"

    # combine/min_labels warning on single-annotator file.
    single_warn = compare_judges(
        EXAMPLES / "labels.jsonl",
        EXAMPLES / "verdicts.jsonl",
        EXAMPLES / "verdicts.jsonl",
        combine="unanimous",
        bootstrap=0,
    )
    assert any(
        "combine and min_labels have no effect" in w for w in single_warn.comparison.warnings
    )

    # Validation errors.
    with pytest.raises(InputError, match="fail_under_delta_kappa"):
        compare_judges(
            EXAMPLES / "labels.jsonl",
            EXAMPLES / "verdicts.jsonl",
            EXAMPLES / "verdicts.jsonl",
            fail_under_delta_kappa=2.5,
        )
    with pytest.raises(InputError, match="unknown scale"):
        compare_judges(
            EXAMPLES / "labels.jsonl",
            EXAMPLES / "verdicts.jsonl",
            EXAMPLES / "verdicts.jsonl",
            scale="bad",  # type: ignore[arg-type]
        )
    with pytest.raises(InputError, match="levels only applies"):
        compare_judges(
            EXAMPLES / "labels.jsonl",
            EXAMPLES / "verdicts.jsonl",
            EXAMPLES / "verdicts.jsonl",
            levels=(1, 5),
        )
    with pytest.raises(InputError, match="levels="):
        compare_judges(
            EXAMPLES / "ordinal_labels.jsonl",
            EXAMPLES / "ordinal_verdicts.jsonl",
            EXAMPLES / "ordinal_verdicts.jsonl",
            scale="ordinal",
            levels=(5, 1),
        )
    with pytest.raises(InputError, match="annotator 'nobody'"):
        compare_judges(
            EXAMPLES / "labels.jsonl",
            EXAMPLES / "verdicts.jsonl",
            EXAMPLES / "verdicts.jsonl",
            annotator="nobody",
        )


def test_compare_cli_and_report_roundtrip(tmp_path: Path) -> None:
    labels = _write_jsonl(
        tmp_path / "labels.jsonl",
        [{"id": f"i{i}", "human_label": "pass" if i < 6 else "fail"} for i in range(12)],
    )
    va = _write_jsonl(
        tmp_path / "v_a.jsonl",
        [{"id": f"i{i}", "judge_label": "pass" if i < 4 or i >= 10 else "fail"} for i in range(12)],
    )
    vb = _write_jsonl(
        tmp_path / "v_b.jsonl",
        [{"id": f"i{i}", "judge_label": "pass" if i < 6 else "fail"} for i in range(12)],
    )
    out_dir = tmp_path / "out"
    res = runner.invoke(
        app,
        [
            "compare",
            "--labels",
            str(labels),
            "--verdicts-a",
            str(va),
            "--verdicts-b",
            str(vb),
            "--judge-a",
            r"Base | <v1> #",
            "--judge-b",
            "Cand v2",
            "--bootstrap",
            "200",
            "--out",
            str(out_dir),
            "--format",
            "json,md",
            "--fail-under-delta-kappa",
            "0.2",
        ],
    )
    assert res.exit_code == 0, res.stderr
    card_json = out_dir / "card.json"
    card_md = out_dir / "card.md"
    assert card_json.is_file() and card_md.is_file()
    saved = ComparisonCard.model_validate_json(card_json.read_text(encoding="utf-8"))
    assert card_md.read_text(encoding="utf-8") == saved.to_markdown()

    # Saved comparison card renders via `report --format md` and `--format html`, rejects badge.
    rep_md = runner.invoke(app, ["report", str(card_json), "--format", "md"])
    assert rep_md.exit_code == 0 and rep_md.stdout == saved.to_markdown()

    pytest.importorskip("jinja2")
    rep_html = runner.invoke(app, ["report", str(card_json), "--format", "html"])
    assert rep_html.exit_code == 0 and rep_html.stdout == saved.to_html()
    assert "<h1>Judge comparison: Base | &lt;v1&gt; # vs Cand v2</h1>" in rep_html.stdout
    assert "<h2>Paired correctness</h2>" in rep_html.stdout
    assert "<h2>Inter-judge agreement</h2>" in rep_html.stdout
    assert "<script" not in rep_html.stdout

    rep_badge = runner.invoke(app, ["report", str(card_json), "--format", "badge"])
    assert rep_badge.exit_code == 2 and "comparison card" in rep_badge.stderr

    # Failing gate exits with code 1 and still writes the card.
    fail_out = tmp_path / "fail_out"
    res_fail = runner.invoke(
        app,
        [
            "compare",
            "--labels",
            str(labels),
            "--verdicts-a",
            str(vb),
            "--verdicts-b",
            str(va),
            "--bootstrap",
            "0",
            "--out",
            str(fail_out),
            "--format",
            "json",
            "--fail-under-delta-kappa",
            "0.0",
        ],
    )
    assert res_fail.exit_code == 1
    assert "Gate failed:" in res_fail.stderr
    assert (fail_out / "card.json").is_file()

    # CLI usage errors exit with code 2.
    assert (
        runner.invoke(
            app,
            ["compare", "--labels", str(labels), "--verdicts", str(va), "--verdicts-a", str(va)],
        ).exit_code
        == 2
    )
    assert runner.invoke(app, ["compare", "--labels", str(labels)]).exit_code == 2
    assert (
        runner.invoke(
            app,
            [
                "compare",
                "--labels",
                str(labels),
                "--verdicts-a",
                str(va),
                "--verdicts-b",
                str(vb),
                "--format",
                "json,md",
            ],
        ).exit_code
        == 2
    )
    assert (
        runner.invoke(
            app,
            [
                "compare",
                "--labels",
                str(labels),
                "--verdicts-a",
                str(va),
                "--verdicts-b",
                str(vb),
                "--scale",
                "nope",
            ],
        ).exit_code
        == 2
    )


def test_top_level_compare_exports() -> None:
    for name in (
        "ComparisonCard",
        "InterJudgeAgreement",
        "PairedBinaryComparison",
        "PairedCategoricalComparison",
        "PairedCorrectness",
        "PairedMetricDiff",
        "PairedProportionDiff",
        "compare_binary",
        "compare_categorical",
        "compare_judges",
        "mcnemar_exact",
        "newcombe_paired_interval",
    ):
        assert hasattr(judge_checker, name)
        assert name in judge_checker.__all__


def test_compare_100k_performance() -> None:
    rng = np.random.default_rng(123)
    n = 100_000
    h_bin = (rng.random(n) < 0.55).astype(int)
    a_bin = np.where(rng.random(n) < 0.80, h_bin, 1 - h_bin)
    b_bin = np.where(rng.random(n) < 0.86, h_bin, 1 - h_bin)
    start = time.process_time()
    bin_res = compare_binary(h_bin, a_bin, b_bin, bootstrap=1000, seed=0)
    assert time.process_time() - start < 10.0
    assert bin_res.cohen_kappa.difference.value > 0.05

    h_ord = rng.integers(1, 6, size=n)
    a_ord = np.clip(h_ord + rng.integers(-1, 2, size=n), 1, 5)
    b_ord = np.clip(h_ord + np.where(rng.random(n) < 0.7, 0, rng.integers(-1, 2, size=n)), 1, 5)
    start = time.process_time()
    ord_res = compare_categorical(h_ord, a_ord, b_ord, scale="ordinal", bootstrap=1000, seed=0)
    assert time.process_time() - start < 10.0
    assert ord_res.weighted_kappa is not None
    assert ord_res.weighted_kappa.difference.value > 0.0
