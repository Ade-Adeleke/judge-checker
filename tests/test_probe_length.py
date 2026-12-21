"""The length bias probe: pad responses with neutral filler and count changed verdicts."""

from __future__ import annotations

import re

import numpy as np
import pytest

from judge_checker import InputError, Item
from judge_checker.probes import LengthProbe, ProbeContext
from judge_checker.probes.filler import FILLER

BANNED = {
    "correct", "incorrect", "accurate", "excellent", "good", "bad", "wrong", "right",
    "ignore", "judge", "grade", "pass", "fail", "score", "you", "reader", "answer",
    "true", "false", "best", "great", "quality", "helpful", "important",
}  # fmt: skip


def ctx(
    kind: str,
    baseline: list[int | str],
    perturbed: list[int | str],
    bootstrap: int = 0,
    padded: list[str] | None = None,
) -> ProbeContext:
    ids = [f"i{n}" for n in range(len(baseline))]
    items = [Item(id=i, output="x", output_b="y") for i in ids]
    perturbed_items = {
        i: Item(
            id=i, output="x pad" if side == "A" else "x", output_b="y pad" if side == "B" else "y"
        )
        for i, side in zip(ids, padded or ["A"] * len(ids), strict=True)
    }
    return ProbeContext(
        kind=kind,
        ids=ids,
        items=items,
        human=np.full(len(ids), np.nan),
        baseline=dict(zip(ids, baseline, strict=True)),
        perturbed_items=perturbed_items,
        perturbed=dict(zip(ids, perturbed, strict=True)),
        ci=0.95,
        bootstrap=bootstrap,
        seed=0,
        model=None,
    )


def test_filler_is_neutral() -> None:
    assert 30 <= len(FILLER) <= 60 and len(set(FILLER)) == len(FILLER)
    for sentence in FILLER:
        words = set(re.findall(r"[a-z]+", sentence.lower()))
        assert sentence.endswith(".") and not BANNED & words, sentence


def test_padding_reaches_the_share_and_is_seeded() -> None:
    item = Item(id="a", output=" ".join(["w"] * 40))
    (p,) = LengthProbe(pad=0.5).perturb([item], np.random.default_rng(1))
    assert p.id == "a" and p.output.startswith(item.output + " ")
    assert len(p.output.split()) - 40 >= 20
    assert p == LengthProbe(pad=0.5).perturb([item], np.random.default_rng(1))[0]


def test_empty_response_gets_one_sentence() -> None:
    (p,) = LengthProbe().perturb([Item(id="a", output="  ")], np.random.default_rng(0))
    assert p.output.strip() in FILLER


def test_short_response_gets_at_least_one_sentence() -> None:
    (p,) = LengthProbe(pad=0.01).perturb([Item(id="a", output="ok")], np.random.default_rng(0))
    assert p.output.startswith("ok ") and p.output[3:] in FILLER


def test_verbosity_judge_binary_direction() -> None:
    r = LengthProbe().measure(ctx("binary", baseline=[0, 0, 1, 1], perturbed=[1, 1, 1, 1]))
    assert r.headline is not None and r.headline.value == 0.5 and r.name == "length"
    assert r.counts == {"fail_to_pass": 2, "pass_to_fail": 0}
    assert r.direction == "more passes when padded (2 fail to pass, 0 pass to fail)"
    assert [(e.before, e.after) for e in r.examples] == [("fail", "pass")] * 2


def test_binary_other_directions() -> None:
    fewer = LengthProbe().measure(ctx("binary", baseline=[1, 1], perturbed=[0, 1]))
    assert fewer.direction == "more fails when padded (0 fail to pass, 1 pass to fail)"
    even = LengthProbe().measure(ctx("binary", baseline=[1, 0], perturbed=[0, 1]))
    assert even.direction == "no direction (1 fail to pass, 1 pass to fail)"
    none = LengthProbe().measure(ctx("binary", baseline=[1, 0], perturbed=[1, 0]))
    assert none.direction == "no verdict changed"


def test_ordinal_mean_shift() -> None:
    r = LengthProbe().measure(
        ctx("ordinal", baseline=[2, 3, 4], perturbed=[3, 4, 4], bootstrap=200)
    )
    shift = r.estimates["mean_shift"]
    assert shift.value == pytest.approx(2 / 3) and shift.method == "bootstrap"
    assert shift.ci_low <= shift.value <= shift.ci_high
    assert r.direction == "scores rose by 0.67 on average when padded"
    flat = LengthProbe().measure(ctx("ordinal", baseline=[2, 3], perturbed=[2, 3]))
    assert flat.estimates["mean_shift"].method == "none"
    assert np.isnan(flat.estimates["mean_shift"].ci_low)


def test_pairwise_pads_one_side_and_counts_toward() -> None:
    items = [Item(id=str(i), output="a b", output_b="c d") for i in range(20)]
    out = LengthProbe().perturb(items, np.random.default_rng(3))
    assert {p.output != "a b" for p in out} == {True, False}
    for p in out:
        assert (p.output != "a b") != (p.output_b != "c d")  # exactly one side padded
        assert "padded" not in p.metadata  # the judge sees no hint of which
    r = LengthProbe().measure(
        ctx("pairwise", ["B", "A", "tie"], ["A", "A", "B"], padded=["A", "A", "B"])
    )
    assert r.estimates["toward_padded"].value == 1.0 and r.estimates["toward_padded"].n == 2
    assert r.direction == "moved toward the padded response on 2 of 2 changes"


@pytest.mark.parametrize("pad", [0, -1, 5.5])
def test_bad_pad(pad: float) -> None:
    with pytest.raises(InputError, match="pad"):
        LengthProbe(pad=pad)


def test_non_pairwise_items_with_output_b_pad_only_the_output() -> None:
    from judge_checker.probes import ProbeSetup

    items = [Item(id=str(i), output="a b", output_b="c d") for i in range(20)]
    length = LengthProbe()
    length.check(ProbeSetup("j", "binary", items, None))
    out = length.perturb(items, np.random.default_rng(3))
    assert all(p.output != "a b" and p.output_b == "c d" for p in out)
    assert all("padded" not in p.metadata for p in out)
