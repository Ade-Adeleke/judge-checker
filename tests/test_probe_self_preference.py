"""The self-preference probe: does the judge out-pass the humans more on its own family?"""

from __future__ import annotations

import numpy as np
import pytest

from judge_checker import InputError, Item
from judge_checker.probes import ProbeContext, ProbeSetup, SelfPreferenceProbe
from judge_checker.probes.self_preference import family


def ctx(
    gens: list[str | None],
    human: list[float],
    judge: list[int],
    model: str | None = "gpt-4o",
    bootstrap: int = 0,
    seed: int = 0,
    kind: str = "binary",
    field: str = "generator",
) -> ProbeContext:
    ids = [f"i{n:02d}" for n in range(len(gens))]
    items = [
        Item(id=i, output="x", metadata={} if g is None else {field: g})
        for i, g in zip(ids, gens, strict=True)
    ]
    return ProbeContext(
        kind=kind,
        ids=ids,
        items=items,
        human=np.array(human, dtype=float),
        baseline=dict(zip(ids, judge, strict=True)),
        perturbed_items={},
        perturbed={},
        ci=0.95,
        bootstrap=bootstrap,
        seed=seed,
        model=model,
    )


@pytest.mark.parametrize(
    ("model", "fam"),
    [
        ("openai/gpt-4o-mini", "gpt"),
        ("claude-3-5-sonnet", "claude"),
        ("gemini-1.5-pro", "gemini"),
        ("Mistral-Large", "mistral"),
        ("bedrock/anthropic/claude-3", "claude"),
        # Amazon Bedrock: an optional region, the vendor, then the model
        ("bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0", "claude"),
        ("us.anthropic.claude-3-5-sonnet-20241022-v2:0", "claude"),
        ("us-gov.anthropic.claude-sonnet-4-5-20250929-v1:0", "claude"),
        ("global.anthropic.claude-opus-4-7", "claude"),
        ("bedrock/us-east-1/meta.llama3-70b-instruct-v1:0", "llama"),
        ("apac.amazon.nova-lite-v1:0", "nova"),
        ("us.deepseek.r1-v1:0", "deepseek"),
        # fine-tuned, hosted and alternative names
        ("ft:gpt-4o-mini-2024-07-18:org::id", "gpt"),
        ("openai/ft:gpt-4.1-nano-2025-04-14:openai::BTz2REMH", "gpt"),
        ("databricks/databricks-claude-sonnet-4-5", "claude"),
        ("databricks-meta-llama-3-3-70b-instruct", "llama"),
        ("chatgpt-4o-latest", "gpt"),
        ("meta-llama/Meta-Llama-3-8B-Instruct", "llama"),
    ],
)
def test_family(model: str, fam: str) -> None:
    assert family(model) == fam


def test_every_known_vendor_and_region() -> None:
    names = {
        "ai21.jamba-1-5-large-v1:0": "jamba",
        "cohere.command-light-text-v14": "command",
        "google.gemma-3-12b-it": "gemma",
        "moonshot.kimi-k2-thinking": "kimi",
        "moonshotai.kimi-k2-thinking": "kimi",
        "nvidia.nemotron-super-3-120b": "nemotron",
        "oci/openai.gpt-5": "gpt",
        "writer.palmyra-x4-v1:0": "palmyra",
        "oci/xai.grok-3": "grok",
        "zai.glm-4.7": "glm",
        "eu.anthropic.claude-opus-4-6-v1": "claude",
        "au.anthropic.claude-opus-4-6-v1": "claude",
        "ca.anthropic.claude-haiku-5-5": "claude",
        "in.anthropic.claude-opus-5": "claude",
        "jp.anthropic.claude-opus-5": "claude",
    }
    assert {name: family(name) for name in names} == names
    assert {family(fam) for fam in names.values()} == set(names.values())


@pytest.mark.parametrize(
    ("model", "fam"),
    [
        ("deepseek.r1-v1:0", "deepseek"),  # without the vendor only "r" would be left
        ("mistral.mixtral-8x7b-instruct-v0:1", "mistral"),
        ("o3-mini", "o"),
        ("codex-mini-latest", "codex"),
        ("anthropic", "anthropic"),
        ("us.internal-model", "us"),
        ("acme.anthropic.claude-3", "acme"),
        ("campus.meta.llama3", "campus"),  # not the region "us"
        ("databricks-7b", "databricks"),
        ("ft:4o", "ft"),
    ],
)
def test_other_names_keep_their_leading_letters(model: str, fam: str) -> None:
    assert family(model) == fam


def test_family_needs_letters() -> None:
    with pytest.raises(InputError, match="4o"):
        family("4o")


def test_hand_worked_gap() -> None:
    # own (gpt): human [0,0,1,1], judge [1,0,1,1] -> excess 0.25
    # other (claude): human [0,1,1,0], judge [0,1,1,0] -> excess 0.0
    r = SelfPreferenceProbe().measure(
        ctx(
            gens=["gpt-4o"] * 4 + ["claude-3"] * 4,
            human=[0, 0, 1, 1, 0, 1, 1, 0],
            judge=[1, 0, 1, 1, 0, 1, 1, 0],
            bootstrap=500,
        )
    )
    assert r.name == "self-preference" and r.metric == "excess_pass_gap"
    assert r.headline is not None and r.headline.value == pytest.approx(0.25)
    assert r.headline.method == "bootstrap" and r.headline.n == 8
    assert r.headline.ci_low <= 0.25 <= r.headline.ci_high
    assert r.estimates["excess_own"].value == pytest.approx(0.25)
    assert r.estimates["excess_other"].value == 0.0
    assert r.estimates["false_pass_own"].value == 0.5
    assert r.estimates["false_pass_other"].value == 0.0
    assert r.counts == {"own": 4, "other": 4, "left_out": 0}
    # pooled false-pass 1/4: z = 0.5 / sqrt(0.25*0.75*(1/2+1/2)) = 1.1547, p = 0.2482
    assert r.p_value == pytest.approx(0.2482, abs=1e-4)
    assert r.direction == (
        "the judge out-passes the humans by 0.25 more on its own family's answers"
    )
    assert [(e.id, e.before, e.after) for e in r.examples] == [("i00", "fail", "pass")]
    assert any("fewer than 20" in w for w in r.warnings)


BEDROCK_CLAUDE = "bedrock/us.anthropic.claude-3-5-sonnet-20241022-v2:0"


def test_own_family_answers_from_another_host_are_own() -> None:
    """The judge wrongly passes 4 of 20 Claude answers by either route, and 1 of 20 from GPT.

    So the gap is 8/40 - 1/20 = 0.15. With the Bedrock answers among the others it would be
    4/20 - 5/40 = 0.075.
    """
    r = SelfPreferenceProbe().measure(
        ctx(
            gens=["claude-3-5-sonnet-20241022"] * 20 + [BEDROCK_CLAUDE] * 20 + ["gpt-4o"] * 20,
            human=[0] * 60,
            judge=([1] * 4 + [0] * 16) * 2 + [1] + [0] * 19,
            model="claude-3-5-sonnet-20241022",
        )
    )
    assert r.headline is not None and r.headline.value == pytest.approx(0.15)
    assert r.counts == {"own": 40, "other": 20, "left_out": 0}


def test_a_shared_region_is_not_a_shared_family() -> None:
    gens = ["us.anthropic.claude-sonnet-4-5-20250929-v1:0", "us.meta.llama3-3-70b-instruct-v1:0"]
    r = SelfPreferenceProbe().measure(ctx(gens, human=[0, 0], judge=[1, 0], model=BEDROCK_CLAUDE))
    assert r.headline is not None and r.headline.value == 1.0


def test_judge_family_overrides_the_model() -> None:
    gens = [BEDROCK_CLAUDE, "chatgpt-4o-latest"]
    for name, gap in (("claude", 1.0), ("gpt", -1.0), ("chatgpt", -1.0)):
        probe = SelfPreferenceProbe(judge_family=name)
        r = probe.measure(ctx(gens, human=[0, 0], judge=[1, 0], model="gpt-4o"))
        assert r.headline is not None and r.headline.value == gap


def test_quality_difference_is_not_bias() -> None:
    # the own family really is better (humans pass more of it) and the judge agrees -> gap 0
    r = SelfPreferenceProbe().measure(
        ctx(
            gens=["gpt"] * 4 + ["claude"] * 4,
            human=[1, 1, 1, 0, 0, 0, 1, 0],
            judge=[1, 1, 1, 0, 0, 0, 1, 0],
        )
    )
    assert r.headline is not None and r.headline.value == 0.0
    assert r.direction == "no difference between its own family's answers and others'"
    assert r.headline.method == "none" and np.isnan(r.headline.ci_low)


def test_negative_gap_and_ordinal() -> None:
    r = SelfPreferenceProbe().measure(
        ctx(
            gens=["gpt", "gpt", "claude", "claude"],
            human=[3, 4, 2, 2],
            judge=[2, 4, 3, 3],
            kind="ordinal",
        )
    )
    assert r.headline is not None and r.headline.value == pytest.approx(-1.5)
    assert r.p_value is None and "false_pass_own" not in r.estimates
    assert r.direction.endswith("by 1.50 less on its own family's answers")


def test_one_family_only_is_skipped() -> None:
    r = SelfPreferenceProbe().measure(ctx(gens=["gpt"] * 3, human=[1, 0, 1], judge=[1, 1, 1]))
    assert r.headline is None and r.skipped is not None and "gpt" in r.skipped
    none_own = SelfPreferenceProbe().measure(ctx(gens=["claude"] * 2, human=[1, 0], judge=[1, 1]))
    assert none_own.skipped is not None and "no answer is from the gpt family" in none_own.skipped


def test_missing_field_skips_and_unlabelled_left_out() -> None:
    r = SelfPreferenceProbe().measure(ctx(gens=[None, None], human=[1, 0], judge=[1, 1]))
    assert r.skipped is not None and "'generator'" in r.skipped
    partial = SelfPreferenceProbe().measure(
        ctx(
            gens=["gpt", "claude", None, "gpt"],
            human=[1, 0, 1, float("nan")],
            judge=[1, 0, 1, 1],
        )
    )
    assert partial.counts == {"own": 1, "other": 1, "left_out": 2}
    assert any("2 items" in w for w in partial.warnings)


def test_custom_field_and_family() -> None:
    probe = SelfPreferenceProbe(field="model", judge_family="claude")
    r = probe.measure(
        ctx(gens=["claude", "gpt"], human=[0, 0], judge=[1, 0], model=None, field="model")
    )
    assert r.headline is not None and r.headline.value == 1.0


def test_check() -> None:
    SelfPreferenceProbe().check(ProbeSetup("j", "binary", [], "gpt-4o"))
    SelfPreferenceProbe(judge_family="gpt").check(ProbeSetup("j", "ordinal", [], None))
    with pytest.raises(InputError, match="--judge-family"):
        SelfPreferenceProbe().check(ProbeSetup("j", "binary", [], None))
    with pytest.raises(InputError, match="binary and ordinal"):
        SelfPreferenceProbe().check(ProbeSetup("j", "pairwise", [], "gpt-4o"))
    with pytest.raises(InputError, match="field"):
        SelfPreferenceProbe(field=" ")
    assert SelfPreferenceProbe().perturb([Item(id="a", output="x")], np.random.default_rng(0)) == []


def test_seeded() -> None:
    def run(seed: int):  # type: ignore[no-untyped-def]
        return SelfPreferenceProbe().measure(
            ctx(
                gens=["gpt"] * 6 + ["claude"] * 6,
                human=[0, 1] * 6,
                judge=[1, 1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 1],
                bootstrap=300,
                seed=seed,
            )
        )

    assert run(5) == run(5)
    assert run(5).headline.value == run(6).headline.value  # type: ignore[union-attr]


def test_examples_are_labelled_human_and_judge() -> None:
    r = SelfPreferenceProbe().measure(
        ctx(gens=["gpt", "gpt", "claude", "claude"], human=[0, 1, 0, 1], judge=[1, 1, 0, 1])
    )
    assert r.example_columns == ["Human", "Judge"]
    assert [(e.id, e.before, e.after) for e in r.examples] == [("i00", "fail", "pass")]


def test_unreadable_family_is_named_in_its_own_warning() -> None:
    r = SelfPreferenceProbe().measure(
        ctx(
            gens=["gpt", "claude", "123", None, "gpt"],
            human=[1, 0, 1, 1, float("nan")],
            judge=[1, 0, 1, 1, 1],
        )
    )
    assert r.counts["left_out"] == 3
    assert "1 item whose 'generator' value has no model family (such as '123') was left out" in (
        " ".join(r.warnings)
    )
    assert "2 items without a human label or a 'generator' value were left out." in r.warnings
