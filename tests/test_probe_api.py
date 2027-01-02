"""probe(): run bias probes through the cache and call cap, into the judge card."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from judge_checker import (
    CallableJudge,
    InputError,
    Item,
    JudgeError,
    LengthProbe,
    VerdictCache,
    probe,
)

BINARY = "examples/corrected_labels.jsonl"
PAIRWISE = "examples/pairwise_labels.jsonl"
N_BINARY = len(Path(BINARY).read_text().splitlines())


def verbose_judge(calls: list[str] | None = None, key: str = "v1") -> CallableJudge:
    """Passes a response only when it is longer than three words."""

    def fn(item: Item) -> str:
        if calls is not None:
            calls.append(item.id)
        return "pass" if len(item.output.split()) > 3 else "fail"

    return CallableJudge(fn, id="verbose", cache_key=key)


def test_position_on_an_always_a_judge() -> None:
    judge = CallableJudge(lambda item: "A", id="always-a", kind="pairwise")
    card = probe(PAIRWISE, judge, probes=["position"], cache=None)
    assert card.probes is not None
    (r,) = card.probes
    assert r.name == "position" and r.headline is not None and r.headline.value == 1.0
    assert r.direction.startswith("favours the first response (A)")
    assert card.verdicts_file == "live run of always-a"


def test_length_on_a_verbose_judge() -> None:
    card = probe(BINARY, verbose_judge(), probes=["length"], cache=None)
    (r,) = card.probes or []
    assert r.counts == {"fail_to_pass": N_BINARY, "pass_to_fail": 0}
    assert r.direction.startswith("more passes when padded")
    assert card.agreement.percent_agreement.n == N_BINARY


def test_default_probes_follow_kind_and_columns(tmp_path: Path) -> None:
    card = probe(BINARY, verbose_judge(), cache=None)
    assert [r.name for r in card.probes or []] == ["length"]
    labels = tmp_path / "labels.jsonl"
    with labels.open("w") as f:
        for n, line in enumerate(Path(BINARY).read_text().splitlines()):
            row = json.loads(line)
            row["generator"] = "gpt-4o" if n % 2 else "claude-3"
            f.write(json.dumps(row) + "\n")
    card = probe(labels, verbose_judge(), judge_family="gpt", cache=None)
    assert [r.name for r in card.probes or []] == ["length", "self-preference"]
    assert card.probes is not None and card.probes[1].headline is not None
    pairwise = probe(PAIRWISE, CallableJudge(lambda i: "A", id="a", kind="pairwise"), cache=None)
    assert [r.name for r in pairwise.probes or []] == ["position", "length"]


@pytest.mark.parametrize(
    ("probes", "match"),
    [
        (["nope"], "unknown probe 'nope'"),
        (["length", "length"], "twice"),
        (["position"], "pairwise"),
        ([], "at least one"),
        ([object()], "Probe"),
        (["self-preference"], "--judge-family"),
    ],
)
def test_errors_before_any_call(probes: list[Any], match: str) -> None:
    calls: list[str] = []
    with pytest.raises(InputError, match=match):
        probe(BINARY, verbose_judge(calls), probes=probes, cache=None)
    assert calls == []


def test_bad_options_before_any_call() -> None:
    calls: list[str] = []
    for kwargs in ({"pad": 0}, {"fail_over_bias": -0.1}, {"ci": 2}, {"runs": 0}):
        with pytest.raises(InputError):
            probe(BINARY, verbose_judge(calls), cache=None, **kwargs)  # type: ignore[arg-type]
    assert calls == []


def test_stop_and_resume(tmp_path: Path) -> None:
    calls: list[str] = []
    cap = N_BINARY + 5
    with VerdictCache(tmp_path / "c.sqlite") as cache:
        with pytest.raises(JudgeError) as stopped:
            probe(BINARY, verbose_judge(calls), probes=["length"], cache=cache, max_calls=cap)
        message = str(stopped.value)
        assert f"stopped after {cap} judge calls (max_calls={cap})" in message
        assert f"{cap} verdicts so far are saved" in message
        assert len(calls) == cap
        calls.clear()
        card = probe(BINARY, verbose_judge(calls), probes=["length"], cache=cache, max_calls=10_000)
    assert len(calls) == N_BINARY - 5 and card.probes is not None


def test_on_plan_called_before_calls() -> None:
    events: list[tuple[Any, ...]] = []

    def fn(item: Item) -> str:
        events.append(("call",))
        return "pass"

    judge = CallableJudge(fn, id="j")
    probe(
        BINARY,
        judge,
        probes=["length"],
        cache=None,
        on_plan=lambda what, total, cached: events.append(("plan", what, total, cached)),
    )
    assert events[:2] == [
        ("plan", "labelled items", N_BINARY, 0),
        ("plan", "length probe", N_BINARY, 0),
    ]
    assert events[2] == ("call",)


def test_deterministic_and_custom_probe_object() -> None:
    a = probe(BINARY, verbose_judge(), probes=[LengthProbe(pad=1.0)], cache=None, seed=4)
    b = probe(BINARY, verbose_judge(), probes=[LengthProbe(pad=1.0)], cache=None, seed=4)
    assert a.to_json() == b.to_json()


def test_fail_over_bias_gate() -> None:
    card = probe(BINARY, verbose_judge(), probes=["length"], cache=None, fail_over_bias=0.1)
    assert [g.name for g in card.gates] == ["length |flip_rate| <= 0.1"]
    assert not card.gates_passed


def test_runs_add_the_noise_floor() -> None:
    card = probe(BINARY, verbose_judge(), probes=["length"], runs=2, cache=None)
    assert card.consistency is not None
    assert "Noise floor" in card.to_markdown()


def test_default_probes_leave_out_self_preference_on_pairwise(tmp_path: Path) -> None:
    labels = tmp_path / "pairwise.jsonl"
    with labels.open("w") as f:
        for n, line in enumerate(Path(PAIRWISE).read_text().splitlines()):
            row = json.loads(line)
            row["generator"] = "gpt-4o" if n % 2 else "claude-3"
            f.write(json.dumps(row) + "\n")
    judge = CallableJudge(lambda i: "A", id="a", kind="pairwise")
    card = probe(labels, judge, judge_family="gpt", cache=None)
    assert [r.name for r in card.probes or []] == ["position", "length"]


def test_unreadable_verdict_on_a_perturbed_item_names_the_probe() -> None:
    judge = CallableJudge(
        lambda item: "fail" if len(item.output.split()) <= 3 else "garbage", id="g"
    )
    with pytest.raises(JudgeError, match=r"^length probe \(on a perturbed copy\): .*item-001"):
        probe(BINARY, judge, probes=["length"], cache=None)


def longer_judge(calls: list[str] | None = None) -> CallableJudge:
    """Prefers the longer response: sensitive to which side the length probe pads."""

    def fn(item: Item) -> str:
        if calls is not None:
            calls.append(item.id)
        a, b = len(item.output.split()), len((item.output_b or "").split())
        return "A" if a > b else "B" if b > a else "tie"

    return CallableJudge(fn, id="longer", kind="pairwise")


def test_a_probe_perturbs_the_same_alone_or_with_others() -> None:
    with VerdictCache(":memory:") as cache:
        together = probe(PAIRWISE, longer_judge(), probes=["position", "length"], cache=cache)
        calls: list[str] = []
        alone = probe(PAIRWISE, longer_judge(calls), probes=["length"], cache=cache)
        assert (together.probes or [])[1] == (alone.probes or [])[0]
        assert calls == []  # every length verdict came from the cache


def test_negative_seed_before_any_call() -> None:
    calls: list[str] = []
    with pytest.raises(InputError, match=r"seed=-1 is not valid; use a whole number of 0"):
        probe(BINARY, verbose_judge(calls), seed=-1, cache=None)
    assert calls == []


@pytest.mark.parametrize("field", ["", "  "])
def test_empty_generator_field_even_with_default_probes(field: str) -> None:
    calls: list[str] = []
    with pytest.raises(InputError, match="generator_field=.* must name the column"):
        probe(BINARY, verbose_judge(calls), generator_field=field, cache=None)
    assert calls == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bootstrap": 50},
        {"annotator": "nope"},
        {"combine": "bogus"},
        {"min_labels": 0},
        {"fail_under_kappa": 2.0},
        {"max_calls": -1},
        {"fail_over_bias": float("nan")},
        {"fail_over_bias": float("inf")},
    ],
)
def test_bad_arguments_before_any_call(kwargs: dict[str, Any]) -> None:
    calls: list[str] = []
    with pytest.raises(InputError):
        probe(BINARY, verbose_judge(calls), probes=["length"], cache=None, **kwargs)  # type: ignore[arg-type]
    assert calls == []
