"""estimate(): run a judge on calibration (and test) items and build one judge card."""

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
    LLMJudge,
    VerdictCache,
    correct_pass_rate,
    estimate,
    load_labels,
    validate,
)
from judge_checker.io import load_items

LABELS = "examples/corrected_labels.jsonl"
CAL = "examples/corrected_verdicts.jsonl"
TEST = "examples/corrected_test_verdicts.jsonl"


def answers() -> dict[str, str]:
    out: dict[str, str] = {}
    for path in (CAL, TEST):
        for line in Path(path).read_text().splitlines():
            row = json.loads(line)
            out[row["id"]] = row["judge_label"]
    return out


ANSWERS = answers()


def test_items_file(tmp_path: Path, extra_ids: list[str] | None = None) -> Path:
    ids = [json.loads(line)["id"] for line in Path(TEST).read_text().splitlines()]
    path = tmp_path / "test_items.jsonl"
    with path.open("w") as f:
        for i in [*(extra_ids or []), *ids]:
            f.write(json.dumps({"id": i, "output": f"response {i}", "note": "x"}) + "\n")
    return path


test_items_file.__test__ = False  # type: ignore[attr-defined]


class Replay:
    """A judge that answers like the example verdicts, optionally flipping on run 1."""

    def __init__(self, flip: bool = False) -> None:
        self.id = "replay"
        self.params: dict[str, Any] = {"flip": flip}
        self.fingerprint = "replay-v1"
        self.flip = flip
        self.calls = 0

    def __call__(self, item: Item, *, sample_index: int = 0) -> str:
        self.calls += 1
        label = ANSWERS[item.id]
        if self.flip and sample_index == 1 and item.id.endswith("1"):
            return "fail" if label == "pass" else "pass"
        return label


def test_load_items(tmp_path: Path) -> None:
    jsonl = tmp_path / "a.jsonl"
    jsonl.write_text('{"id": "x", "input": "q", "output": "o", "other": 1}\n', encoding="utf-8")
    csv = tmp_path / "b.csv"
    csv.write_text("id,output,reference\ny,o2,r\n", encoding="utf-8")
    (x,) = load_items(jsonl)
    (y,) = load_items(csv)
    assert (x.id, x.input, x.output) == ("x", "q", "o")
    assert (y.id, y.output, y.reference) == ("y", "o2", "r")
    dup = tmp_path / "d.jsonl"
    dup.write_text('{"id": "x", "output": "o"}\n{"id": "x", "output": "o"}\n', encoding="utf-8")
    with pytest.raises(InputError, match=r"d\.jsonl.*line 2.*duplicate"):
        load_items(dup)
    bad = tmp_path / "e.jsonl"
    bad.write_text('{"id": "x"}\n', encoding="utf-8")
    with pytest.raises(InputError, match=r"e\.jsonl.*line 1.*output"):
        load_items(bad)


def test_estimate_matches_the_file_based_functions(tmp_path: Path) -> None:
    card = estimate(LABELS, Replay(), test_items_file(tmp_path), cache=None)
    assert card.agreement == validate(LABELS, CAL).agreement
    expected = correct_pass_rate(LABELS, CAL, TEST)
    assert card.corrected_pass_rate is not None
    assert card.corrected_pass_rate.corrected == expected.corrected
    assert card.label_budget == expected.labels_needed(0.05)
    assert card.judge_id == "replay"
    assert card.verdicts_file == "live run of replay"
    assert str(tmp_path) not in card.to_json()
    assert "tmp" not in card.verdicts_file


def test_estimate_without_test_skips_correction() -> None:
    card = estimate(LABELS, Replay(), cache=None)
    assert card.corrected_pass_rate is None and card.label_budget is None


def test_runs_add_consistency() -> None:
    card = estimate(LABELS, Replay(flip=True), runs=3, cache=None)
    ids = load_labels(LABELS).ids
    flipped = sum(1 for i in ids if i.endswith("1"))
    assert card.consistency is not None
    assert card.consistency.flip_rate.value == pytest.approx(flipped / len(ids))
    assert card.consistency.runs == 3
    assert card.agreement == validate(LABELS, CAL).agreement  # run 0 only
    assert estimate(LABELS, Replay(), cache=None).consistency is None


def test_binary_only_for_correction(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="binary"):
        estimate(LABELS, Replay(), test_items_file(tmp_path), scale="ordinal", cache=None)


def test_labels_without_outputs_are_an_input_error(tmp_path: Path) -> None:
    long = tmp_path / "long.jsonl"
    long.write_text('{"id": "a", "annotator": "h", "label": "pass"}\n', encoding="utf-8")
    with pytest.raises(InputError, match="output"):
        estimate(long, Replay(), cache=None)


def test_shared_ids_warn(tmp_path: Path) -> None:
    shared = load_labels(LABELS).ids[:5]
    card = estimate(LABELS, Replay(), test_items_file(tmp_path, shared), cache=None)
    assert card.corrected_pass_rate is not None
    assert any("also" in w for w in card.corrected_pass_rate.warnings)


def test_max_calls_is_shared_across_both_runs(tmp_path: Path) -> None:
    judge = Replay()
    n_cal = len(load_labels(LABELS).ids)
    test = test_items_file(tmp_path)
    with VerdictCache(tmp_path / "c.sqlite") as cache:
        with pytest.raises(JudgeError, match="max_calls"):
            estimate(LABELS, judge, test, cache=cache, max_calls=n_cal + 1)
        assert judge.calls == n_cal + 1
        n_test = len(load_items(test))
        estimate(LABELS, judge, test, cache=cache, max_calls=10_000)
    assert judge.calls == n_cal + n_test


def test_flip_rate_gate() -> None:
    card = estimate(LABELS, Replay(flip=True), runs=2, cache=None, fail_over_flip_rate=0.01)
    (gate,) = card.gates
    assert gate.name == "flip_rate <= 0.01" and not gate.passed
    assert not card.gates_passed
    ok = estimate(LABELS, Replay(), runs=2, cache=None, fail_over_flip_rate=0.01)
    assert ok.gates_passed
    with pytest.raises(InputError, match="runs"):
        estimate(LABELS, Replay(), cache=None, fail_over_flip_rate=0.1)


def test_out_verdicts_writes_files(tmp_path: Path) -> None:
    out = tmp_path / "v"
    estimate(LABELS, Replay(), test_items_file(tmp_path), cache=None, out_verdicts=out)
    cal, test = out / "calibration_verdicts.jsonl", out / "test_verdicts.jsonl"
    assert validate(LABELS, cal).agreement == validate(LABELS, CAL).agreement
    assert (
        correct_pass_rate(LABELS, cal, test).corrected
        == correct_pass_rate(LABELS, CAL, TEST).corrected
    )


def test_judge_settings_recorded() -> None:
    def fake(**kwargs: Any) -> Any:
        item_id = kwargs["messages"][0]["content"].split()[-1]
        return {"choices": [{"message": {"content": ANSWERS.get(item_id, "pass")}}]}

    judge = LLMJudge(id="llm", model="fake", prompt="Judge {{output}}", seed=3, completion=fake)
    card = estimate(LABELS, judge, cache=None)
    assert card.judge_settings == {"model": "fake", "temperature": 0.0, "seed": 3}
    assert estimate(LABELS, CallableJudge(lambda i: 1, id="c"), cache=None).judge_settings is None


def test_stop_in_the_test_run_reports_the_whole_cap(tmp_path: Path) -> None:
    # Issue #15: the test run gets only the calls left over, but the message must name the
    # cap the user set and count the calls from both runs.
    n_cal = len(load_labels(LABELS).ids)
    test = test_items_file(tmp_path)
    cap = n_cal + 1
    with pytest.raises(JudgeError) as no_cache:
        estimate(LABELS, Replay(), test, cache=None, max_calls=cap)
    assert f"stopped after {cap} judge calls (max_calls={cap})" in str(no_cache.value)
    with VerdictCache(tmp_path / "c.sqlite") as cache, pytest.raises(JudgeError) as cached:
        estimate(LABELS, Replay(), test, cache=cache, max_calls=cap)
    assert f"stopped after {cap} judge calls (max_calls={cap})" in str(cached.value)
    assert f"{cap} verdicts so far are saved" in str(cached.value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bootstrap": 50},
        {"seed": -1},
        {"annotator": "nope"},
        {"combine": "bogus"},
        {"min_labels": 0},
        {"fail_under_kappa": 2.0},
        {"max_calls": -1},
    ],
)
def test_bad_arguments_before_any_call(kwargs: dict[str, Any]) -> None:
    # A typo in one of these used to be found by validate() only after the judge
    # had scored (and, with a paid model, been paid for) every item.
    judge = Replay()
    with pytest.raises(InputError):
        estimate(LABELS, judge, cache=None, **kwargs)  # type: ignore[arg-type]
    assert judge.calls == 0


def test_bad_min_youden_before_any_call(tmp_path: Path) -> None:
    judge = Replay()
    with pytest.raises(InputError, match="min_youden"):
        estimate(LABELS, judge, test_items_file(tmp_path), cache=None, min_youden=1.5)
    assert judge.calls == 0
