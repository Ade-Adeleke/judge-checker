from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from judge_checker.cli import app
from judge_checker.errors import InputError
from judge_checker.stats.reliability import check_reliability


def test_two_of_four_and_one_of_two() -> None:
    # Of the six pairs from a, five include a pass and one has two passes.
    card = check_reliability({"a": [0, 1, 1, 0], "b": [1, 0]}, k=2)
    assert card.pass_at_k.value == pytest.approx((5 / 6 + 1) / 2)
    assert card.pass_power_k.value == pytest.approx((1 / 6 + 0) / 2)
    assert card.tasks[0].id == "b"
    assert card.tasks[1].variance == 0.25
    assert card.pass_at_k.ci_low == pytest.approx(5 / 6)
    assert card.pass_power_k.ci_high == pytest.approx(1 / 6)


def test_every_subset() -> None:
    for n in range(1, 8):
        trials = {str(c): [1] * c + [0] * (n - c) for c in range(n + 1)}
        for k in range(1, n + 1):
            for task in check_reliability(trials, k=k, bootstrap=0).tasks:
                groups = list(combinations(trials[task.id], k))
                assert task.pass_at_k == pytest.approx(sum(map(any, groups)) / len(groups))
                assert task.pass_power_k == pytest.approx(sum(map(all, groups)) / len(groups))


def test_seeded_task_bootstrap() -> None:
    data = {"a": [1], "b": [0, 1], "c": [0]}
    card = check_reliability(data, k=1, seed=12, bootstrap=53)
    assert card.pass_at_k == card.pass_power_k
    assert card == check_reliability(dict(reversed(data.items())), k=1, seed=12, bootstrap=53)


@pytest.mark.parametrize("data,k", [({}, 1), ({"a": [1]}, 2), ({"a": [2]}, 1), ({"a": [0]}, 0)])
def test_invalid_trials(data: dict[str, list[int]], k: int) -> None:
    with pytest.raises(InputError):
        check_reliability(data, k=k)


def test_cli(tmp_path: Path) -> None:
    trials = tmp_path / "trials.csv"
    trials.write_text("id,label\na,pass\na,fail\n", encoding="utf-8")
    args = ["reliability", "--trials", str(trials), "--k", "2"]
    result = CliRunner().invoke(app, [*args, "--format", "json,md", "--out", str(tmp_path)])
    assert result.exit_code == 0, result.output
    expected = check_reliability({"a": [1, 0]}, k=2)
    assert (tmp_path / "card.json").read_text() == expected.to_json()
    assert "pass@2" in (tmp_path / "card.md").read_text()
    trials.write_text("id,label\na,pass\na,\n", encoding="utf-8")
    error = CliRunner().invoke(app, args)
    assert error.exit_code == 2
    assert "line 3" in error.output


def test_disabled_bootstrap_preserves_estimates() -> None:
    import json

    card = json.loads(check_reliability({"a": [1, 0]}, k=2, bootstrap=0).to_json())
    assert card["pass_at_k"]["value"] == 1
    assert card["pass_power_k"]["value"] == 0
    assert card["pass_at_k"]["method"] == card["pass_power_k"]["method"] == "none"
    assert card["pass_at_k"]["ci_low"] is None
    assert card["pass_power_k"]["ci_high"] is None


def test_jsonl_with_unequal_trial_counts(tmp_path: Path) -> None:
    trials = tmp_path / "trials.jsonl"
    trials.write_text(
        '{"id":"a","label":false}\n{"id":"b","label":1}\n{"id":"b","label":true}\n',
        encoding="utf-8",
    )
    args = ["reliability", "--trials", str(trials), "--k", "1", "--format", "json"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0
    assert result.output == check_reliability({"a": [0], "b": [1, 1]}, k=1).to_json()


@pytest.mark.parametrize("dtype", [np.uint8, np.int8])
def test_narrow_integer_trials(dtype: type[np.integer]) -> None:
    card = check_reliability({"a": list(np.ones(300, dtype=dtype))}, k=3)
    assert card.tasks[0].successes == 300
    assert card.pass_at_k.value == card.pass_power_k.value == 1


def test_public_api(tmp_path: Path) -> None:
    import judge_checker
    from judge_checker.stats import reliability as module

    assert {"check_reliability", "ReliabilityCard", "load_trials"} <= set(judge_checker.__all__)
    assert {"check_reliability", "ReliabilityCard", "TaskReliability"} <= set(module.__all__)
    trials = tmp_path / "trials.csv"
    trials.write_text("id,label\na,pass\na,fail\n", encoding="utf-8")
    card = judge_checker.check_reliability(judge_checker.load_trials(trials), k=2)
    assert isinstance(card, judge_checker.ReliabilityCard)
    assert card.pass_power_k.value == 0


def test_card_metadata() -> None:
    import json

    from judge_checker import __version__

    card = json.loads(check_reliability({"a": [1]}, k=1).to_json())
    assert card["card_type"] == "reliability"
    assert card["schema_version"] == "1"
    assert card["judge_checker_version"] == __version__
    for score in ("pass_at_k", "pass_power_k"):
        assert card[score]["method"] == "task bootstrap (percentile)"


def test_several_formats_need_out(tmp_path: Path) -> None:
    trials = tmp_path / "trials.csv"
    trials.write_text("id,label\na,pass\n", encoding="utf-8")
    args = ["reliability", "--trials", str(trials), "--k", "1", "--format", "json,md"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2
    assert "several formats need --out DIR; or choose one with --format json|md" in result.output


@pytest.mark.parametrize(
    "name,text", [("blank.csv", ""), ("header.csv", "id,label\n"), ("empty.jsonl", "\n")]
)
def test_empty_trials_file(tmp_path: Path, name: str, text: str) -> None:
    trials = tmp_path / name
    trials.write_text(text, encoding="utf-8")
    result = CliRunner().invoke(app, ["reliability", "--trials", str(trials), "--k", "1"])
    assert result.exit_code == 2
    assert name in result.output and "id,label" in result.output


@pytest.mark.parametrize("count,unit", [(1, "trial"), (2, "trials")])
def test_insufficient_trials(count: int, unit: str) -> None:
    with pytest.raises(InputError) as error:
        check_reliability({"a": [1] * count}, k=3)
    assert str(error.value) == (
        f"task 'a' has {count} {unit}, but pass@3 needs at least 3: lower --k or add trials"
    )


def test_bad_k_reports_value() -> None:
    with pytest.raises(InputError, match="positive integer.*-2"):
        check_reliability({"a": [1]}, k=-2)
