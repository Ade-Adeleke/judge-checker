from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from judge_checker.cli import app
from judge_checker.errors import InputError
from judge_checker.stats.reliability import reliability


def test_two_of_four_and_one_of_two() -> None:
    # Of the six pairs from a, five include a pass and one has two passes.
    card = reliability({"a": [0, 1, 1, 0], "b": [1, 0]}, k=2)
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
            for task in reliability(trials, k=k, bootstrap=0).tasks:
                groups = list(combinations(trials[task.id], k))
                assert task.pass_at_k == pytest.approx(sum(map(any, groups)) / len(groups))
                assert task.pass_power_k == pytest.approx(sum(map(all, groups)) / len(groups))


def test_seeded_task_bootstrap() -> None:
    data = {"a": [1], "b": [0, 1], "c": [0]}
    card = reliability(data, k=1, seed=12, bootstrap=53)
    assert card.pass_at_k == card.pass_power_k
    assert card == reliability(dict(reversed(data.items())), k=1, seed=12, bootstrap=53)


@pytest.mark.parametrize("data,k", [({}, 1), ({"a": [1]}, 2), ({"a": [2]}, 1), ({"a": [0]}, 0)])
def test_invalid_trials(data: dict[str, list[int]], k: int) -> None:
    with pytest.raises(InputError):
        reliability(data, k=k)


def test_cli(tmp_path: Path) -> None:
    trials = tmp_path / "trials.csv"
    trials.write_text("id,label\na,pass\na,fail\n", encoding="utf-8")
    args = ["reliability", "--trials", str(trials), "--k", "2"]
    result = CliRunner().invoke(app, [*args, "--format", "json,md", "--out", str(tmp_path)])
    assert result.exit_code == 0, result.output
    expected = reliability({"a": [1, 0]}, k=2)
    assert (tmp_path / "card.json").read_text() == expected.to_json()
    assert "pass@2" in (tmp_path / "card.md").read_text()
    trials.write_text("id,label\na,pass\na,\n", encoding="utf-8")
    error = CliRunner().invoke(app, args)
    assert error.exit_code == 2
    assert "line 3" in error.output


def test_disabled_bootstrap_preserves_estimates() -> None:
    import json

    card = json.loads(reliability({"a": [1, 0]}, k=2, bootstrap=0).to_json())
    assert card["pass_at_k"]["value"] == 1
    assert card["pass_power_k"]["value"] == 0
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
    assert result.output == reliability({"a": [0], "b": [1, 1]}, k=1).to_json()


@pytest.mark.parametrize("dtype", [np.uint8, np.int8])
def test_narrow_integer_trials(dtype: type[np.integer]) -> None:
    card = reliability({"a": list(np.ones(300, dtype=dtype))}, k=3)
    assert card.tasks[0].successes == 300
    assert card.pass_at_k.value == card.pass_power_k.value == 1
