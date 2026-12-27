"""The estimate command and validate --judge, with a fake model (no network, no key)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from judge_checker.cli import app
from judge_checker.errors import InputError
from judge_checker.judges import llm
from judge_checker.judges.cache import VerdictCache

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
LABELS = str(EXAMPLES / "corrected_labels.jsonl")
runner = CliRunner()


def _answers() -> dict[str, str]:
    """Map each response text the judge will see to the example verdict for it."""
    by_id: dict[str, str] = {}
    for name in ("corrected_verdicts.jsonl", "corrected_test_verdicts.jsonl"):
        for line in (EXAMPLES / name).read_text().splitlines():
            row = json.loads(line)
            by_id[row["id"]] = row["judge_label"]
    out = {}
    for line in Path(LABELS).read_text().splitlines():
        row = json.loads(line)
        out[row["output"]] = by_id[row["id"]]
    for item_id, label in by_id.items():
        out[f"response {item_id}"] = label
    return out


ANSWERS = _answers()


class Fake:
    def __init__(self, flip_on_run_1: bool = False, error: str | None = None) -> None:
        self.calls = 0
        self.flip = flip_on_run_1
        self.error = error

    def __call__(self, **kwargs: Any) -> Any:
        self.calls += 1
        if self.error:
            raise RuntimeError(self.error)
        text = kwargs["messages"][0]["content"].removeprefix("Response: ").split("\n")[0]
        label = ANSWERS[text]
        if self.flip and kwargs.get("seed") == 1 and text.endswith("1."):
            label = "fail" if label == "pass" else "pass"
        return {"choices": [{"message": {"content": f"Verdict: {label}"}}]}


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Fake:
    monkeypatch.setenv("JUDGE_CHECKER_CACHE_DIR", str(tmp_path / "cache"))
    the_fake = Fake()
    monkeypatch.setattr(llm, "_default_completion", lambda: the_fake)
    return the_fake


def judge_yaml(tmp_path: Path, extra: str = "", name: str = "judge.yaml") -> str:
    path = tmp_path / name
    path.write_text(
        "id: fake-judge\nmodel: fake-model\nseed: 0\n"
        'prompt: "Response: {{output}}\\nReply pass or fail."\n' + extra,
        encoding="utf-8",
    )
    return str(path)


def test_items(tmp_path: Path) -> str:
    path = tmp_path / "test_items.jsonl"
    with path.open("w") as f:
        for line in (EXAMPLES / "corrected_test_verdicts.jsonl").read_text().splitlines():
            item_id = json.loads(line)["id"]
            f.write(json.dumps({"id": item_id, "output": f"response {item_id}"}) + "\n")
    return str(path)


test_items.__test__ = False  # type: ignore[attr-defined]


def estimate(tmp_path: Path, *args: str):  # type: ignore[no-untyped-def]
    return runner.invoke(
        app,
        ["estimate", "--labels", LABELS, "--judge", judge_yaml(tmp_path), *args],
    )


def test_estimate_writes_card_with_both_sections(tmp_path: Path, fake: Fake) -> None:
    out = tmp_path / "out"
    result = estimate(
        tmp_path, "--test", test_items(tmp_path), "--out", str(out), "--format", "json,md"
    )
    assert result.exit_code == 0, result.output
    card = json.loads((out / "card.json").read_text())
    assert "corrected_pass_rate" in card and "label_budget" in card
    assert "consistency" not in card
    assert card["judge_settings"] == {"model": "fake-model", "temperature": 0.0, "seed": 0}
    assert "300 verdicts needed, 0 cached, 300 to fetch" in result.stderr
    assert "## Corrected pass rate" in (out / "card.md").read_text()
    assert fake.calls == 2300


def test_target_half_width_reaches_the_card(tmp_path: Path, fake: Fake) -> None:
    result = estimate(
        tmp_path, "--test", test_items(tmp_path), "--format", "json", "--target-half-width", "0.08"
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["label_budget"]["target_half_width"] == 0.08


def test_runs_adds_consistency_and_flip_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake: Fake
) -> None:
    fake.flip = True
    result = estimate(tmp_path, "--runs", "3", "--fail-over-flip-rate", "0.0", "--format", "json")
    assert result.exit_code == 1, result.output
    assert "Gate failed: flip_rate" in result.stderr
    assert json.loads(result.stdout)["consistency"]["runs"] == 3


def test_max_calls_exit_2_with_advice(tmp_path: Path, fake: Fake) -> None:
    result = estimate(tmp_path, "--max-calls", "5")
    assert result.exit_code == 2
    assert "max_calls" in result.stderr and "continues" in result.stderr
    assert fake.calls == 5
    again = estimate(tmp_path, "--max-calls", "100000")
    assert again.exit_code == 0, again.output
    assert fake.calls == 300
    assert ", 5 cached," in again.stderr


def test_estimate_closes_custom_cache_when_planning_fails(
    tmp_path: Path, fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[VerdictCache] = []

    def fail_plan(*args: object, cache: VerdictCache, **kwargs: object) -> None:
        opened.append(cache)
        raise ValueError("planning failed")

    monkeypatch.setattr("judge_checker.cli.plan_calls", fail_plan)
    result = estimate(tmp_path, "--cache-dir", str(tmp_path / "mine"))
    assert result.exit_code == 2
    assert "planning failed" in result.stderr
    assert len(opened) == 1
    with pytest.raises(InputError, match="closed"):
        opened[0].get("missing")


def test_no_cache_and_cache_dir(tmp_path: Path, fake: Fake) -> None:
    assert estimate(tmp_path, "--no-cache").exit_code == 0
    assert estimate(tmp_path, "--no-cache").exit_code == 0
    assert fake.calls == 600
    assert not (tmp_path / "cache").exists()
    folder = tmp_path / "mine"
    assert estimate(tmp_path, "--cache-dir", str(folder)).exit_code == 0
    assert (folder / "verdicts.sqlite").exists()
    both = estimate(tmp_path, "--no-cache", "--cache-dir", str(folder))
    assert both.exit_code == 2 and "--no-cache" in both.stderr


def test_validate_with_judge(tmp_path: Path, fake: Fake) -> None:
    yaml_path = judge_yaml(tmp_path)
    ok = runner.invoke(
        app, ["validate", "--labels", LABELS, "--judge", yaml_path, "--format", "json"]
    )
    assert ok.exit_code == 0, ok.output
    card = json.loads(ok.stdout)
    assert "corrected_pass_rate" not in card and card["judge_id"] == "fake-judge"
    verdicts = str(EXAMPLES / "corrected_verdicts.jsonl")
    both = runner.invoke(
        app, ["validate", "--labels", LABELS, "--judge", yaml_path, "--verdicts", verdicts]
    )
    assert both.exit_code == 2 and "not both" in both.stderr
    neither = runner.invoke(app, ["validate", "--labels", LABELS])
    assert neither.exit_code == 2 and "--verdicts" in neither.stderr


def test_validate_runs_needs_judge(tmp_path: Path, fake: Fake) -> None:
    verdicts = str(EXAMPLES / "corrected_verdicts.jsonl")
    result = runner.invoke(
        app, ["validate", "--labels", LABELS, "--verdicts", verdicts, "--runs", "3"]
    )
    assert result.exit_code == 2 and "--judge" in result.stderr


@pytest.mark.parametrize(
    "case",
    ["unknown-key", "missing-test", "ordinal", "runs-zero"],
)
def test_errors_are_exit_2_without_traceback(tmp_path: Path, fake: Fake, case: str) -> None:
    if case == "unknown-key":
        args = ["estimate", "--labels", LABELS, "--judge", judge_yaml(tmp_path, "colour: red\n")]
    elif case == "missing-test":
        args = [
            "estimate",
            "--labels",
            LABELS,
            "--judge",
            judge_yaml(tmp_path),
            "--test",
            "nope.jsonl",
        ]
    elif case == "ordinal":
        args = [
            "estimate", "--labels", LABELS, "--judge", judge_yaml(tmp_path),
            "--test", test_items(tmp_path), "--scale", "ordinal",
        ]  # fmt: skip
    else:
        args = ["estimate", "--labels", LABELS, "--judge", judge_yaml(tmp_path), "--runs", "0"]
    result = runner.invoke(app, args)
    assert result.exit_code == 2, result.output
    assert "Traceback" not in result.output
    assert result.stderr.startswith("Error:")


def test_api_key_never_printed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake: Fake) -> None:
    monkeypatch.setenv("JC_FAKE_KEY", "sk-very-secret")
    fake.error = "auth failed for sk-very-secret"
    keyed = judge_yaml(tmp_path, "api_key_env: JC_FAKE_KEY\n", name="keyed.yaml")
    result = runner.invoke(app, ["estimate", "--labels", LABELS, "--judge", keyed])
    assert result.exit_code == 2
    assert "auth failed" in result.stderr
    assert "sk-very-secret" not in result.output
    assert "sk-very-secret" not in result.stderr


def test_key_like_variables_are_scrubbed_without_api_key_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake: Fake
) -> None:
    monkeypatch.setenv("SOMEPROVIDER_API_KEY", "abc-provider-secret-42")
    fake.error = "denied: abc-provider-secret-42"
    result = estimate(tmp_path)
    assert result.exit_code == 2
    assert "denied" in result.stderr
    assert "abc-provider-secret-42" not in result.output


def test_scale_mismatch_with_the_judge_kind_exits_2_before_any_call(
    tmp_path: Path, fake: Fake
) -> None:
    ordinal = judge_yaml(tmp_path, "kind: ordinal\nlevels: [1, 5]\n", name="ordinal.yaml")
    for command in ("validate", "estimate"):
        result = runner.invoke(
            app, [command, "--labels", LABELS, "--judge", ordinal, "--scale", "binary"]
        )
        assert result.exit_code == 2, result.output
        assert "ordinal" in result.stderr
    assert fake.calls == 0


def test_levels_with_judge_is_refused(tmp_path: Path, fake: Fake) -> None:
    # Issue #16: --levels was silently ignored with --judge.
    result = runner.invoke(
        app,
        ["validate", "--labels", LABELS, "--judge", judge_yaml(tmp_path), "--scale", "ordinal",
         "--levels", "1-7"],
    )  # fmt: skip
    assert result.exit_code == 2
    assert "--levels" in result.stderr and "judge.yaml" in result.stderr
    assert fake.calls == 0


def test_planned_calls_line_separates_cached_and_retries(tmp_path: Path, fake: Fake) -> None:
    # Issue #21: say what is cached, what is left, and the most calls retries could take.
    first = estimate(tmp_path)
    assert first.exit_code == 0, first.output
    assert "labelled items: 300 verdicts needed, 0 cached, 300 to fetch" in first.stderr
    assert "at most 600 calls" in first.stderr
    again = estimate(tmp_path)
    assert "labelled items: 300 verdicts needed, 300 cached, 0 to fetch" in again.stderr
    assert "at most 0 calls" in again.stderr


def test_estimate_badge_matches_the_saved_card(tmp_path: Path, fake: Fake) -> None:
    out = tmp_path / "out"
    result = estimate(tmp_path, "--out", str(out), "--format", "json,badge")
    assert result.exit_code == 0, result.output
    saved = runner.invoke(app, ["report", str(out / "card.json"), "--format", "badge"])
    assert saved.stdout == (out / "badge.json").read_text()
    assert json.loads(saved.stdout)["label"] == "judge kappa"


def test_validate_judge_keeps_the_sign_of_negative_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A judge that always agrees with the humans, 20 items at each of -1, 0 and 1. Reading its -1
    # as 1 gives a mean squared difference of 20 * 4 / 60 = 4/3, exactly what chance gives
    # (1/3 * 2/3 + 2/3 * 5/3 = 4/3), so weighted kappa would be 0 instead of 1.
    def completion(**kwargs: Any) -> Any:
        return {"choices": [{"message": {"content": kwargs["messages"][0]["content"]}}]}

    monkeypatch.setattr(llm, "_default_completion", lambda: completion)
    labels = tmp_path / "labels.jsonl"
    rows = [
        {"id": f"{score}/{n}", "output": str(score), "human_label": score}
        for score in (-1, 0, 1)
        for n in range(20)
    ]
    labels.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    judge = tmp_path / "judge.yaml"
    judge.write_text(
        "id: echo\nmodel: fake-model\nkind: ordinal\nlevels: [-1, 1]\n"
        'prompt: "Score: {{output}}"\n',
        encoding="utf-8",
    )
    result = runner.invoke(
        app,
        ["validate", "--labels", str(labels), "--judge", str(judge), "--no-cache",
         "--format", "json", "--fail-under-kappa", "0.6"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    agreement = json.loads(result.stdout)["agreement"]
    assert agreement["confusion"] == [[20, 0, 0], [0, 20, 0], [0, 0, 20]]
    assert agreement["weighted_kappa"]["value"] == pytest.approx(1.0)
