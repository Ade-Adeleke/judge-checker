"""judge-checker probe, with a fake model (no network, no key)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from judge_checker.cli import app
from judge_checker.judges import llm

LABELS = "examples/corrected_labels.jsonl"
N = len(Path(LABELS).read_text().splitlines())
runner = CliRunner()


class Verbose:
    """A fake model that passes a response only when it is longer than three words."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, **kwargs: Any) -> Any:
        self.calls += 1
        prompt = kwargs["messages"][0]["content"]
        response = prompt.removeprefix("Response: ").split("\nReply")[0]
        verdict = "pass" if len(response.split()) > 3 else "fail"
        return {"choices": [{"message": {"content": f"Verdict: {verdict}"}}]}


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Verbose:
    monkeypatch.setenv("JUDGE_CHECKER_CACHE_DIR", str(tmp_path / "cache"))
    model = Verbose()
    monkeypatch.setattr(llm, "_default_completion", lambda: model)
    return model


def judge_yaml(tmp_path: Path) -> str:
    path = tmp_path / "judge.yaml"
    path.write_text(
        "id: verbose\nmodel: gpt-4o-mini\nseed: 0\n"
        'prompt: "Response: {{output}}\\nReply pass or fail."\n',
        encoding="utf-8",
    )
    return str(path)


def run(tmp_path: Path, *args: str):  # type: ignore[no-untyped-def]
    return runner.invoke(app, ["probe", "--labels", LABELS, "--judge", judge_yaml(tmp_path), *args])


def test_probe_writes_card_with_section(tmp_path: Path, fake: Verbose) -> None:
    out = tmp_path / "out"
    result = run(tmp_path, "--out", str(out), "--format", "json,md")
    assert result.exit_code == 0, result.output
    card = json.loads((out / "card.json").read_text())
    assert [p["name"] for p in card["probes"]] == ["length"]
    assert card["probes"][0]["counts"] == {"fail_to_pass": N, "pass_to_fail": 0}
    assert "## Bias probes" in (out / "card.md").read_text()
    assert fake.calls == 2 * N


def test_planned_lines_per_probe(tmp_path: Path, fake: Verbose) -> None:
    result = run(tmp_path, "--format", "json")
    assert result.exit_code == 0, result.output
    lines = result.stderr.splitlines()
    assert lines[0] == (
        f"judge verbose (gpt-4o-mini), labelled items: {N} verdicts needed, 0 cached, {N} to "
        f"fetch (at most {2 * N} calls, as an unreadable reply is asked again once)"
    )
    assert lines[1].startswith(f"judge verbose (gpt-4o-mini), length probe: {N} verdicts needed")
    assert f"made {2 * N} model calls" in result.stderr


def test_position_on_binary_judge_is_exit_2(tmp_path: Path, fake: Verbose) -> None:
    result = run(tmp_path, "--probes", "position")
    assert result.exit_code == 2
    assert "position needs a pairwise judge" in result.stderr
    assert fake.calls == 0


def test_unknown_probe_is_exit_2(tmp_path: Path, fake: Verbose) -> None:
    result = run(tmp_path, "--probes", "length,nope")
    assert result.exit_code == 2 and "unknown probe 'nope'" in result.stderr
    assert fake.calls == 0


def test_fail_over_bias_exit_1(tmp_path: Path, fake: Verbose) -> None:
    result = run(tmp_path, "--fail-over-bias", "0.1")
    assert result.exit_code == 1
    assert "Gate failed: length |flip_rate| <= 0.1" in result.stderr


def test_several_formats_need_out(tmp_path: Path, fake: Verbose) -> None:
    result = run(tmp_path, "--format", "json,md")
    assert result.exit_code == 2 and "--out" in result.stderr
    assert fake.calls == 0


def test_options_reach_the_probes(tmp_path: Path, fake: Verbose) -> None:
    out = tmp_path / "o"
    result = run(
        tmp_path, "--probes", "length", "--pad", "1.0", "--runs", "2", "--seed", "3",
        "--out", str(out), "--format", "md",
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "Noise floor" in (out / "card.md").read_text()
    bad = run(tmp_path, "--pad", "9")
    assert bad.exit_code == 2 and "pad" in bad.stderr


def test_failed_bias_gate_reaches_the_badge(tmp_path: Path, fake: Verbose) -> None:
    out = tmp_path / "out"
    result = run(tmp_path, "--out", str(out), "--format", "badge", "--fail-over-bias", "0.1")
    assert result.exit_code == 1, result.output
    badge = json.loads((out / "badge.json").read_text())
    assert badge["message"].endswith(", gate failed") and badge["color"] == "red"


def test_self_preference_gate_sees_the_family_behind_a_bedrock_name(
    tmp_path: Path, fake: Verbose
) -> None:
    """Humans fail all 60 answers. The judge passes 4 of 20, 4 of 20 and 1 of 20."""
    passes = {
        "claude-3-5-sonnet-20241022": 4,
        "bedrock/us.anthropic.claude-3-5-sonnet-20241022-v2:0": 4,
        "gpt-4o": 1,
    }
    rows = [
        {
            "id": f"{group}-{n}",
            "output": "one two three four" if n < k else "one two",
            "human_label": "fail",
            "generator": generator,
        }
        for group, (generator, k) in enumerate(passes.items())
        for n in range(20)
    ]
    labels = tmp_path / "labels.jsonl"
    labels.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    judge = Path(judge_yaml(tmp_path))
    text = judge.read_text(encoding="utf-8")
    judge.write_text(text.replace("gpt-4o-mini", "claude-3-5-sonnet-20241022"), encoding="utf-8")
    args = ["probe", "--labels", str(labels), "--judge", str(judge), "--out", str(tmp_path / "out")]
    args += ["--probes", "self-preference", "--fail-over-bias", "0.1", "--format", "json"]
    result = runner.invoke(app, args)
    assert result.exit_code == 1, result.output
    card = json.loads((tmp_path / "out" / "card.json").read_text(encoding="utf-8"))
    assert card["probes"][0]["headline"]["value"] == pytest.approx(0.15)  # 8/40 - 1/20
