"""action.yml and the script it runs: the exit code, card, summary and outputs it promises."""

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
needs_bash = pytest.mark.skipif(sys.platform == "win32", reason="needs Bash")


class Ran:
    def __init__(self, tmp_path: Path, **inputs: str) -> None:
        files = {n: tmp_path / n for n in ("GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY")}
        for file in files.values():
            file.touch()
        env = {
            **os.environ,
            **{name: str(file) for name, file in files.items()},
            "RUNNER_TEMP": str(tmp_path),
            "JC_BIN": str(Path(sys.executable).parent),
            **{f"JC_{name.upper()}": value for name, value in inputs.items()},
        }
        self.done = subprocess.run(
            ["bash", str(ROOT / "scripts" / "run_action.sh")],
            cwd=EXAMPLES,
            env=env,
            capture_output=True,
            text=True,
        )
        lines = files["GITHUB_OUTPUT"].read_text(encoding="utf-8").splitlines()
        self.outputs = dict(line.split("=", 1) for line in lines)
        self.summary = files["GITHUB_STEP_SUMMARY"].read_text(encoding="utf-8")

    def card_files(self) -> set[str]:
        return {p.name for p in Path(self.outputs["card-dir"]).iterdir()}


BINARY = {"labels": "labels.jsonl", "verdicts": "verdicts.jsonl"}
CARD = {"badge.json", "card.json", "card.md"}


@needs_bash
@pytest.mark.parametrize(("threshold", "code"), [("", "0"), ("0.6", "0"), ("0.7", "1")])
def test_a_card_is_written_whether_or_not_the_gate_passes(
    tmp_path: Path, threshold: str, code: str
) -> None:
    ran = Ran(tmp_path, **BINARY, fail_under_kappa=threshold)
    # The script itself succeeds, so that the card is uploaded; the action's last step exits.
    assert ran.done.returncode == 0, ran.done.stderr
    assert ran.outputs["exit-code"] == code
    assert float(ran.outputs["kappa"]) == pytest.approx(0.6802, abs=1e-4)
    assert ran.card_files() == CARD
    assert ran.summary.startswith("# Judge card")


@needs_bash
def test_kappa_is_the_one_the_gate_uses_and_args_take_several_lines(tmp_path: Path) -> None:
    ran = Ran(
        tmp_path,
        labels="ordinal_labels.jsonl",
        verdicts="ordinal_verdicts.jsonl",
        args="--scale ordinal\n--levels 1-5\n",
    )
    assert ran.outputs["exit-code"] == "0", ran.done.stderr
    assert float(ran.outputs["kappa"]) == pytest.approx(0.9266, abs=1e-4)  # weighted kappa


@needs_bash
def test_undefined_kappa_is_an_empty_output(tmp_path: Path) -> None:
    for name, key in (("l.jsonl", "human_label"), ("v.jsonl", "judge_label")):
        rows = "".join(f'{{"id": "{i}", "{key}": "pass"}}\n' for i in range(5))
        (tmp_path / name).write_text(rows, encoding="utf-8")
    ran = Ran(tmp_path, labels=str(tmp_path / "l.jsonl"), verdicts=str(tmp_path / "v.jsonl"))
    assert (ran.outputs["exit-code"], ran.outputs["kappa"]) == ("0", ""), ran.done.stderr


@needs_bash
@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        ({"labels": "missing.jsonl", "verdicts": "verdicts.jsonl"}, "missing.jsonl"),
        ({"labels": "labels.jsonl"}, "--verdicts"),
        ({"labels": "labels.jsonl", "judge": "judge.yaml"}, "max-calls"),
        ({**BINARY, "args": "--out elsewhere"}, "--out"),
        ({**BINARY, "args": "--seed 1 --format=json"}, "--format"),
    ],
)
def test_bad_input_is_exit_code_2_with_no_card(
    tmp_path: Path, inputs: dict[str, str], message: str
) -> None:
    ran = Ran(tmp_path, **inputs)
    assert ran.done.returncode == 0
    assert ran.outputs["exit-code"] == "2"
    assert message in ran.done.stdout + ran.done.stderr
    assert ran.outputs["kappa"] == "" and ran.card_files() == set() and ran.summary == ""


@needs_bash
def test_inputs_are_never_run_as_shell(tmp_path: Path) -> None:
    marker = tmp_path / "ran"
    evil = f"$(touch {marker});`touch {marker}`"
    ran = Ran(tmp_path, labels=evil, verdicts=evil, args=evil, fail_under_kappa=evil)
    assert ran.outputs["exit-code"] == "2"
    assert not marker.exists()


def test_action_passes_every_input_through_the_environment() -> None:
    action: dict[str, Any] = yaml.safe_load((ROOT / "action.yml").read_text(encoding="utf-8"))
    steps = action["runs"]["steps"]
    for step in steps:
        # An expression inside run: would paste a user's text into the shell script.
        assert "${{" not in step.get("run", "")
    env = next(s["env"] for s in steps if "run_action.sh" in s.get("run", ""))
    passed = {f"${{{{ inputs.{name} }}}}" for name in action["inputs"]} - {
        "${{ inputs.artifact-name }}"  # used by the upload step
    }
    assert passed <= set(env.values())
