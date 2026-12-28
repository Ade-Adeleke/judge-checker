"""The commands in examples/github-action.yml still exist and gate as its comments say."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs the workflow command with bash, which the Windows CI runner does not provide",
)
@pytest.mark.parametrize(
    ("threshold", "labels", "code", "colour"),
    [
        ("0.6", "labels.jsonl", 0, "yellow"),  # kappa is 0.68
        ("0.7", "labels.jsonl", 1, "red"),
        ("0.6", "missing.jsonl", 2, None),
    ],
)
def test_validate_step(
    tmp_path: Path, threshold: str, labels: str, code: int, colour: str | None
) -> None:
    workflow = yaml.safe_load((EXAMPLES / "github-action.yml").read_text(encoding="utf-8"))
    steps = {s.get("name"): s for s in workflow["jobs"]["validate"]["steps"]}
    command = steps["Validate the judge"]["run"]
    assert "--fail-under-kappa 0.6" in command and "--labels labels.jsonl" in command
    # The step runs in the user's uv project; here, the judge-checker under test is on the PATH.
    prefix = "uv run --no-sync judge-checker "
    assert command.startswith(prefix)
    command = command.removeprefix("uv run --no-sync ")
    command = command.replace("--fail-under-kappa 0.6", f"--fail-under-kappa {threshold}")
    command = command.replace("--labels labels.jsonl", f"--labels {labels}")
    for name in ("labels.jsonl", "verdicts.jsonl"):
        shutil.copy(EXAMPLES / name, tmp_path)
    path = f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"
    env = {**os.environ, "PATH": path, "RUNNER_TEMP": str(tmp_path / "temp")}
    done = subprocess.run(
        ["bash", "-e", "-c", command], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert done.returncode == code, done.stderr
    card = tmp_path / "temp" / "judge-card"
    if colour is None:
        assert "missing.jsonl" in done.stderr
        assert not card.exists()
        return
    assert {p.name for p in card.iterdir()} == {"badge.json", "card.json", "card.md"}
    assert json.loads((card / "badge.json").read_text(encoding="utf-8"))["color"] == colour
