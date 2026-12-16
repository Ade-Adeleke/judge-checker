from pathlib import Path

import pytest
from typer.testing import CliRunner

from judge_checker.cli import app

runner = CliRunner()
REPO_EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
NAMES = [
    "labels.jsonl",
    "verdicts.jsonl",
    "ordinal_labels.jsonl",
    "ordinal_verdicts.jsonl",
    "pairwise_labels.jsonl",
    "pairwise_verdicts.jsonl",
    "multi_labels.jsonl",
    "multi_verdicts.jsonl",
    "corrected_labels.jsonl",
    "corrected_verdicts.jsonl",
    "corrected_test_verdicts.jsonl",
]


def test_example_writes_every_file(tmp_path: Path) -> None:
    r = runner.invoke(app, ["example", "--out", str(tmp_path / "data")])
    assert r.exit_code == 0, r.stderr
    for name in NAMES:
        written = tmp_path / "data" / name
        assert written.read_bytes() == (REPO_EXAMPLES / name).read_bytes()
        assert name in r.stdout
    assert "judge-checker validate" in r.stdout


def test_example_defaults_to_examples_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["example"]).exit_code == 0
    assert (tmp_path / "examples" / "labels.jsonl").is_file()


def test_example_does_not_overwrite_without_force(tmp_path: Path) -> None:
    (tmp_path / "labels.jsonl").write_text("mine\n")
    r = runner.invoke(app, ["example", "--out", str(tmp_path)])
    assert r.exit_code == 2
    assert "labels.jsonl" in r.stderr and "--force" in r.stderr
    assert (tmp_path / "labels.jsonl").read_text() == "mine\n"
    assert not (tmp_path / "verdicts.jsonl").exists()
    forced = runner.invoke(app, ["example", "--out", str(tmp_path), "--force"])
    assert forced.exit_code == 0, forced.stderr
    assert (tmp_path / "labels.jsonl").read_bytes() == (REPO_EXAMPLES / "labels.jsonl").read_bytes()


def test_example_output_validates(tmp_path: Path) -> None:
    assert runner.invoke(app, ["example", "--out", str(tmp_path)]).exit_code == 0
    r = runner.invoke(
        app,
        [
            "validate",
            "--labels",
            str(tmp_path / "labels.jsonl"),
            "--verdicts",
            str(tmp_path / "verdicts.jsonl"),
        ],
    )
    assert r.exit_code == 0, r.stderr
    assert "# Judge card" in r.stdout


def test_example_out_is_a_file(tmp_path: Path) -> None:
    blocker = tmp_path / "x"
    blocker.write_text("a file")
    r = runner.invoke(app, ["example", "--out", str(blocker)])
    assert r.exit_code == 2
    assert "folder" in r.stderr
