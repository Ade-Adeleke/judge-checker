"""Saved cards can be rendered without the source data or any judge calls."""

import json
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from judge_checker import check_reliability, validate
from judge_checker.cli import app

runner = CliRunner()


def test_report_judge_card(tmp_path: Path) -> None:
    labels = tmp_path / "labels.csv"
    verdicts = tmp_path / "verdicts.csv"
    labels.write_text("id,human_label\na,pass\nb,pass\n")
    verdicts.write_text("id,judge_label\na,pass\nb,pass\n")
    card = validate(labels, verdicts, fail_under_kappa=0.7)
    card.judge_id = r"Judge | C:\_old #"
    path = tmp_path / "card.json"
    path.write_text(card.to_json())
    labels.unlink()
    verdicts.unlink()
    result = runner.invoke(app, ["report", str(path), "--format", "md"])
    assert result.exit_code == 0
    assert result.stdout == card.to_markdown()
    assert "FAIL" in result.stdout and "undefined" in result.stdout
    pytest.importorskip("jinja2")
    html = runner.invoke(app, ["report", str(path), "--format", "html"])
    assert html.exit_code == 0
    assert r"<h1>Judge card: Judge | C:\_old #</h1>" in html.stdout
    assert "<h2>Confusion matrix</h2>" in html.stdout
    assert "FAIL" in html.stdout and "undefined" in html.stdout
    assert "P(judge pass | human pass)" in html.stdout


def test_report_reliability_card(tmp_path: Path) -> None:
    pytest.importorskip("jinja2")
    card = check_reliability({"<task>|a": [1, 0], "b": [1, 1]}, k=2, bootstrap=0)
    path = tmp_path / "card.json"
    path.write_text(card.to_json())
    result = runner.invoke(app, ["report", str(path)])
    assert result.exit_code == 0
    assert result.stdout == card.to_markdown()
    html = runner.invoke(app, ["report", str(path), "--format", "html"])
    assert html.exit_code == 0
    assert "<h1>Agent reliability</h1>" in html.stdout
    assert "pass@2" in html.stdout and "pass^2" in html.stdout
    assert "<td>&lt;task&gt;|a</td>" in html.stdout
    assert ">0.500</td>" in html.stdout and ">1.000</td>" in html.stdout
    assert "<script" not in html.stdout and "@media print" in html.stdout


@pytest.mark.parametrize(
    ("content", "error"),
    [
        ("{", "JSON"),
        ("[]", "object"),
        ("{}", "schema_version"),
        ('{"schema_version": "2"}', "schema_version"),
        ('{"schema_version": "1", "card_type": "unknown"}', "card_type"),
        ('{"schema_version": "1"}', "judge_checker_version"),
    ],
)
def test_invalid_cards(tmp_path: Path, content: str, error: str) -> None:
    path = tmp_path / "card.json"
    path.write_text(content)
    result = runner.invoke(app, ["report", str(path)])
    assert result.exit_code == 2
    assert error in result.stderr and not result.stdout


def test_missing_card_and_invalid_format(tmp_path: Path) -> None:
    path = tmp_path / "missing.json"
    result = runner.invoke(app, ["report", str(path)])
    assert result.exit_code == 2 and "missing.json" in result.stderr
    result = runner.invoke(app, ["report", str(path), "--format", "pdf"])
    assert result.exit_code == 2 and "--format" in result.stderr


def test_html_optional(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "jinja2", None)
    path = tmp_path / "card.json"
    path.write_text(check_reliability({"a": [1]}, k=1).to_json())
    result = runner.invoke(app, ["report", str(path), "--format", "html"])
    assert result.exit_code == 2
    assert "judge-checker[html]" in result.stderr
    assert runner.invoke(app, ["report", str(path)]).exit_code == 0


def test_html_preserves_distinct_task_names(tmp_path: Path) -> None:
    pytest.importorskip("jinja2")
    card = check_reliability({"case[1]": [0, 0], r"case\[1]": [1, 1], r"C:\_old|a": [0, 1]}, k=2)
    path = tmp_path / "card.json"
    path.write_text(card.to_json())
    result = runner.invoke(app, ["report", str(path), "--format", "html"])
    assert result.exit_code == 0
    assert "<td>case[1]</td>" in result.stdout
    assert r"<td>case\[1]</td>" in result.stdout
    assert r"<td>C:\_old|a</td>" in result.stdout


@pytest.mark.parametrize("missing", ["row", "column"])
def test_incomplete_confusion_matrix(tmp_path: Path, missing: str) -> None:
    card = validate(
        "examples/ordinal_labels.jsonl",
        "examples/ordinal_verdicts.jsonl",
        scale="ordinal",
        bootstrap=0,
    )
    data = json.loads(card.to_json())
    matrix = data["agreement"]["confusion"]
    if missing == "row":
        matrix.pop()
    else:
        matrix[0].pop()
    path = tmp_path / "card.json"
    path.write_text(json.dumps(data))
    for fmt in ("md", "html"):
        result = runner.invoke(app, ["report", str(path), "--format", fmt])
        assert result.exit_code == 2
        assert "confusion" in result.stderr and not result.stdout


def test_to_html_matches_the_report_command(tmp_path: Path) -> None:
    pytest.importorskip("jinja2")
    card = validate("examples/labels.jsonl", "examples/verdicts.jsonl")
    reliability = check_reliability({"a": [1, 0]}, k=2)
    for saved in (card, reliability):
        path = tmp_path / "card.json"
        path.write_text(saved.to_json())
        html = saved.to_html()
        assert html.startswith("<!doctype html>")
        assert runner.invoke(app, ["report", str(path), "--format", "html"]).stdout == html


def test_bad_confusion_matrix_is_refused_by_the_model() -> None:
    from pydantic import ValidationError

    from judge_checker.card import JudgeCard

    card = validate(
        "examples/ordinal_labels.jsonl", "examples/ordinal_verdicts.jsonl", scale="ordinal"
    )
    data = json.loads(card.to_json())
    data["agreement"]["confusion"].pop()
    with pytest.raises(ValidationError, match="confusion must be a 5 by 5 matrix"):
        JudgeCard.model_validate(data)
