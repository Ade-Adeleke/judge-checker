import json
from pathlib import Path

from typer.testing import CliRunner

from judge_checker.cli import app

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
LABELS, VERDICTS = str(EXAMPLES / "multi_labels.jsonl"), str(EXAMPLES / "multi_verdicts.jsonl")
runner = CliRunner()


def run(*args: str):  # type: ignore[no-untyped-def]
    return runner.invoke(app, ["validate", "--labels", LABELS, "--verdicts", VERDICTS, *args])


def test_default_uses_consensus_and_shows_human_section() -> None:
    r = run()
    assert r.exit_code == 0, r.stderr
    assert "annotator: consensus (majority of 3 annotators: ann1, ann2, ann3)" in r.stdout
    assert "## Human agreement" in r.stdout
    assert "tied or disagreed" in r.stdout


def test_combine_unanimous_changes_counts() -> None:
    maj = json.loads(run("--format", "json").stdout)
    una = json.loads(run("--format", "json", "--combine", "unanimous").stdout)
    n = lambda c: sum(c["agreement"]["confusion"][k] for k in ("tp", "fn", "fp", "tn"))  # noqa: E731
    assert n(una) < n(maj)
    assert una["human_agreement"]["rule"] == "unanimous"


def test_min_labels_flag() -> None:
    maj = json.loads(run("--format", "json").stdout)
    strict = json.loads(run("--format", "json", "--min-labels", "3").stdout)
    assert strict["human_agreement"]["min_labels"] == 3
    n = lambda c: sum(c["agreement"]["confusion"][k] for k in ("tp", "fn", "fp", "tn"))  # noqa: E731
    assert n(strict) < n(maj)


def test_named_annotator_flag() -> None:
    r = run("--annotator", "ann2")
    assert r.exit_code == 0, r.stderr
    assert "annotator: ann2" in r.stdout
    assert "## Human agreement" in r.stdout


def test_bad_combine_and_min_labels_exit_2() -> None:
    assert run("--combine", "median").exit_code == 2
    assert run("--min-labels", "0").exit_code == 2


def test_gate_uses_consensus_kappa() -> None:
    assert run("--fail-under-kappa", "0.99").exit_code == 1
    assert run("--fail-under-kappa", "0.1").exit_code == 0


def test_json_is_strict() -> None:
    def reject(token: str) -> None:
        raise AssertionError(f"non-strict JSON token {token}")

    json.loads(run("--format", "json").stdout, parse_constant=reject)
