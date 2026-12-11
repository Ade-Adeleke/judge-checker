import json
from pathlib import Path

from typer.testing import CliRunner

from judge_checker.cli import app

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
LABELS, VERDICTS = (
    str(EXAMPLES / "pairwise_labels.jsonl"),
    str(EXAMPLES / "pairwise_verdicts.jsonl"),
)
runner = CliRunner()


def run(*args: str):  # type: ignore[no-untyped-def]
    return runner.invoke(
        app, ["validate", "--labels", LABELS, "--verdicts", VERDICTS, "--scale", "pairwise", *args]
    )


def test_cli_pairwise_exit_0_and_markdown() -> None:
    r = run()
    assert r.exit_code == 0, r.stderr
    assert "| Human tie |" in r.stdout and "Krippendorff's alpha (nominal)" in r.stdout


def test_cli_levels_with_pairwise_exit_2() -> None:
    assert run("--levels", "1-3").exit_code == 2


def test_cli_unknown_scale_lists_pairwise() -> None:
    r = runner.invoke(
        app, ["validate", "--labels", LABELS, "--verdicts", VERDICTS, "--scale", "triple"]
    )
    assert r.exit_code == 2 and "pairwise" in r.stderr


def test_cli_pairwise_gate_exit_1() -> None:
    assert run("--fail-under-kappa", "0.99").exit_code == 1
    assert run("--fail-under-kappa", "0.1").exit_code == 0


def test_cli_pairwise_json_is_strict() -> None:
    def reject(token: str) -> None:
        raise AssertionError(f"non-strict JSON token {token}")

    card = json.loads(run("--format", "json").stdout, parse_constant=reject)
    assert card["label_kind"] == "pairwise"
