import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from judge_checker import validate
from judge_checker.cli import app

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
LABELS, VERDICTS = str(EXAMPLES / "labels.jsonl"), str(EXAMPLES / "verdicts.jsonl")
OLABELS, OVERDICTS = (
    str(EXAMPLES / "ordinal_labels.jsonl"),
    str(EXAMPLES / "ordinal_verdicts.jsonl"),
)
runner = CliRunner()


def run(*args: str):  # type: ignore[no-untyped-def]
    return runner.invoke(app, ["validate", *args])


def ordinal(*args: str):  # type: ignore[no-untyped-def]
    return run("--labels", OLABELS, "--verdicts", OVERDICTS, "--scale", "ordinal", *args)


def reject(token: str) -> None:
    raise AssertionError(f"non-strict JSON token {token}")


def write_scores(tmp_path: Path, human: list[object], judge: list[object]) -> tuple[str, str]:
    labels, verdicts = tmp_path / "labels.csv", tmp_path / "verdicts.csv"
    labels.write_text("id,human_label\n" + "".join(f"i{k},{h}\n" for k, h in enumerate(human)))
    verdicts.write_text("id,judge_label\n" + "".join(f"i{k},{j}\n" for k, j in enumerate(judge)))
    return str(labels), str(verdicts)


def test_ordinal_markdown_to_stdout() -> None:
    r = ordinal()
    assert r.exit_code == 0, r.stderr
    assert r.stdout.startswith("# Judge card: judge")
    assert "| Weighted kappa (quadratic) |" in r.stdout


def test_ordinal_json_is_strict() -> None:
    r = ordinal("--format", "json")
    assert r.exit_code == 0, r.stderr
    card = json.loads(r.stdout, parse_constant=reject)
    assert card["label_kind"] == "ordinal" and card["agreement"]["scale"] == "ordinal"
    assert r.stdout == validate(OLABELS, OVERDICTS, scale="ordinal").to_json()


def test_levels_flag_declares_scale() -> None:
    r = ordinal("--format", "json", "--levels", "1-7")
    assert r.exit_code == 0, r.stderr
    assert json.loads(r.stdout)["agreement"]["levels"] == [str(i) for i in range(1, 8)]


def test_negative_levels_parse(tmp_path: Path) -> None:
    labels, verdicts = write_scores(tmp_path, [-2, -1, 0, 1, 2, 0], [-2, -1, 0, 2, 2, 1])
    r = run(
        "--labels",
        labels,
        "--verdicts",
        verdicts,
        "--scale",
        "ordinal",
        "--levels",
        "-2-2",
        "--format",
        "json",
    )
    assert r.exit_code == 0, r.stderr
    assert json.loads(r.stdout)["agreement"]["levels"] == ["-2", "-1", "0", "1", "2"]


@pytest.mark.parametrize("scale", ["binary", "nominal"])
def test_levels_with_other_scales_exits_2(scale: str) -> None:
    r = run("--labels", LABELS, "--verdicts", VERDICTS, "--scale", scale, "--levels", "1-5")
    assert r.exit_code == 2 and "levels" in r.stderr and "Traceback" not in r.stderr


@pytest.mark.parametrize("text", ["1..5", "5-1", "a-b", "3-3", ""])
def test_bad_levels_text_exits_2(text: str) -> None:
    r = ordinal("--levels", text)
    assert r.exit_code == 2 and "levels" in r.stderr


def test_bad_scale_exits_2() -> None:
    r = run("--labels", LABELS, "--verdicts", VERDICTS, "--scale", "pairwise")
    assert r.exit_code == 2 and "scale" in r.stderr


def test_ordinal_gate_fail_exit_1_and_names_weighted_kappa() -> None:
    r = ordinal("--fail-under-kappa", "0.99")
    assert r.exit_code == 1
    assert "Gate failed: weighted_kappa >= 0.99" in r.stderr


def test_ordinal_gate_pass_exit_0() -> None:
    r = ordinal("--fail-under-kappa", "0.3")
    assert r.exit_code == 0, r.stderr
    assert "PASS weighted_kappa >= 0.3" in r.stdout


def test_nominal_end_to_end(tmp_path: Path) -> None:
    labels, verdicts = write_scores(
        tmp_path, ["safe"] * 6 + ["spam"] * 6, ["safe"] * 5 + ["spam"] + ["spam"] * 5 + ["unsafe"]
    )
    r = run(
        "--labels",
        labels,
        "--verdicts",
        verdicts,
        "--scale",
        "nominal",
        "--fail-under-kappa",
        "0.5",
    )
    assert r.exit_code == 0, r.stderr
    assert "| Krippendorff's alpha (nominal) |" in r.stdout and "Judge unsafe" in r.stdout
    assert "PASS cohen_kappa >= 0.5" in r.stdout


def test_out_dir_for_ordinal_writes_both_files(tmp_path: Path) -> None:
    out = tmp_path / "o"
    r = ordinal("--out", str(out), "--format", "json,md")
    assert r.exit_code == 0, r.stderr
    assert (out / "card.json").read_text() == validate(
        OLABELS, OVERDICTS, scale="ordinal"
    ).to_json()
    assert (out / "card.md").exists()


def test_binary_defaults_unchanged() -> None:
    plain = run("--labels", LABELS, "--verdicts", VERDICTS)
    assert plain.exit_code == 0, plain.stderr
    assert plain.stdout == validate(LABELS, VERDICTS).to_markdown()
    gated = run("--labels", LABELS, "--verdicts", VERDICTS, "--fail-under-kappa", "0.6")
    fixture = Path(__file__).resolve().parent / "fixtures" / "binary_card.md"
    assert gated.exit_code == 0 and gated.stdout == fixture.read_text()


def test_ordinal_bootstrap_flag_changes_alpha_interval() -> None:
    a = ordinal("--bootstrap", "200", "--seed", "1").stdout
    assert a == ordinal("--bootstrap", "200", "--seed", "1").stdout
    assert a != ordinal("--bootstrap", "200", "--seed", "2").stdout
    assert "200 resamples, seed 1" in a
    assert ordinal("--bootstrap", "50").exit_code == 2


def test_ordinal_example_files_work() -> None:
    assert ordinal().exit_code == 0
