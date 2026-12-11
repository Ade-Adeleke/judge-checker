import json
import shutil
from pathlib import Path

from typer.testing import CliRunner

from judge_checker import validate
from judge_checker.cli import app

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
LABELS, VERDICTS = str(EXAMPLES / "labels.jsonl"), str(EXAMPLES / "verdicts.jsonl")
runner = CliRunner()


def run(*args: str):  # type: ignore[no-untyped-def]
    return runner.invoke(app, ["validate", *args])


def write_files(tmp_path: Path, tp: int, fn: int, fp: int, tn: int) -> tuple[str, str]:
    human = ["pass"] * (tp + fn) + ["fail"] * (fp + tn)
    judge = ["pass"] * tp + ["fail"] * fn + ["pass"] * fp + ["fail"] * tn
    labels, verdicts = tmp_path / "labels.csv", tmp_path / "verdicts.csv"
    labels.write_text("id,human_label\n" + "".join(f"i{k},{h}\n" for k, h in enumerate(human)))
    verdicts.write_text("id,judge_label\n" + "".join(f"i{k},{j}\n" for k, j in enumerate(judge)))
    return str(labels), str(verdicts)


def reject(token: str) -> None:
    raise AssertionError(f"non-strict JSON token {token}")


def test_validate_prints_markdown_by_default() -> None:
    r = run("--labels", LABELS, "--verdicts", VERDICTS)
    assert r.exit_code == 0, r.stderr
    assert r.stdout.startswith("# Judge card: judge")
    assert r.stdout == validate(LABELS, VERDICTS).to_markdown()


def test_json_to_stdout_is_strict_json() -> None:
    r = run("--labels", LABELS, "--verdicts", VERDICTS, "--format", "json")
    assert r.exit_code == 0, r.stderr
    assert json.loads(r.stdout, parse_constant=reject)["schema_version"] == "1"
    assert r.stdout == validate(LABELS, VERDICTS).to_json()


def test_out_dir_writes_both_files_and_creates_it(tmp_path: Path) -> None:
    out = tmp_path / "nested" / "dir"
    r = run("--labels", LABELS, "--verdicts", VERDICTS, "--out", str(out), "--format", "json,md")
    assert r.exit_code == 0, r.stderr
    assert (out / "card.json").read_text() == validate(LABELS, VERDICTS).to_json()
    assert (out / "card.md").read_text() == validate(LABELS, VERDICTS).to_markdown()
    assert "card.json" in r.stderr and "card.md" in r.stderr
    assert r.stdout == ""


def test_several_formats_without_out_is_exit_2() -> None:
    r = run("--labels", LABELS, "--verdicts", VERDICTS, "--format", "json,md")
    assert r.exit_code == 2
    assert "--out" in r.stderr and "Traceback" not in r.stderr


def test_unknown_format_is_exit_2() -> None:
    r = run("--labels", LABELS, "--verdicts", VERDICTS, "--format", "xml")
    assert r.exit_code == 2
    assert "xml" in r.stderr and "json" in r.stderr


def test_gate_fail_exits_1_and_still_writes_card(tmp_path: Path) -> None:
    out = tmp_path / "o"
    r = run(
        "--labels", LABELS, "--verdicts", VERDICTS, "--out", str(out), "--fail-under-kappa", "0.95"
    )
    assert r.exit_code == 1
    assert "Gate failed: cohen_kappa >= 0.95" in r.stderr
    assert (out / "card.md").exists()


def test_gate_pass_exits_0() -> None:
    r = run("--labels", LABELS, "--verdicts", VERDICTS, "--fail-under-kappa", "0.5")
    assert r.exit_code == 0, r.stderr
    assert "PASS cohen_kappa >= 0.5" in r.stdout


def test_gate_at_exact_threshold_passes(tmp_path: Path) -> None:
    labels, verdicts = write_files(tmp_path, 40, 10, 20, 30)
    r = run("--labels", labels, "--verdicts", verdicts, "--fail-under-kappa", "0.4")
    assert r.exit_code == 0, r.stderr


def test_gate_with_undefined_kappa_exits_1(tmp_path: Path) -> None:
    labels, verdicts = write_files(tmp_path, 10, 0, 0, 0)
    r = run("--labels", labels, "--verdicts", verdicts, "--fail-under-kappa", "0")
    assert r.exit_code == 1
    assert "undefined" in r.stderr


def test_threshold_out_of_range_exits_2() -> None:
    r = run("--labels", LABELS, "--verdicts", VERDICTS, "--fail-under-kappa", "1.5")
    assert r.exit_code == 2
    assert "Traceback" not in r.stderr


def test_missing_file_exits_2_with_message_and_no_traceback(tmp_path: Path) -> None:
    r = run("--labels", str(tmp_path / "nope.jsonl"), "--verdicts", VERDICTS)
    assert r.exit_code == 2
    assert "nope.jsonl" in r.stderr and "Traceback" not in r.stderr


def test_bad_label_reports_file_and_line_exit_2(tmp_path: Path) -> None:
    bad = tmp_path / "labels.jsonl"
    bad.write_text('{"id": "a", "human_label": "pass"}\n{"id": "b", "human_label": "yes"}\n')
    r = run("--labels", str(bad), "--verdicts", VERDICTS)
    assert r.exit_code == 2
    assert "labels.jsonl line 2: label 'yes'" in r.stderr


def test_multi_annotator_uses_consensus_and_annotator_flag_selects_one(tmp_path: Path) -> None:
    _, verdicts = write_files(tmp_path, 15, 0, 0, 15)
    multi = tmp_path / "multi.csv"
    multi.write_text(
        "id,human_label_a,human_label_b\n"
        + "".join(
            f"i{k},{'pass' if k < 15 else 'fail'},{'pass' if k % 2 else 'fail'}\n"
            for k in range(30)
        )
    )
    r = run("--labels", str(multi), "--verdicts", verdicts)
    assert r.exit_code == 0, r.stderr
    assert "annotator: consensus (majority of 2 annotators: a, b)" in r.stdout
    r = run("--labels", str(multi), "--verdicts", verdicts, "--annotator", "a")
    assert r.exit_code == 0, r.stderr
    assert "annotator: a" in r.stdout


def test_bad_ci_and_small_bootstrap_exit_2() -> None:
    assert run("--labels", LABELS, "--verdicts", VERDICTS, "--ci", "1.5").exit_code == 2
    assert run("--labels", LABELS, "--verdicts", VERDICTS, "--bootstrap", "50").exit_code == 2


def test_seed_and_bootstrap_flags_change_card() -> None:
    base = ("--labels", LABELS, "--verdicts", VERDICTS, "--bootstrap", "200")
    a = run(*base, "--seed", "1")
    assert a.exit_code == 0, a.stderr
    assert a.stdout == run(*base, "--seed", "1").stdout
    assert a.stdout != run(*base, "--seed", "2").stdout
    assert "bootstrap percentile, 200 resamples, seed 1" in a.stdout


def test_paths_with_spaces_work(tmp_path: Path) -> None:
    d = tmp_path / "my data"
    d.mkdir()
    shutil.copy(LABELS, d / "labels.jsonl")
    shutil.copy(VERDICTS, d / "verdicts.jsonl")
    r = run("--labels", str(d / "labels.jsonl"), "--verdicts", str(d / "verdicts.jsonl"))
    assert r.exit_code == 0, r.stderr


def test_out_that_is_a_file_exits_2(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    r = run("--labels", LABELS, "--verdicts", VERDICTS, "--out", str(blocker / "sub"))
    assert r.exit_code == 2 and "Traceback" not in r.stderr


def test_help_lists_validate() -> None:
    r = runner.invoke(app, ["--help"])
    assert r.exit_code == 0 and "validate" in r.stdout


def test_unexpected_error_exits_2_not_1(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import judge_checker.cli as cli

    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(cli, "validate", boom)
    r = run("--labels", LABELS, "--verdicts", VERDICTS)
    assert r.exit_code == 2
    assert "RuntimeError" in r.stderr and "boom" in r.stderr


def test_lone_surrogate_in_verdicts_exits_2(tmp_path: Path) -> None:
    rows = [json.loads(line) for line in Path(VERDICTS).read_text().splitlines()]
    v = tmp_path / "v.jsonl"
    v.write_text(
        "".join(json.dumps({**r, "judge_id": "\ud800"}) + "\n" for r in rows), encoding="utf-8"
    )
    for extra in (["--format", "json"], ["--out", str(tmp_path / "o"), "--format", "md"]):
        r = run("--labels", LABELS, "--verdicts", str(v), *extra)
        assert r.exit_code == 2, (extra, r.stderr)


def test_multi_judge_flow(tmp_path: Path) -> None:
    labels = tmp_path / "labels.csv"
    labels.write_text(
        "id,human_label\n" + "".join(f"i{k},{'pass' if k < 4 else 'fail'}\n" for k in range(8))
    )
    v = tmp_path / "v.csv"
    v.write_text(
        "id,judge_label,judge_id\n"
        + "".join(f"i{k},{'pass' if k < 4 else 'fail'},A\ni{k},pass,B\n" for k in range(8))
    )
    assert run("--labels", str(labels), "--verdicts", str(v)).exit_code == 2
    r = run("--labels", str(labels), "--verdicts", str(v), "--judge-id", "A")
    assert r.exit_code == 0, r.stderr
    assert r.stdout.startswith("# Judge card: A")
