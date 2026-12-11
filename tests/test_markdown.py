import re
from pathlib import Path

from judge_checker import validate
from judge_checker.report.markdown import render_markdown


def write_files(tmp_path: Path, tp: int, fn: int, fp: int, tn: int) -> tuple[Path, Path]:
    human = ["pass"] * (tp + fn) + ["fail"] * (fp + tn)
    judge = ["pass"] * tp + ["fail"] * fn + ["pass"] * fp + ["fail"] * tn
    labels, verdicts = tmp_path / "labels.csv", tmp_path / "verdicts.csv"
    labels.write_text("id,human_label\n" + "".join(f"i{k},{h}\n" for k, h in enumerate(human)))
    verdicts.write_text("id,judge_label\n" + "".join(f"i{k},{j}\n" for k, j in enumerate(judge)))
    return labels, verdicts


def test_hand_checked_card_markdown(tmp_path: Path) -> None:
    md = validate(*write_files(tmp_path, 40, 10, 20, 30)).to_markdown()
    assert md.startswith("# Judge card: judge\n")
    assert "| Cohen's kappa | 0.400 | 0.224 to 0.576 | 100 |" in md
    assert "| Sensitivity | 0.800 |" in md and "| Specificity | 0.600 |" in md
    assert "| Human pass | 40 | 10 |" in md and "| Human fail | 20 | 30 |" in md
    assert "- Items: 100 used of 100 labelled" in md
    headings = re.findall(r"^## (.+)$", md, flags=re.M)
    assert headings == ["Agreement with human labels", "Confusion matrix", "Methods"]
    assert md.endswith("\n") and not md.endswith("\n\n")


def test_percent_agreement_flagged_not_chance_corrected(tmp_path: Path) -> None:
    md = validate(*write_files(tmp_path, 40, 10, 20, 30)).to_markdown()
    assert "| Percent agreement (not chance-corrected) | 0.700 |" in md


def test_undefined_renders_as_undefined_not_nan(tmp_path: Path) -> None:
    md = validate(*write_files(tmp_path, 10, 0, 0, 0)).to_markdown()
    assert "| Cohen's kappa | undefined | undefined | 10 |" in md
    assert "nan" not in md.lower()


def test_warnings_section_only_when_present(tmp_path: Path) -> None:
    clean = validate(*write_files(tmp_path, 40, 10, 20, 30)).to_markdown()
    assert "## Warnings" not in clean
    warned = validate(*write_files(tmp_path, 10, 0, 0, 0)).to_markdown()
    assert "## Warnings\n\n- " in warned and "undefined" in warned.split("## Warnings")[1]


def test_gates_section_shows_pass_and_fail(tmp_path: Path) -> None:
    files = write_files(tmp_path, 40, 10, 20, 30)
    ok = validate(*files, fail_under_kappa=0.3).to_markdown()
    bad = validate(*files, fail_under_kappa=0.5).to_markdown()
    assert "- PASS cohen_kappa >= 0.3 (observed 0.400)" in ok
    assert "- FAIL cohen_kappa >= 0.5 (observed 0.400)" in bad
    assert "## Gates" not in validate(*files).to_markdown()


def test_markdown_is_deterministic(tmp_path: Path) -> None:
    files = write_files(tmp_path, 40, 10, 20, 30)
    a = validate(*files, bootstrap=200, seed=1).to_markdown()
    assert a == validate(*files, bootstrap=200, seed=1).to_markdown()
    assert "bootstrap percentile, 200 resamples, seed 1" in a


def test_pipe_in_judge_id_is_escaped(tmp_path: Path) -> None:
    md = validate(*write_files(tmp_path, 40, 10, 20, 30), judge_id="a|b").to_markdown()
    assert md.startswith("# Judge card: a\\|b\n")
    table_rows = [line for line in md.splitlines() if line.startswith("| ")]
    pipes = {len(re.findall(r"(?<!\\)\|", row)) for row in table_rows if "Judge pass" not in row}
    assert pipes <= {4, 5}  # confusion rows have 4 pipes, statistic rows 5


def test_to_markdown_matches_render_markdown(tmp_path: Path) -> None:
    card = validate(*write_files(tmp_path, 40, 10, 20, 30))
    assert card.to_markdown() == render_markdown(card)


def test_methods_section_lists_every_statistic(tmp_path: Path) -> None:
    card = validate(*write_files(tmp_path, 40, 10, 20, 30))
    methods = render_markdown(card).split("## Methods")[1]
    for est in (
        card.agreement.percent_agreement,
        card.agreement.cohen_kappa,
        card.agreement.sensitivity,
        card.agreement.specificity,
        card.agreement.false_pass_rate,
        card.agreement.false_fail_rate,
    ):
        assert est.method.replace("|", "\\|") in methods
