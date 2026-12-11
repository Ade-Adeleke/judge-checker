import re
from pathlib import Path

from judge_checker import validate

HAND = [[5, 1, 0], [1, 4, 1], [0, 1, 5]]


def write_scores(tmp_path: Path, human: list[object], judge: list[object]) -> tuple[Path, Path]:
    labels, verdicts = tmp_path / "labels.csv", tmp_path / "verdicts.csv"
    labels.write_text("id,human_label\n" + "".join(f"i{k},{h}\n" for k, h in enumerate(human)))
    verdicts.write_text("id,judge_label\n" + "".join(f"i{k},{j}\n" for k, j in enumerate(judge)))
    return labels, verdicts


def hand_card_md(tmp_path: Path, **kwargs: object) -> str:
    human: list[object] = []
    judge: list[object] = []
    for i, row in enumerate(HAND):
        for j, count in enumerate(row):
            human += [i + 1] * count
            judge += [j + 1] * count
    labels, verdicts = write_scores(tmp_path, human, judge)
    return validate(labels, verdicts, scale="ordinal", **kwargs).to_markdown()  # type: ignore[arg-type]


def test_ordinal_markdown_hand_checked(tmp_path: Path) -> None:
    md = hand_card_md(tmp_path)
    assert md.startswith("# Judge card: judge\n")
    assert "- Items: 18 used of 18 labelled" in md
    assert "| Percent agreement (not chance-corrected) | 0.778 |" in md
    assert "| Cohen's kappa | 0.667 |" in md
    assert "| Weighted kappa (quadratic) | 0.833 |" in md
    assert "| Krippendorff's alpha (ordinal) | " in md
    assert "| | Judge 1 | Judge 2 | Judge 3 |" in md
    assert "| Human 1 | 5 | 1 | 0 |" in md and "| Human 3 | 0 | 1 | 5 |" in md
    headings = re.findall(r"^## (.+)$", md, flags=re.M)
    assert headings[:2] == ["Agreement with human labels", "Confusion matrix"]
    assert headings[-1] == "Methods"
    assert md.endswith("\n") and not md.endswith("\n\n")


def test_nominal_markdown_has_no_weighted_row(tmp_path: Path) -> None:
    labels, verdicts = write_scores(tmp_path, ["a", "b", "a", "b"], ["a", "b", "b", "b"])
    md = validate(labels, verdicts, scale="nominal", bootstrap=100).to_markdown()
    assert "Weighted kappa" not in md
    assert "| Krippendorff's alpha (nominal) | " in md


def test_undefined_renders_undefined(tmp_path: Path) -> None:
    labels, verdicts = write_scores(tmp_path, [3] * 6, [3] * 6)
    md = validate(labels, verdicts, scale="ordinal").to_markdown()
    assert "| Cohen's kappa | undefined | undefined | 6 |" in md
    assert "nan" not in md.lower()


def test_large_category_count_omits_matrix_with_note(tmp_path: Path) -> None:
    cats = [f"c{k:02d}" for k in range(13)]
    labels, verdicts = write_scores(tmp_path, cats * 2, cats * 2)
    md = validate(labels, verdicts, scale="nominal", bootstrap=100).to_markdown()
    assert "Confusion matrix omitted: 13 categories (see JSON)." in md
    assert "| Human c00 |" not in md


def test_category_name_with_pipe_is_escaped(tmp_path: Path) -> None:
    labels, verdicts = write_scores(tmp_path, ["a|b", "c", "a|b", "c"], ["a|b", "c", "c", "c"])
    md = validate(labels, verdicts, scale="nominal", bootstrap=100).to_markdown()
    assert "Judge a\\|b" in md and "Human a\\|b" in md
    rows = [line for line in md.splitlines() if line.startswith("| Human ")]
    assert {len(re.findall(r"(?<!\\)\|", row)) for row in rows} == {4}


def test_markdown_is_deterministic(tmp_path: Path) -> None:
    assert hand_card_md(tmp_path, seed=3) == hand_card_md(tmp_path, seed=3)
    assert hand_card_md(tmp_path, seed=3) != hand_card_md(tmp_path, seed=4)
