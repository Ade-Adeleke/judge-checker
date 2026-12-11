from pathlib import Path

from judge_checker import validate
from tests.test_validate_multi import ROWS, write


def card_md(tmp_path: Path) -> str:
    labels, verdicts = write(tmp_path, ROWS)
    return validate(labels, verdicts).to_markdown()


def test_human_section_present_with_numbers(tmp_path: Path) -> None:
    md = card_md(tmp_path)
    assert "## Human agreement" in md
    assert "| Fleiss' kappa | " in md
    assert "| Krippendorff's alpha (nominal) | " in md
    assert "| Human ceiling (mean leave-one-annotator-out Cohen's kappa) | " in md
    assert "| a | " in md and "| b | " in md and "| c | " in md
    assert "Judge kappa" in md and "human ceiling" in md
    assert "(annotator: consensus (majority of 3 annotators: a, b, c))" in md
    assert "human agreement bootstrap percentile, 1000 resamples" in md
    assert "nan" not in md.lower()


def test_undefined_human_stats_render_undefined(tmp_path: Path) -> None:
    rows = [(f"i{i}", "1", "", "", "1") for i in range(3)]
    rows += [(f"j{i}", "", "0", "", "0") for i in range(3)]
    rows += [(f"k{i}", "", "", "1", "1") for i in range(3)]
    labels, verdicts = write(tmp_path, rows)
    md = validate(labels, verdicts).to_markdown()
    assert "| Fleiss' kappa | undefined | undefined | 0 |" in md
    assert "nan" not in md.lower()


def test_single_annotator_markdown_has_no_human_section(tmp_path: Path) -> None:
    labels, verdicts = write(
        tmp_path, [(r[0], r[1], r[4]) for r in ROWS], header="id,human_label\n"
    )
    assert "Human agreement" not in validate(labels, verdicts).to_markdown()


def test_items_line_accounts_for_every_excluded_item(tmp_path: Path) -> None:
    md = card_md(tmp_path)
    assert (
        "- Items: 6 used of 8 labelled "
        "(1 excluded: missing human label; 1 excluded: no consensus label)"
    ) in md


def test_markdown_compares_like_for_like(tmp_path: Path) -> None:
    md = card_md(tmp_path)
    assert "Judge against the same leave-one-annotator-out consensuses" in md
