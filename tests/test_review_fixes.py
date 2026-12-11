import pytest

from judge_checker import validate
from judge_checker.errors import InputError
from judge_checker.stats.categorical import MAX_LEVELS, categorical_agreement


def write(tmp_path, labels: str, verdicts: str):  # type: ignore[no-untyped-def]
    lp, vp = tmp_path / "labels.csv", tmp_path / "verdicts.csv"
    lp.write_text("id,human_label\n" + labels)
    vp.write_text("id,judge_label\n" + verdicts)
    return lp, vp


def test_out_of_scale_judge_value_without_human_label_is_an_error(tmp_path) -> None:  # type: ignore[no-untyped-def]
    lp, vp = write(tmp_path, "a,1\nb,2\nc,3\nd,4\ne,5\nf,\n", "a,1\nb,2\nc,3\nd,4\ne,5\nf,9\n")
    with pytest.raises(InputError, match=r"item 'f'.*--levels"):
        validate(lp, vp, scale="ordinal", levels=(1, 5))


def test_out_of_scale_error_names_the_item(tmp_path) -> None:  # type: ignore[no-untyped-def]
    lp, vp = write(tmp_path, "a,1\nb,2\nc,3\n", "a,1\nb,2\nc,7\n")
    with pytest.raises(InputError, match=r"judge value 7 for item 'c'"):
        validate(lp, vp, scale="ordinal", levels=(1, 5))


def test_huge_inferred_scale_is_rejected_quickly() -> None:
    with pytest.raises(InputError, match=rf"more than {MAX_LEVELS} levels"):
        categorical_agreement([1, 2, 100000], [1, 2, 100000], scale="ordinal", bootstrap=0)


def test_too_many_nominal_categories_are_rejected() -> None:
    codes = list(range(MAX_LEVELS + 1))
    with pytest.raises(InputError, match=r"more than .* levels"):
        categorical_agreement(codes, codes, scale="nominal", bootstrap=0)


def test_largest_allowed_scale_still_works_and_is_deterministic() -> None:
    h = [i % MAX_LEVELS for i in range(400)]
    j = [(i + (i % 3 == 0)) % MAX_LEVELS for i in range(400)]
    a = categorical_agreement(h, j, scale="ordinal", bootstrap=200, seed=1)
    b = categorical_agreement(h, j, scale="ordinal", bootstrap=200, seed=1)
    assert a == b
    assert len(a.levels) == MAX_LEVELS


def test_judge_only_categories_are_warned_about(tmp_path) -> None:  # type: ignore[no-untyped-def]
    lp, vp = write(tmp_path, "a,1.0\nb,2.0\nc,\nd,1.0\n", "a,1\nb,2\nc,1\nd,1\n")
    card = validate(lp, vp, scale="nominal")
    assert any("no human used" in w and "'1'" in w for w in card.agreement.warnings)


def test_levels_must_be_whole_numbers(tmp_path) -> None:  # type: ignore[no-untyped-def]
    lp, vp = write(tmp_path, "a,1\nb,2\n", "a,1\nb,2\n")
    with pytest.raises(InputError, match="levels"):
        validate(lp, vp, scale="ordinal", levels=(1.5, 5))  # type: ignore[arg-type]
    with pytest.raises(InputError, match="levels"):
        validate(lp, vp, scale="ordinal", levels=("1", "5"))  # type: ignore[arg-type]


def test_one_excluded_item_is_singular() -> None:
    res = categorical_agreement([1, 2, 3, float("nan")], [1, 2, 3, 1], scale="ordinal", bootstrap=0)
    assert "1 item with a missing human label was excluded." in res.warnings


def test_single_category_warning_names_weighted_kappa_for_ordinal() -> None:
    res = categorical_agreement([1, 1, 1, 1], [1, 2, 3, 2], scale="ordinal", bootstrap=0)
    assert any("weighted kappa" in w for w in res.warnings)


def test_binary_single_class_warning_unchanged_for_nominal() -> None:
    res = categorical_agreement([1, 1, 1, 1], [1, 2, 3, 2], scale="nominal", bootstrap=0)
    assert not any("weighted kappa" in w for w in res.warnings)


def test_ordinal_large_scale_note_says_levels(tmp_path) -> None:  # type: ignore[no-untyped-def]
    rows = "".join(f"i{n},{n % 13 + 1}\n" for n in range(26))
    lp, vp = write(tmp_path, rows, rows)
    md = validate(lp, vp, scale="ordinal", bootstrap=0).to_markdown()
    assert "Confusion matrix omitted: 13 levels (see JSON)." in md
