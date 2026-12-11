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
