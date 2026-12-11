import numpy as np
import pytest

from judge_checker import InputError
from judge_checker.stats.agreement import confusion_matrix


def table_arrays(tp: int, fn: int, fp: int, tn: int) -> tuple[np.ndarray, np.ndarray]:
    human = np.array([1] * tp + [1] * fn + [0] * fp + [0] * tn, dtype=float)
    judge = np.array([1] * tp + [0] * fn + [1] * fp + [0] * tn, dtype=float)
    return human, judge


def test_hand_worked_table() -> None:
    cm = confusion_matrix(*table_arrays(40, 10, 20, 30))
    assert (cm.tp, cm.fn, cm.fp, cm.tn) == (40, 10, 20, 30)
    assert (cm.n, cm.n_human_pass, cm.n_human_fail, cm.n_judge_pass) == (100, 50, 50, 60)


def test_nan_human_labels_are_excluded_and_counted() -> None:
    human, judge = table_arrays(4, 1, 2, 3)
    human = np.concatenate([human, [np.nan] * 3])
    judge = np.concatenate([judge, [1.0, 0.0, 1.0]])
    cm = confusion_matrix(human, judge)
    assert (cm.tp, cm.fn, cm.fp, cm.tn) == (4, 1, 2, 3)
    assert cm.n_excluded == 3


def test_nan_judge_label_errors() -> None:
    with pytest.raises(InputError, match="judge"):
        confusion_matrix([1, 0], [1, np.nan])


def test_length_mismatch_message_has_both_lengths() -> None:
    with pytest.raises(InputError, match=r"3.*2|2.*3"):
        confusion_matrix([1, 0, 1], [1, 0])


def test_off_scale_value_names_index() -> None:
    with pytest.raises(InputError) as exc:
        confusion_matrix([1, 0, 1, 0, 1], [1, 0, 1, 0, 2.0])
    assert "4" in str(exc.value) and "2" in str(exc.value)


def test_all_human_missing_errors() -> None:
    with pytest.raises(InputError, match="missing"):
        confusion_matrix([np.nan, np.nan], [1, 0])


def test_two_dimensional_input_errors() -> None:
    with pytest.raises(InputError, match="1-D"):
        confusion_matrix(np.ones((2, 2)), np.ones((2, 2)))


def test_accepts_lists_and_ints() -> None:
    cm = confusion_matrix([1, 1, 0, 0], [1, 0, 0, 0])
    assert (cm.tp, cm.fn, cm.fp, cm.tn) == (1, 1, 0, 2)
