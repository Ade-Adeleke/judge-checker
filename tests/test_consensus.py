import numpy as np
import pytest

from judge_checker.errors import InputError
from judge_checker.stats.humans import combine_labels

NAN = float("nan")


def test_majority_of_three() -> None:
    m = [[1, 1, 0], [0, 0, 0], [1, 0, NAN], [NAN, NAN, NAN], [2, 2, 3]]
    c = combine_labels(m)
    assert c.labels[[0, 1, 4]].tolist() == [1, 0, 2]
    assert np.isnan(c.labels[[2, 3]]).all()
    assert (c.n_unlabelled, c.n_no_consensus, c.n_below_min) == (1, 1, 0)
    assert c.n_votes.tolist() == [3, 3, 2, 0, 3]


def test_even_tie_is_no_consensus() -> None:
    c = combine_labels([[1, 0]])
    assert np.isnan(c.labels[0]) and c.n_no_consensus == 1


def test_three_way_ordinal_tie() -> None:
    c = combine_labels([[2, 3, 4]])
    assert np.isnan(c.labels[0]) and c.n_no_consensus == 1


def test_unanimous() -> None:
    c = combine_labels([[1, 1, NAN], [1, 1, 0]], rule="unanimous")
    assert c.labels[0] == 1 and np.isnan(c.labels[1])
    assert c.n_no_consensus == 1


def test_min_labels() -> None:
    c = combine_labels([[1, NAN, NAN], [1, 1, NAN], [NAN, NAN, NAN]], min_labels=2)
    assert np.isnan(c.labels[0]) and c.labels[1] == 1
    assert (c.n_below_min, c.n_unlabelled, c.n_no_consensus) == (1, 1, 0)


def test_single_annotator_is_identity() -> None:
    c = combine_labels([[1], [0], [NAN]])
    assert c.labels[:2].tolist() == [1, 0] and np.isnan(c.labels[2])
    assert (c.n_unlabelled, c.n_no_consensus, c.n_below_min) == (1, 0, 0)


@pytest.mark.parametrize(
    "kwargs", [{"rule": "median"}, {"min_labels": 0}, {"min_labels": True}, {"min_labels": 1.5}]
)
def test_bad_options(kwargs: dict[str, object]) -> None:
    with pytest.raises(InputError):
        combine_labels([[1, 0]], **kwargs)  # type: ignore[arg-type]
