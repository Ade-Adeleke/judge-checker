"""The DeepEval adapter, on synthetic test runs in the shape DeepEval 4.3.7 writes."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from judge_checker import validate
from judge_checker.adapters.deepeval import DeepEvalResults, load_deepeval
from judge_checker.errors import InputError

JUDGE = "Correctness [GEval]"
OTHER = "Answer Relevancy"


def result(name: str, success: bool | None, score: float | None, **fields: Any) -> dict[str, Any]:
    """One metric result. DeepEval leaves out every field that is None."""
    data = {"name": name, "threshold": 0.5, "success": success, "score": score}
    data = {**data, "reason": f"Score {score}", "strictMode": False, "flaky": False, **fields}
    return {key: value for key, value in data.items() if value is not None}


def passed() -> dict[str, Any]:
    return result(JUDGE, True, 0.8)


def failed() -> dict[str, Any]:
    return result(JUDGE, False, 0.2)


def errored() -> dict[str, Any]:
    """A failed judge call, as create_metric_data() stores it: not successful, no score."""
    return result(JUDGE, False, None, reason=None, error="RateLimitError: try again")


def case(order: int, *metrics: dict[str, Any], **fields: Any) -> dict[str, Any]:
    """One test case. As in DeepEval, metrics on the trace are stored there a second time."""
    data = {
        "name": f"test_case_{order}",
        "input": f"Question {order}",
        "actualOutput": f"Reply {order}",
        "expectedOutput": f"Answer {order}",
        "success": all(m.get("success", True) for m in metrics),
        "metricsData": list(metrics),
        "order": order,
        "trace": {"uuid": "t", "metricsData": list(metrics), "llmSpans": [span()]},
        **fields,
    }
    return {key: value for key, value in data.items() if value is not None}


def span() -> dict[str, Any]:
    return {"uuid": "s", "type": "llm", "metricsData": [failed()]}


# The human's verdict on test cases 0 to 9, the ones the judge passed or failed.
HUMAN = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]


def qa_run() -> list[dict[str, Any]]:
    """Fifteen test cases; the judge gave ten of them a verdict.

    Human pass: the judge passes 4 and fails 1. Human fail: it passes 2 and fails 3. A second
    metric fails test cases 0 and 1, so their overall result is a fail.
    """
    return [
        case(0, passed(), result(OTHER, False, 0.1)),
        case(1, result(OTHER, False, 0.1), passed()),
        case(2, passed()),
        case(3, passed(), result(OTHER, True, 0.9)),
        case(4, failed()),
        case(5, passed()),
        case(6, passed()),
        case(7, failed()),
        case(8, failed()),
        case(9, failed()),
        case(10, errored()),
        case(11, result(JUDGE, None, 0.9, threshold=None)),
        case(12, result(JUDGE, False, None)),
        case(13, result(OTHER, True, 0.9)),
        case(14, passed(), failed()),
    ]


def write(path: Path, cases: list[Any], conversations: list[Any] | None = None) -> Path:
    run = {
        "testCases": cases,
        "conversationalTestCases": conversations or [],
        "metricsScores": [],
        "testPassed": 0,
        "testFailed": 0,
        "runDuration": 1.5,
        "official": False,
    }
    path.write_text(json.dumps(run), encoding="utf-8")
    return path


def load(tmp_path: Path, cases: list[Any], **options: Any) -> DeepEvalResults:
    return load_deepeval(write(tmp_path / "test_run.json", cases), **options)


def test_a_filled_in_labels_file_makes_a_judge_card(tmp_path: Path) -> None:
    # By hand: 7 of 10 agree; the human passes 5 of 10 and the judge 6 of 10, so chance agreement
    # is (5*6 + 5*4)/100 = 1/2 and kappa = (7/10 - 1/2) / (1 - 1/2) = 2/5.
    results = load(tmp_path, qa_run(), metric=JUDGE)
    labels_path, verdicts_path = results.save(tmp_path / "judge")
    rows = [json.loads(line) for line in labels_path.read_text().splitlines()]
    assert rows == [{"id": f"test-case-{i}", "human_label": None} for i in range(10)]
    filled = [{**row, "human_label": label} for row, label in zip(rows, HUMAN, strict=True)]
    labels_path.write_text("".join(json.dumps(row) + "\n" for row in filled))

    card = validate(labels_path, verdicts_path)
    matrix = card.agreement.confusion
    assert (matrix.tp, matrix.fn, matrix.fp, matrix.tn) == (4, 1, 2, 3)
    assert card.agreement.cohen_kappa.value == pytest.approx(0.4)


def test_every_test_case_is_counted_once(tmp_path: Path) -> None:
    results = load(tmp_path, qa_run(), metric=JUDGE)
    assert [v.label for v in results.verdicts] == [1, 1, 1, 1, 0, 1, 1, 0, 0, 0]
    assert results.judge_errors == ["test-case-10"]
    assert results.no_verdict == ["test-case-11", "test-case-12"]
    assert results.not_run == ["test-case-13"]
    assert results.several_judges == ["test-case-14"]
    assert (
        [i.id for i in results.items] == results.labels.ids == [f"test-case-{i}" for i in range(10)]
    )
    assert np.isnan(results.labels.matrix).all()


def test_saving_again_does_not_overwrite_labels(tmp_path: Path) -> None:
    results = load(tmp_path, [case(0, passed())])
    labels_path, _ = results.save(tmp_path)
    labels_path.write_text('{"id": "test-case-0", "human_label": 1}\n')
    with pytest.raises(InputError, match="already exists and may hold your labels"):
        results.save(tmp_path)
    assert '"human_label": 1' in labels_path.read_text()


@pytest.mark.parametrize(
    ("score", "threshold", "strict", "success"),
    [
        (0.0, 0.5, False, True),  # Hallucination before 4.2.0: lower is better
        (0.9, 0.5, False, False),
        (0.5, 0.5, False, True),
        (0.0, 0.0, True, True),  # strict mode before 4.2.0
        (0.0, 1.0, True, False),  # strict mode since 4.2.0
    ],
)
def test_the_recorded_result_is_used_not_the_score(
    tmp_path: Path, score: float, threshold: float, strict: bool, success: bool
) -> None:
    metric = result("Hallucination", success, score, threshold=threshold, strictMode=strict)
    results = load(tmp_path, [case(0, metric)])
    assert [(v.label, v.judge_id) for v in results.verdicts] == [(int(success), "Hallucination")]


def test_a_flaky_metric_still_has_a_verdict(tmp_path: Path) -> None:
    # A flaky metric does not decide the test case, so the overall result is a pass.
    results = load(tmp_path, [case(0, result(JUDGE, False, 0.2, flaky=True), success=True)])
    assert [v.label for v in results.verdicts] == [0]


def test_errors_and_missing_scores_are_not_verdicts(tmp_path: Path) -> None:
    cases = [
        case(0, passed()),
        # With no threshold an error has no success either.
        case(1, result(JUDGE, None, None, threshold=None, error="Timed out")),
        case(2, result(JUDGE, False, 0.2, error="")),
        case(3, result(JUDGE, False, float("nan"))),
        case(4, {"name": JUDGE, "success": None, "score": None, "error": None}),
        case(5, metricsData=None),  # nothing ran, although the test case says it passed
    ]
    results = load(tmp_path, cases)
    assert [v.item_id for v in results.verdicts] == ["test-case-0"]
    assert results.judge_errors == ["test-case-1", "test-case-2"]
    assert results.no_verdict == ["test-case-3", "test-case-4"]
    assert results.not_run == ["test-case-5"]


def test_a_missing_output_is_flagged(tmp_path: Path) -> None:
    cases = [case(0, passed(), actualOutput=None), case(1, passed(), actualOutput="")]
    results = load(tmp_path, cases)
    assert results.no_output == ["test-case-0"]
    assert [i.output for i in results.items] == ["", ""]
    assert len(results.verdicts) == 2


def test_items_do_not_show_the_verdict(tmp_path: Path) -> None:
    fields = {"retrievalContext": ["Doc"], "metadata": {"topic": "geography"}}
    results = load(tmp_path, [case(0, passed(), **fields)])
    item = results.items[0]
    assert (item.input, item.output, item.reference) == ("Question 0", "Reply 0", "Answer 0")
    assert item.metadata == {
        "name": "test_case_0",
        "retrieval_context": ["Doc"],
        "metadata": {"topic": "geography"},
    }
    assert results.verdicts[0].raw == "Score 0.8"


def test_conversations_are_items_of_their_own(tmp_path: Path) -> None:
    turns = [
        {"role": "user", "content": "Hi", "order": 0},
        {"role": "assistant", "content": "Hello", "order": 1},
    ]
    chat = {
        "name": "conversational_test_case_0",
        "success": True,
        "metricsData": [failed()],
        "turns": turns,
        "order": 0,
        "scenario": "A greeting",
        "expectedOutcome": "A reply",
    }
    empty = {**chat, "order": 1, "turns": []}
    path = write(tmp_path / "run.json", [case(0, passed())], [chat, empty])
    results = load_deepeval(path)
    assert [(v.item_id, v.label) for v in results.verdicts] == [
        ("test-case-0", 1),
        ("conversation-0", 0),
        ("conversation-1", 0),
    ]
    item = results.items[1]
    assert (item.input, item.reference) == ("A greeting", "A reply")
    assert item.output == "user: Hi\n\nassistant: Hello"
    assert results.no_output == ["conversation-1"]


def test_choosing_the_metric(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="several metrics.*'Answer Relevancy', 'Correctness"):
        load(tmp_path, qa_run())
    with pytest.raises(InputError, match="no metric named 'Correctness'; metrics found"):
        load(tmp_path, qa_run(), metric="Correctness")
    assert [v.label for v in load(tmp_path, qa_run(), metric=OTHER).verdicts] == [0, 0, 1, 1]


def test_a_run_wrapped_in_a_key(tmp_path: Path) -> None:
    path = tmp_path / ".latest_test_run.json"
    path.write_text(json.dumps({"testRunData": {"testCases": [case(0, passed())]}}))
    assert [v.label for v in load_deepeval(path).verdicts] == [1]


def test_every_judge_call_failed_is_reported(tmp_path: Path) -> None:
    results = load(tmp_path, [case(0, errored())])
    assert (results.verdicts, results.judge_errors) == ([], ["test-case-0"])
    assert results.labels.matrix.shape == (0, 1)


@pytest.mark.parametrize(
    ("cases", "message"),
    [
        ([], "no test cases"),
        (["x"], "must be objects"),
        ([case(0)], "no test case has a metric result"),
        ([case(0, result(JUDGE, None, 0.9, threshold=None))], "never passed or failed"),
        ([case(0, passed()), case(0, passed())], "test-case-0: this test case appears twice"),
        ([{**case(0, passed()), "order": None}], "has no order"),
        ([case(0, {**passed(), "success": "yes"})], "success='yes'; expected true or false"),
    ],
)
def test_bad_test_runs_are_errors(tmp_path: Path, cases: list[Any], message: str) -> None:
    with pytest.raises(InputError, match=message):
        load(tmp_path, cases)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"{", "line 1: invalid JSON"),
        (b"[]", "not a DeepEval test run"),
        (b'{"testRunLink": "x"}', "not a DeepEval test run"),
        (b"\xff", "not valid Unicode"),
        (b'{"testCases": [{"input": "\\ud800"}]}', "not valid Unicode"),
        (b"SQLite format 3\0rest", "SQLite store; export one test run"),
    ],
)
def test_bad_files_are_errors(tmp_path: Path, content: bytes, message: str) -> None:
    path = tmp_path / "test_run.json"
    path.write_bytes(content)
    with pytest.raises(InputError, match=message):
        load_deepeval(path)


def test_missing_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="file not found"):
        load_deepeval(tmp_path / "none.json")
