"""The Promptfoo adapter, on synthetic exports in the shapes Promptfoo 0.128.0 writes."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from judge_checker import align_verdicts, binary_agreement, validate
from judge_checker.adapters.promptfoo import PromptfooResults, load_promptfoo
from judge_checker.errors import InputError

RUBRIC = "The reply answers the customer's question and is polite"
PROVIDERS = ["openai:gpt-4.1-mini", "anthropic:messages:claude-haiku-4-5"]
PROMPTS = ["Reply briefly: {{question}}", "Reply warmly: {{question}}"]
QUESTIONS = ["Where is my order?", "Can I get a refund?", "Can I get a refund?"]


def judged(passed: bool, kind: str = "llm-rubric", **assertion: Any) -> dict[str, Any]:
    return {
        "pass": passed,
        "score": float(passed),
        "reason": "Answers politely" if passed else "Does not answer the question",
        "assertion": {"type": kind, "value": RUBRIC, **assertion},
    }


def latency(passed: bool) -> dict[str, Any]:
    reason = "Assertion passed" if passed else "Latency 5794ms is greater than threshold 3000ms"
    assertion = {"type": "latency", "threshold": 3000}
    return {"pass": passed, "score": float(passed), "reason": reason, "assertion": assertion}


def grader_error() -> dict[str, Any]:
    failed = judged(False)
    return {**failed, "reason": "429 Too Many Requests", "metadata": {"graderError": True}}


def row(
    test: int, prompt: int, components: list[dict[str, Any]], human: bool | None = None
) -> dict[str, Any]:
    """One result as Promptfoo stores it. A manual rating overrides the overall result."""
    overall = all(c["pass"] for c in components)
    result: dict[str, Any] = {
        "id": f"00000000-0000-4000-8000-{test:06d}{prompt:06d}",
        "testIdx": test,
        "promptIdx": prompt,
        "provider": {"id": PROVIDERS[prompt // 2], "label": ""},
        "prompt": {
            "raw": PROMPTS[prompt % 2].replace("{{question}}", QUESTIONS[test]),
            "label": PROMPTS[prompt % 2],
        },
        "vars": {"question": QUESTIONS[test]},
        "testCase": {"vars": {"question": QUESTIONS[test]}, "assert": []},
        "response": {"output": f"Reply {test}.{prompt}"},
        "failureReason": 0 if overall else 1,
    }
    if not overall:
        result["error"] = next(c["reason"] for c in components if not c["pass"])
    reason = "All assertions passed" if overall else result["error"]
    if human is not None:
        overall = human
        reason = "Manual result (overrides all other grading results)"
        rating = {"pass": human, "score": float(human), "reason": reason}
        components = [*components, {**rating, "assertion": {"type": "human"}}]
    result["success"], result["score"] = overall, float(overall)
    result["gradingResult"] = {
        "pass": overall,
        "score": float(overall),
        "reason": reason,
        "componentResults": components,
    }
    if test > 0:
        result["repeatGroupId"], result["repeatIndex"] = "test-1-vars-0", test - 1
    return result


def errored(test: int, prompt: int) -> dict[str, Any]:
    result = row(test, prompt, [])
    result.update(success=False, score=0, failureReason=2, error="503 Service Unavailable")
    result.update(gradingResult=None, response={"error": "503 Service Unavailable"})
    return result


def support_eval() -> list[dict[str, Any]]:
    """Two providers by two prompts, on one test and one test repeated twice.

    Seven rows have a verdict and a rating. Human pass: judge passes 2 and fails 1. Human
    fail: judge passes 2 and fails 2.
    """
    return [
        row(0, 0, [judged(True), latency(True)], human=True),
        row(0, 1, [judged(True), latency(True)], human=False),
        row(0, 2, [judged(False), latency(True)], human=True),
        row(0, 3, [judged(False), latency(True)], human=False),
        row(1, 0, [judged(True), latency(False)], human=True),
        row(1, 1, [judged(True), latency(True)], human=False),
        row(1, 2, [judged(True), latency(True)]),
        errored(1, 3),
        row(2, 0, [judged(False), latency(False)], human=False),
        row(2, 1, [grader_error(), latency(True)], human=True),
        row(2, 2, [judged(True, weight=0), latency(True)], human=False),
        row(2, 3, [judged(True), judged(False)], human=True),
    ]


def write_json(path: Path, rows: list[dict[str, Any]]) -> Path:
    export = {
        "evalId": "eval-abc-2026-12-22T10:00:00",
        "results": {"version": 3, "prompts": [], "results": rows, "stats": {}},
        "config": {},
        "shareableUrl": None,
        "metadata": {"promptfooVersion": "0.128.0"},
    }
    path.write_text(json.dumps(export, indent=2), encoding="utf-8")
    return path


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path = path.with_suffix(".jsonl")
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def write_table(path: Path, rows: list[dict[str, Any]]) -> Path:
    """The web viewer's download: a row per test, a cell per prompt, null where none ran."""
    body = []
    for test in sorted({r["testIdx"] for r in rows}):
        cells: list[dict[str, Any] | None] = [None] * 4
        for r in rows:
            if r["testIdx"] == test:
                cell = {k: v for k, v in r.items() if k not in ("vars", "testIdx", "promptIdx")}
                cell.update(prompt=r["prompt"]["raw"], provider=r["provider"]["id"])
                cell.update(text=r["response"].get("output", ""), **{"pass": r["success"]})
                cells[r["promptIdx"]] = cell
        body.append({"testIdx": test, "vars": [QUESTIONS[test]], "outputs": cells})
    table = {"head": {"prompts": [], "vars": ["question"]}, "body": body}
    path.write_text(json.dumps(table), encoding="utf-8")
    return path


WRITERS = [write_json, write_jsonl, write_table]


def load_rows(tmp_path: Path, rows: list[dict[str, Any]], **options: Any) -> PromptfooResults:
    return load_promptfoo(write_json(tmp_path / "results.json", rows), **options)


@pytest.mark.parametrize("write", WRITERS)
def test_agreement_uses_the_judges_own_verdict(tmp_path: Path, write: Any) -> None:
    # The overall result equals the human's on every rated row, so reading it instead of the
    # judge's assertion would give perfect agreement. By hand: 4 of 7 agree; the human passes
    # 3 of 7 and the judge 4 of 7, so chance agreement is (3*4 + 4*3)/49 = 24/49 and
    # kappa = (28/49 - 24/49) / (1 - 24/49) = 4/25.
    results = load_promptfoo(write(tmp_path / "results.json", support_eval()))
    judge = align_verdicts(results.labels, results.verdicts)
    agreement = binary_agreement(results.labels.matrix[:, 0], judge)
    matrix = agreement.confusion
    assert (matrix.tp, matrix.fn, matrix.fp, matrix.tn) == (2, 1, 2, 2)
    assert matrix.n_excluded == 1
    assert agreement.percent_agreement.value == pytest.approx(4 / 7)
    assert agreement.cohen_kappa.value == pytest.approx(0.16)


@pytest.mark.parametrize("write", WRITERS)
def test_every_row_is_counted_once(tmp_path: Path, write: Any) -> None:
    results = load_promptfoo(write(tmp_path / "results.json", support_eval()))
    assert results.unrated == ["test-1-prompt-2"]
    assert results.errored == ["test-1-prompt-3"]
    assert results.judge_errors == ["test-2-prompt-1"]
    assert results.no_verdict == ["test-2-prompt-2"]
    assert results.several_judges == ["test-2-prompt-3"]
    assert results.n_rated == 7
    assert len(results.items) == len(results.verdicts) == results.labels.n_items == 8


@pytest.mark.parametrize("write", WRITERS)
def test_items_keep_provider_prompt_and_repeat_apart(tmp_path: Path, write: Any) -> None:
    items = {i.id: i for i in load_promptfoo(write(tmp_path / "r.json", support_eval())).items}
    first, second = items["test-1-prompt-0"], items["test-2-prompt-0"]
    assert first.input == second.input == "Reply briefly: Can I get a refund?"
    assert (first.output, second.output) == ("Reply 1.0", "Reply 2.0")
    assert first.metadata == {
        "provider": "openai:gpt-4.1-mini",
        "vars": {"question": "Can I get a refund?"},
        "repeat_group": "test-1-vars-0",
        "repeat_index": 0,
    }
    assert second.metadata["repeat_index"] == 1
    assert items["test-0-prompt-2"].metadata["provider"] == PROVIDERS[1]
    assert items["test-0-prompt-1"].input == "Reply warmly: Where is my order?"


def test_saved_files_make_a_judge_card(tmp_path: Path) -> None:
    results = load_rows(tmp_path, support_eval())
    card = validate(*results.save(tmp_path / "judge"))
    assert card.agreement.cohen_kappa.value == pytest.approx(0.16)
    assert card.judge_id == "llm-rubric"
    assert card.agreement.confusion.n_excluded == 1


def test_an_unrated_failure_is_missing_not_fail(tmp_path: Path) -> None:
    # Changing only the score or the comment in the viewer adds no "human" assertion result.
    scored = row(0, 0, [judged(False)])
    scored["score"] = scored["gradingResult"]["score"] = 0.9
    scored["gradingResult"]["comment"] = "Close enough"
    results = load_rows(tmp_path, [scored])
    assert np.isnan(results.labels.matrix[0, 0])
    assert results.verdicts[0].label == 0
    assert results.unrated == ["test-0-prompt-0"]


def test_metric_chooses_between_several_judges(tmp_path: Path) -> None:
    components = [judged(True, metric="tone"), judged(False, metric="accuracy")]
    rows = [row(0, 0, components, human=True)]
    assert load_rows(tmp_path, rows).several_judges == ["test-0-prompt-0"]
    verdict = load_rows(tmp_path, rows, metric="accuracy").verdicts[0]
    assert (verdict.label, verdict.judge_id) == (0, "accuracy")


def test_assertion_type_and_its_negated_form(tmp_path: Path) -> None:
    rows = [
        row(0, 0, [judged(True), judged(False, "g-eval")], human=True),
        row(0, 1, [judged(True), judged(True, "not-g-eval")], human=True),
    ]
    results = load_rows(tmp_path, rows, assertion_type="g-eval")
    assert [v.label for v in results.verdicts] == [0, 1]
    both = [row(0, 0, [judged(True), judged(True, "not-llm-rubric")])]
    assert load_rows(tmp_path, both).several_judges == ["test-0-prompt-0"]


def test_assert_set_is_read_once(tmp_path: Path) -> None:
    # Promptfoo lists the set, with its members nested, and then each member again.
    members = [judged(False), latency(True)]
    group = {"pass": False, "score": 0.5, "reason": "Rude", "componentResults": members}
    results = load_rows(tmp_path, [row(0, 0, [group, *members], human=True)])
    assert results.several_judges == []
    assert results.verdicts[0].label == 0


def test_a_rating_does_not_hide_a_judge_error_or_a_failed_call(tmp_path: Path) -> None:
    weightless = {**grader_error(), "pass": True}
    weightless["assertion"] = {**weightless["assertion"], "weight": 0}
    rated_error = {**row(0, 1, [judged(True)], human=True), "failureReason": 2}
    results = load_rows(tmp_path, [row(0, 0, [weightless], human=True), rated_error])
    assert results.judge_errors == ["test-0-prompt-0"]
    assert results.errored == ["test-0-prompt-1"]
    assert results.verdicts == []


def test_rows_without_grades_and_structured_output(tmp_path: Path) -> None:
    ungraded = {**row(0, 0, []), "gradingResult": None}
    structured = row(0, 1, [judged(True)], human=True)
    structured["response"]["output"] = {"reply": "Está en camino"}
    structured["gradingResult"]["componentResults"][:0] = [None, {"pass": True, "assertion": None}]
    results = load_rows(tmp_path, [ungraded, structured])
    assert results.no_verdict == ["test-0-prompt-0"]
    assert results.items[0].output == '{"reply": "Está en camino"}'


def labelled(test: int, prompt: int, components: list[dict[str, Any]], label: Any) -> Any:
    """A row whose test has the human label in its metadata, as Promptfoo's judge guide does."""
    result = row(test, prompt, components)
    result["testCase"]["metadata"] = {"split": "golden", "expected_label": label}
    result["response"]["output"] = f"Fixed answer {test}"  # the guide's echo provider
    # A provider can overwrite this copy, so it must not be read.
    result["metadata"] = {"expected_label": "from the provider"}
    return result


@pytest.mark.parametrize("write", WRITERS)
def test_labels_from_test_metadata(tmp_path: Path, write: Any) -> None:
    unlabelled = labelled(2, 0, [judged(True)], None)
    del unlabelled["testCase"]["metadata"]["expected_label"]
    rows = [
        labelled(0, 0, [judged(True)], "fail"),
        labelled(1, 0, [judged(False)], "Pass"),
        unlabelled,
    ]
    path = write(tmp_path / "results.json", rows)
    results = load_promptfoo(path, human="expected_label")
    assert [v.label for v in results.verdicts] == [1, 0, 1]
    np.testing.assert_array_equal(results.labels.matrix[:, 0], [0, 1, np.nan])
    assert results.unrated == ["test-2-prompt-0"]
    assert results.n_rated == 2
    assert load_promptfoo(path).n_rated == 0  # without `human`, only manual ratings count


def test_metadata_labels_replace_manual_ratings(tmp_path: Path) -> None:
    rated = labelled(0, 0, [judged(True), judged(True, "human"), judged(True, "human")], False)
    results = load_rows(tmp_path, [rated], human="expected_label")
    assert results.labels.matrix.tolist() == [[0.0]]


def test_metadata_labels_do_not_hide_a_row_without_a_verdict(tmp_path: Path) -> None:
    failed = labelled(0, 1, [], "pass")
    failed["failureReason"] = 2
    rows = [labelled(0, 0, [grader_error()], "pass"), failed]
    results = load_rows(tmp_path, rows, human="expected_label")
    assert (results.judge_errors, results.errored) == (["test-0-prompt-0"], ["test-0-prompt-1"])
    assert results.labels.n_items == 0


def test_one_metadata_label_cannot_cover_different_outputs(tmp_path: Path) -> None:
    same = [labelled(0, 0, [judged(True)], "pass"), labelled(0, 1, [judged(False)], "pass")]
    assert load_rows(tmp_path, same, human="expected_label").n_rated == 2
    providers = [same[0], {**same[1], "response": {"output": "Another answer"}}]
    # Repeats of one test have their own testIdx and share a repeatGroupId.
    repeats = [labelled(1, 0, [judged(True)], "pass"), labelled(2, 0, [judged(True)], "pass")]
    for rows, ids in [
        (providers, "test-0-prompt-0 and test-0-prompt-1"),
        (repeats, "test-1-prompt-0 and test-2-prompt-0"),
    ]:
        with pytest.raises(InputError, match=f"{ids} .*different outputs"):
            load_rows(tmp_path, rows, human="expected_label")
    for r in repeats:
        r["testCase"]["metadata"] = {"other": 1}
    # Without a label there is nothing to misapply.
    rows = [labelled(0, 0, [judged(True)], "pass"), *repeats]
    assert load_rows(tmp_path, rows, human="expected_label").n_rated == 1


def test_bad_metadata_labels_are_errors(tmp_path: Path) -> None:
    rows = [labelled(0, 0, [judged(True)], "good")]
    with pytest.raises(InputError, match="test-0-prompt-0 metadata 'expected_label': label 'good'"):
        load_rows(tmp_path, rows, human="expected_label")
    with pytest.raises(InputError, match=r"no test has 'label' .*found: expected_label, split\)"):
        load_rows(tmp_path, rows, human="label")


def test_every_row_errored_is_reported(tmp_path: Path) -> None:
    results = load_rows(tmp_path, [errored(0, 0), errored(0, 1)])
    assert results.errored == ["test-0-prompt-0", "test-0-prompt-1"]
    assert results.n_rated == 0


def test_bad_rows_are_errors(tmp_path: Path) -> None:
    good = row(0, 0, [judged(True)], human=True)
    not_bool = row(0, 0, [{**judged(True), "pass": "true"}])
    twice = row(0, 0, [judged(True)], human=True)
    twice["gradingResult"]["componentResults"].append(judged(False, "human"))
    old = {k: v for k, v in good.items() if k != "testIdx"}
    for rows, message in [
        ([good, good], "test-0-prompt-0: this test and prompt appear twice"),
        ([not_bool], "judge assertion has pass='true'"),
        ([twice], "2 manual ratings"),
        ([old], "no testIdx"),
        ([], "no results"),
        ([row(0, 0, [latency(True)], human=True)], r"no 'llm-rubric' .*types found: latency\)"),
    ]:
        with pytest.raises(InputError, match=message):
            load_rows(tmp_path, rows)


@pytest.mark.parametrize(
    ("file", "text", "message"),
    [
        ("r.json", "{", "line 1: invalid JSON"),
        ("r.json", "[]", "not a Promptfoo export"),
        ("r.json", '{"results": {"results": [1]}}', "not a Promptfoo export"),
        ("r.json", '{"results": {"results": [{"error": "\\ud800"}]}}', "not valid Unicode"),
        ("r.csv", "a,b\n", "unsupported file type"),
    ],
)
def test_bad_files_are_errors(tmp_path: Path, file: str, text: str, message: str) -> None:
    (tmp_path / file).write_text(text, encoding="utf-8")
    with pytest.raises(InputError, match=message):
        load_promptfoo(tmp_path / file)
    with pytest.raises(InputError, match="file not found"):
        load_promptfoo(tmp_path / "missing.json")
