"""The MLflow adapter, on synthetic traces in the shape MLflow 3.19.0 exports."""

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from judge_checker import align_verdicts, binary_agreement, validate
from judge_checker.adapters.mlflow import MlflowResults, load_mlflow
from judge_checker.errors import InputError

JUDGE = "correctness"
CREATED, LATER = "2026-12-23T10:00:00.120Z", "2026-12-23T11:00:00Z"
ROOT, STEP = "8871b54964c1cddb", "00f067aa0ba902b7"
ERROR = {"error_code": "SCORER_ERROR", "error_message": "rate limit", "stack_trace": "..."}


def assessment(name: str, source: str, who: str, kind: dict[str, Any], **fields: Any) -> Any:
    return {
        "assessment_name": name,
        "source": {"source_type": source, "source_id": who},
        "create_time": CREATED,
        "last_update_time": CREATED,
        **kind,
        "valid": True,
        **fields,
    }


def judged(value: Any, run: str = "run-1", **fields: Any) -> dict[str, Any]:
    """The judge's feedback, as mlflow.genai.evaluate() logs it: on the root span."""
    fields = {"assessment_id": "a-judge", "rationale": f"Because {value}", **fields}
    meta = {"mlflow.assessment.sourceRunId": run}
    fields = {"span_id": ROOT, "metadata": meta, **fields}
    return assessment(JUDGE, "LLM_JUDGE", "openai:/m", {"feedback": {"value": value}}, **fields)


def failed(**fields: Any) -> dict[str, Any]:
    """A judge that raised: MLflow logs it with the source type CODE and the scorer's name."""
    result = judged(None, **fields)
    result["source"] = {"source_type": "CODE", "source_id": JUDGE}
    return {**result, "feedback": {"value": None, "error": ERROR}}


def rated(value: Any, who: str = "alice", name: str = JUDGE, **fields: Any) -> dict[str, Any]:
    return assessment(name, "HUMAN", who, {"feedback": {"value": value}}, **fields)


def replaced(value: Any, by: Any, who: str = "bob") -> list[dict[str, Any]]:
    """The judge's feedback, edited by a person in the UI, which copies the judge's metadata."""
    old = judged(value, valid=False)
    new = rated(by, who, overrides="a-judge", span_id=ROOT, metadata=old["metadata"])
    return [new, old]


def trace(name: str | int, *assessments: dict[str, Any], **info: Any) -> dict[str, Any]:
    """One trace, with a code check that passes and an expected answer logged as HUMAN."""
    check = assessment("has_text", "CODE", "has_text", {"feedback": {"value": True}})
    answer = assessment("expected_response", "HUMAN", "me", {"expectation": {"value": "Expected"}})
    attributes = {
        "mlflow.spanInputs": json.dumps({"question": f"Question {name}"}),
        "mlflow.spanOutputs": json.dumps(f"Reply {name}"),
    }
    spans = [
        span(STEP, ROOT, {"mlflow.spanOutputs": '"A step"'}),
        span(ROOT, None, attributes),
    ]
    info = {"state": "OK", "tags": {"mlflow.traceName": "root", "topic": "geography"}, **info}
    info = {"trace_id": f"tr-{name}", "assessments": [check, answer, *assessments], **info}
    return {"info": info, "data": {"spans": spans}}


def span(span_id: str, parent: str | None, attributes: dict[str, str]) -> dict[str, Any]:
    ids = [i and base64.b64encode(bytes.fromhex(i)).decode() for i in (span_id, parent)]
    return {"span_id": ids[0], "parent_span_id": ids[1], "attributes": attributes}


def qa_run() -> list[dict[str, Any]]:
    """Sixteen traces; the judge gave eleven a verdict and alice rated ten of those.

    Alice passes: the judge passes 3 and fails 1. Alice fails: it passes 1 and fails 5. Bob then
    replaced both of the judge's mistakes.
    """
    return [
        trace(0, judged("yes"), rated(True)),
        trace(1, rated("yes"), judged("yes")),
        trace(2, judged(True), rated(True)),
        trace(3, *replaced("no", by=True), rated(True)),
        trace(4, *replaced("yes", by="no"), rated(False)),
        trace(5, judged("no"), rated(False)),
        trace(6, judged("No "), rated("no")),
        trace(7, judged(False), rated(False)),
        trace(8, judged("no"), rated(False)),
        trace(
            9,
            judged("no"),
            rated(True, assessment_id="a-old", valid=False),
            rated(False, assessment_id="a-new", overrides="a-old"),
        ),
        trace(10, judged("yes"), rated(4.0)),
        trace(11, failed(), rated(True)),
        trace(12, judged(None), rated(True)),
        trace(13, judged("unknown"), rated(True)),
        trace(14, judged("yes", assessment_id="a-1"), judged("no", assessment_id="a-2")),
        trace(15, rated(True)),
    ]


def write_jsonl(path: Path, traces: list[Any]) -> Path:
    path = path.with_suffix(".jsonl")
    path.write_text("".join(json.dumps(t) + "\n" for t in traces), encoding="utf-8")
    return path


def write_json(path: Path, traces: list[Any], token: str | None = None) -> Path:
    path = path.with_suffix(".json")
    path.write_text(json.dumps({"traces": traces, "next_page_token": token}, indent=2))
    return path


def load(tmp_path: Path, *traces: Any, **options: Any) -> MlflowResults:
    return load_mlflow(write_jsonl(tmp_path / "traces", list(traces)), **options)


def ids(*numbers: int) -> list[str]:
    return [f"tr-{number}" for number in numbers]


@pytest.mark.parametrize("write", [write_jsonl, write_json])
def test_agreement_uses_the_judges_original_verdict(tmp_path: Path, write: Any) -> None:
    # Both mistakes were replaced, so reading the current feedback would give perfect agreement.
    # By hand: 8 of 10 agree; alice and the judge each pass 4 of 10, so chance agreement is
    # (4*4 + 6*6)/100 = 0.52 and kappa = (0.8 - 0.52) / (1 - 0.52) = 7/12.
    results = load_mlflow(write(tmp_path / "traces", qa_run()))
    judge = align_verdicts(results.labels, results.verdicts)
    agreement = binary_agreement(results.labels.matrix[:, 0], judge)
    matrix = agreement.confusion
    assert (matrix.tp, matrix.fn, matrix.fp, matrix.tn) == (3, 1, 1, 5)
    assert matrix.n_excluded == 1
    assert agreement.percent_agreement.value == pytest.approx(0.8)
    assert agreement.cohen_kappa.value == pytest.approx(7 / 12)


def test_every_trace_is_counted_once(tmp_path: Path) -> None:
    results = load(tmp_path, *qa_run())
    assert [v.item_id for v in results.verdicts] == results.labels.ids == ids(*range(11))
    assert [item.id for item in results.items] == results.labels.ids
    assert results.labels.annotators == ["alice"]
    assert results.judge_errors == ids(11)
    assert results.no_verdict == ids(12)
    assert results.other_values == {"tr-13": "unknown"}
    assert results.several_judges == ids(14)
    assert results.not_judged == ids(15)
    assert results.overridden == ids(3, 4)
    assert results.unrated == ids(10)
    assert results.n_rated == 10
    assert results.unused_ratings == {
        "tr-3": ["bob: replaces a verdict"],
        "tr-4": ["bob: replaces a verdict"],
        "tr-10": ["alice: 4.0 is neither pass nor fail"],
    }
    assert (results.updated, results.no_output) == ([], [])


def test_saved_files_make_a_judge_card(tmp_path: Path) -> None:
    card = validate(*load(tmp_path, *qa_run()).save(tmp_path / "judge"))
    assert card.judge_id == JUDGE
    assert card.agreement.cohen_kappa.value == pytest.approx(7 / 12)
    assert card.agreement.confusion.n_excluded == 1


def test_several_reviewers_keep_their_own_labels(tmp_path: Path) -> None:
    traces = [
        trace(0, judged("yes"), rated(True, "bob"), rated(True, "alice"), rated(True, "cy")),
        trace(1, judged("yes"), rated(False, "alice"), rated(False, "bob"), rated(True, "cy")),
        trace(2, judged("no"), rated(False, "bob")),
        trace(3, judged("no"), rated(True, "cy"), rated(True, "alice")),
    ]
    results = load(tmp_path, *traces)
    assert results.labels.annotators == ["alice", "bob", "cy"]
    expected = [[1, 1, 1], [0, 0, 1], [np.nan, 0, np.nan], [1, np.nan, 1]]
    np.testing.assert_array_equal(results.labels.matrix, expected)
    # Majority: pass, fail, fail, pass. The judge: pass, pass, fail, fail.
    paths = results.save(tmp_path / "judge")
    card = validate(*paths)
    assert card.agreement.percent_agreement.value == pytest.approx(0.5)
    assert card.human_agreement is not None
    assert validate(*paths, annotator="bob").agreement.percent_agreement.value == pytest.approx(
        2 / 3
    )


def test_one_reviewer_who_gave_both_answers_has_no_label(tmp_path: Path) -> None:
    # MLflow's own UI signs everyone as "User", so these can be two people.
    results = load(
        tmp_path,
        trace(0, judged("yes"), rated(True, "User"), rated(False, "User")),
        trace(1, judged("yes"), rated(True, "User"), rated("yes", "User")),
        trace(2, judged("yes"), rated(False, "")),
    )
    assert results.unused_ratings == {"tr-0": ["User: both pass and fail"]}
    assert results.unrated == ids(0)
    assert results.labels.annotators == ["User", "human"]


def test_replacements_are_followed_to_their_start(tmp_path: Path) -> None:
    no = {"feedback": {"value": "no"}}
    again = rated("no", "cy", overrides="a-bob")
    first, old = replaced("yes", by="yes")
    results = load(
        tmp_path,
        # A second person replaced the replacement. It still starts at the judge's verdict.
        trace(0, old, {**first, "assessment_id": "a-bob", "valid": False}, again),
        # What was replaced is not in the file.
        trace(1, judged("yes"), rated(False, overrides="a-gone")),
        # override_feedback() without a source: MLflow records CODE.
        trace(2, old, assessment(JUDGE, "CODE", "default", no, overrides="a-judge")),
        # The judge itself replaced its verdict.
        trace(3, old, judged("no", assessment_id="a-2", overrides="a-judge")),
        # Two replacements that point at each other.
        trace(
            4,
            judged("yes"),
            rated(False, assessment_id="a-x", overrides="a-y"),
            rated(False, assessment_id="a-y", overrides="a-x", valid=False),
        ),
    )
    assert [v.label for v in results.verdicts] == [1, 1, 1, 0, 1]
    assert results.overridden == ids(0, 2)
    assert results.unrated == ids(0, 1, 2, 3, 4)
    assert results.unused_ratings["tr-0"] == ["cy: replaces a verdict"]
    assert results.unused_ratings["tr-1"] == ["alice: replaces a verdict"]


def test_a_verdict_changed_in_place_is_flagged(tmp_path: Path) -> None:
    results = load(tmp_path, trace(0, judged("yes", last_update_time=LATER)))
    assert results.updated == ids(0)
    assert [v.label for v in results.verdicts] == [1]


def test_errors_are_never_a_fail(tmp_path: Path) -> None:
    by_llm = {**judged(None), "feedback": {"value": "no", "error": {"error_code": "X"}}}
    results = load(tmp_path, trace(0, by_llm), trace(1, failed()), trace(2, judged("yes")))
    assert results.judge_errors == ids(0, 1)
    assert [v.item_id for v in results.verdicts] == ids(2)
    # Every call failed: the judge has to be named, because MLflow records only code.
    results = load(tmp_path, trace(0, failed()), judge=JUDGE)
    assert (results.judge_errors, results.verdicts) == (ids(0), [])
    assert results.labels.matrix.shape == (0, 1)


def test_feedback_on_a_step_is_not_about_the_output(tmp_path: Path) -> None:
    results = load(
        tmp_path,
        trace(0, judged("no", span_id=STEP), judged("yes"), rated(False, span_id=STEP)),
        trace(1, judged("no", span_id=STEP)),
        trace(2, judged("no", span_id=None), rated(False, span_id=ROOT)),
    )
    assert [(v.item_id, v.label) for v in results.verdicts] == [("tr-0", 1), ("tr-2", 0)]
    assert results.unused_ratings == {"tr-0": ["alice: on a single span"]}
    assert results.not_judged == ids(1)
    assert results.unrated == ids(0)


def test_choosing_an_evaluation_run(tmp_path: Path) -> None:
    second = judged("no", "run-2", assessment_id="a-2")
    traces = [
        trace(0, judged("yes"), second, rated(False)),
        trace(1, failed(), second, rated(False)),
    ]
    with pytest.raises(InputError, match=r"several runs; .*run_id \(found: run-1, run-2\)"):
        load(tmp_path, *traces)
    results = load(tmp_path, *traces, run_id="run-1")
    assert [v.label for v in results.verdicts] == [1]
    assert results.judge_errors == ids(1)
    results = load(tmp_path, *traces, run_id="run-2")
    assert [v.label for v in results.verdicts] == [0, 0]
    assert results.n_rated == 2
    with pytest.raises(InputError, match="feedback from run 'run-3'; found: run-1, run-2"):
        load(tmp_path, *traces, run_id="run-3")


def test_choosing_the_judge(tmp_path: Path) -> None:
    tone = {**judged("no"), "assessment_name": "tone"}
    both = trace(0, judged("yes"), tone, rated(True))
    with pytest.raises(InputError, match=r"several LLM judges; .*\(found: correctness, tone\)"):
        load(tmp_path, both)
    with pytest.raises(InputError, match="no judge feedback named 'Tone'; found: correctness, has"):
        load(tmp_path, both, judge="Tone")
    results = load(tmp_path, both, judge="tone")
    assert [(v.label, v.judge_id) for v in results.verdicts] == [(0, "tone")]
    assert results.unrated == ids(0)
    # A custom scorer that returns a plain value is recorded as code, whatever it calls.
    with pytest.raises(InputError, match="no feedback from an LLM judge.*found: has_text"):
        load(tmp_path, trace(0, rated(True)))
    assert [v.label for v in load(tmp_path, both, judge="has_text").verdicts] == [1]


def test_human_feedback_under_another_name(tmp_path: Path) -> None:
    traces = [
        trace(0, judged("yes"), rated(False, name="Review")),
        trace(1, judged("yes"), rated(False, name="Correctness ")),
    ]
    assert load(tmp_path, *traces).unrated == ids(0)
    assert load(tmp_path, *traces, human="review").unrated == ids(1)
    # The expected answer is stored as human too, but it is not a rating.
    with pytest.raises(InputError, match="no human feedback named 'expected_response'; found: Cor"):
        load(tmp_path, *traces, human="expected_response")


def test_an_expected_value_is_not_a_rating(tmp_path: Path) -> None:
    # MLflow stores expectations as HUMAN, and one may have the judge's name.
    expected = assessment(JUDGE, "HUMAN", "me", {"expectation": {"value": "no"}})
    results = load(tmp_path, trace(0, judged("yes"), expected), trace(1, expected))
    assert results.unrated == ids(0)
    assert results.unused_ratings == {}
    assert results.not_judged == ids(1)


def test_values_other_than_yes_and_no(tmp_path: Path) -> None:
    graded = [
        trace(0, judged("good"), rated("Poor")),
        trace(1, judged("fair"), rated("good")),
        trace(2, judged(1.0), rated(1)),
        trace(3, judged({"score": 1}), rated(["good"])),
    ]
    with pytest.raises(InputError, match="never gave yes, no, true or false; values found: 'fair'"):
        load(tmp_path, *graded)
    results = load(tmp_path, *graded, values={"Good": 1, "poor": 0})
    assert [v.label for v in results.verdicts] == [1]
    assert results.labels.matrix.tolist() == [[0.0]]
    assert results.other_values == {"tr-1": "fair", "tr-2": 1.0, "tr-3": {"score": 1}}
    results = load(tmp_path, *graded, values={5: 1, 1: 0})
    assert [(v.item_id, v.label) for v in results.verdicts] == [("tr-2", 0)]
    # Listing the number 1 as a fail does not turn true into one.
    assert load(tmp_path, trace(0, judged(True)), values={1: 0}).verdicts[0].label == 1


def test_items_do_not_show_any_feedback(tmp_path: Path) -> None:
    facts = {"serialized_value": {"serialization_format": "JSON_FORMAT", "value": '["Paris"]'}}
    fact = assessment("expected_facts", "HUMAN", "me", {"expectation": facts})
    stale = assessment("note", "HUMAN", "me", {"expectation": {"value": "x"}}, valid=False)
    results = load(tmp_path, trace(0, judged("yes"), rated(True), fact, stale))
    item = results.items[0]
    assert item.input == '{"question": "Question 0"}'
    assert (item.output, item.reference) == ("Reply 0", "Expected")
    assert item.metadata == {
        "state": "OK",
        "tags": {"topic": "geography"},
        "expectations": {"expected_response": "Expected", "expected_facts": ["Paris"]},
    }
    assert results.verdicts[0].raw == "Because yes"


def test_a_trace_exported_without_spans_has_no_output(tmp_path: Path) -> None:
    bare = {**trace(0, judged("yes"), rated(True)), "data": {"spans": []}}
    bare["info"]["response_preview"] = '"Repl...'  # cut short, so it is not used
    empty = trace(1, judged("yes"))
    empty["data"]["spans"][1]["attributes"]["mlflow.spanOutputs"] = "null"
    results = load(tmp_path, bare, empty)
    assert results.no_output == ids(0, 1)
    assert [item.output for item in results.items] == ["", ""]
    assert results.n_rated == 1


def test_a_judge_of_whole_conversations_is_refused(tmp_path: Path) -> None:
    for key in ("mlflow.trace.session", "mlflow.assessment.onlineScoringSessionId"):
        with pytest.raises(InputError, match="judges whole conversations"):
            load(tmp_path, trace(0, judged("yes", metadata={key: "s-1"})))


def test_saving_again_does_not_overwrite_filled_in_labels(tmp_path: Path) -> None:
    labels_path, _ = load(tmp_path, trace(0, judged("yes"))).save(tmp_path)
    labels_path.write_text('{"id": "tr-0", "human_label": 1}\n')
    with pytest.raises(InputError, match="already exists and may hold your labels"):
        load(tmp_path, trace(0, judged("yes"))).save(tmp_path)
    assert '"human_label": 1' in labels_path.read_text()
    load(tmp_path, trace(0, judged("yes"), rated(False))).save(tmp_path)
    assert '"human_label": 0' in labels_path.read_text()


def test_a_single_trace_and_a_list_of_traces(tmp_path: Path) -> None:
    one = trace(0, judged("yes"))
    path = tmp_path / "trace.json"
    for data in (one, [one]):
        path.write_text(json.dumps(data))
        assert [v.item_id for v in load_mlflow(path).verdicts] == ids(0)


def test_one_page_of_several_is_refused(tmp_path: Path) -> None:
    path = write_json(tmp_path / "traces", [trace(0, judged("yes"))], token="abc")
    with pytest.raises(InputError, match="stops after one page and more traces follow"):
        load_mlflow(path)


def test_bad_traces_are_errors(tmp_path: Path) -> None:
    good = trace(0, judged("yes"))
    unnamed = trace(0, {"feedback": {"value": "yes"}})
    for traces, message in [
        ([good, good], "tr-0: this trace appears twice"),
        ([unnamed], "tr-0: an assessment has no name or source; export whole traces"),
        # MLflow 2, and `mlflow traces evaluate --output json`, which drops the source.
        ([{"info": {"request_id": "tr-0"}}], "not an MLflow 3 trace export"),
        ([{"trace_id": "tr-0", "assessments": []}], "not an MLflow 3 trace export"),
    ]:
        with pytest.raises(InputError, match=message):
            load(tmp_path, *traces)


def test_bad_values_are_errors(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="1 \\(pass\\) or 0 \\(fail\\)"):
        load(tmp_path, trace(0, judged("yes")), values={"fair": 0.5})  # type: ignore[dict-item]
    with pytest.raises(InputError, match="must not list True or False"):
        load(tmp_path, trace(0, judged("yes")), values={True: 0})


@pytest.mark.parametrize(
    ("file", "content", "message"),
    [
        ("t.json", b"{", "line 1: invalid JSON"),
        ("t.json", b"3", "not an MLflow 3 trace export"),
        ("t.json", b"[]", "the export has no traces"),
        ("t.json", b"\xff", "not valid Unicode"),
        ("t.json", b'["\\ud800"]', "not valid Unicode"),
        ("t.jsonl", b"", "no rows found"),
        ("t.csv", b"trace_id\n", "unsupported file type '.csv'"),
    ],
)
def test_bad_files_are_errors(tmp_path: Path, file: str, content: bytes, message: str) -> None:
    (tmp_path / file).write_bytes(content)
    with pytest.raises(InputError, match=message):
        load_mlflow(tmp_path / file)


def test_missing_file_is_an_error(tmp_path: Path) -> None:
    for file in ("none.json", "none.jsonl"):
        with pytest.raises(InputError, match="file not found"):
            load_mlflow(tmp_path / file)
