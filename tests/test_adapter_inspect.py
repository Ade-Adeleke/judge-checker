"""The Inspect adapter, on synthetic logs in the shape Inspect 0.3.297 defines (format 2)."""

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from judge_checker import align_verdicts, binary_agreement, validate
from judge_checker.adapters import inspect as adapter
from judge_checker.adapters.inspect import InspectResults, load_inspect
from judge_checker.errors import InputError

NAN = float("nan")
JUDGE = "model_graded_qa"
NOT_FOUND = "Grade not found in model output: I cannot decide."
PROVENANCE = {"timestamp": "2026-12-23T10:00:00Z", "author": "reviewer", "metadata": {}}
ZSTANDARD, DEFLATE = 93, 8


def graded(value: Any, explanation: str | None = None) -> dict[str, Any]:
    text = explanation or f"The answer was checked.\nGRADE: {value}"
    return {"value": value, "answer": "Reply", "explanation": text, "history": []}


def edit(score: dict[str, Any] | None, value: Any, reason: str | None = None) -> dict[str, Any]:
    """Edit a score as Inspect's edit_score() does, or add one where there was none."""
    change = {"value": value, "answer": "UNCHANGED", "explanation": "UNCHANGED"}
    change = {**change, "reason": reason or "UNCHANGED", "provenance": PROVENANCE}
    if score is None:
        return {"value": value, "history": [change]}
    original = {k: v for k, v in score.items() if k != "history"}
    after = {**score, "value": value, "history": [*(score["history"] or [original]), change]}
    return {**after, "reason": reason} if reason else after


def sample(
    name: str | int, epoch: int, judge: dict[str, Any] | None, human: Any = None, **fields: Any
) -> dict[str, Any]:
    """One sample. The human grade is a score added by hand; match() is a decoy that passes."""
    scores = {"match": graded("C", "Reply")}
    if judge is not None:
        scores[JUDGE] = judge
    if human is not None:
        scores["human"] = edit(None, human)
    reply = f"Reply {name}.{epoch}"
    message = {"role": "assistant", "content": reply, "source": "generate"}
    return {
        "id": name,
        "epoch": epoch,
        "input": f"Question {name}",
        "target": "Expected",
        "output": {"model": "m", "choices": [{"message": message}], "completion": reply},
        "scores": scores,
        "metadata": {"topic": "geography"},
        **fields,
    }


def facts_eval() -> list[dict[str, Any]]:
    """Seven questions, two epochs each.

    Eight samples have a verdict and a human grade. Human pass: the judge passes 3 and fails 1.
    Human fail: it passes 2 and fails 2. The three it got wrong were then corrected in the log.
    """
    return [
        sample("q1", 1, graded("C"), "C"),
        sample("q2", 1, edit(graded("C"), "I"), "I"),
        sample("q3", 1, graded("C"), "C"),
        sample("q4", 1, graded("I"), "I"),
        sample("q5", 1, graded(NAN, NOT_FOUND), "C"),
        sample("q6", 1, None, error={"message": "TimeoutError()", "traceback": ""}, scores={}),
        sample("q7", 1, edit(graded("C"), NAN, "excluded"), "I"),
        sample("q1", 2, graded("C"), "C"),
        sample("q2", 2, edit(graded("I"), "C"), "C"),
        sample("q3", 2, edit(graded("C"), "I"), "I"),
        sample("q4", 2, graded("I"), "I"),
        sample("q5", 2, graded("P"), "I"),
        sample("q6", 2, graded("C")),
        sample("q7", 2, graded("C"), "I", invalidation=PROVENANCE),
    ]


def header(names: dict[str, str]) -> dict[str, Any]:
    scores = [{"name": n, "scorer": s, "reducer": "mean", "metrics": {}} for n, s in names.items()]
    return {
        "version": 2,
        "status": "success",
        "eval": {"task": "facts", "model": "mockllm/model", "config": {"epochs": 2}},
        "results": {"total_samples": 14, "completed_samples": 13, "scores": scores},
    }


SCORERS = {"match": "match", JUDGE: JUDGE}


def write_json(path: Path, samples: list[dict[str, Any]], **fields: Any) -> Path:
    log = {**header(SCORERS), "samples": samples, "reductions": [], **fields}
    path.write_text(json.dumps(log, indent=2), encoding="utf-8")
    return path


def write_eval(
    path: Path, samples: list[dict[str, Any]], compression: int = ZSTANDARD, **fields: Any
) -> Path:
    path = path.with_suffix(".eval")
    with adapter._zipfile().ZipFile(path, "w", compression=compression) as archive:
        archive.writestr("_journal/start.json", json.dumps({"version": 2, "eval": {}}))
        for s in samples:
            archive.writestr(f"samples/{s['id']}_epoch_{s['epoch']}.json", json.dumps(s))
        # The summaries show the current values without the history.
        archive.writestr("summaries.json", json.dumps([{"id": s["id"]} for s in samples]))
        archive.writestr("header.json", json.dumps({**header(SCORERS), **fields}))
    return path


def write_deflated(path: Path, samples: list[dict[str, Any]]) -> Path:
    return write_eval(path, samples, DEFLATE)


WRITERS = [write_json, write_eval, write_deflated]


def load(tmp_path: Path, samples: list[dict[str, Any]], **options: Any) -> InspectResults:
    return load_inspect(write_json(tmp_path / "log.json", samples), **options)


@pytest.mark.parametrize("write", WRITERS)
def test_agreement_uses_the_judges_original_verdict(tmp_path: Path, write: Any) -> None:
    # Every wrong verdict was corrected in the log, so reading the current value would give
    # perfect agreement. By hand: 5 of 8 agree; the human passes 4 of 8 and the judge 5 of 8, so
    # chance agreement is (4*5 + 4*3)/64 = 1/2 and kappa = (5/8 - 1/2) / (1 - 1/2) = 1/4.
    results = load_inspect(write(tmp_path / "log.json", facts_eval()), human="human")
    judge = align_verdicts(results.labels, results.verdicts)
    agreement = binary_agreement(results.labels.matrix[:, 0], judge)
    matrix = agreement.confusion
    assert (matrix.tp, matrix.fn, matrix.fp, matrix.tn) == (3, 1, 2, 2)
    assert matrix.n_excluded == 1
    assert agreement.percent_agreement.value == pytest.approx(5 / 8)
    assert agreement.cohen_kappa.value == pytest.approx(0.25)


@pytest.mark.parametrize("write", WRITERS)
def test_every_sample_is_counted_once(tmp_path: Path, write: Any) -> None:
    results = load_inspect(write(tmp_path / "log.json", facts_eval()), human="human")
    assert results.unscored == ["q5_epoch_1"]
    assert results.errored == ["q6_epoch_1"]
    assert results.withdrawn == ["q7_epoch_1", "q7_epoch_2"]
    assert results.other_grades == {"q5_epoch_2": "P"}
    assert results.unrated == ["q6_epoch_2"]
    assert results.edited == ["q2_epoch_1", "q2_epoch_2", "q3_epoch_2"]
    assert results.n_rated == 8
    assert len(results.items) == len(results.verdicts) == results.labels.n_items == 9


def test_partial_credit_counts_only_when_asked(tmp_path: Path) -> None:
    results = load(tmp_path, facts_eval(), human="human", grades={"P": 0})
    verdicts = {v.item_id: v.label for v in results.verdicts}
    assert verdicts["q5_epoch_2"] == 0
    assert results.other_grades == {}
    assert results.n_rated == 9


def test_saved_files_make_a_judge_card(tmp_path: Path) -> None:
    results = load(tmp_path, facts_eval(), human="human")
    card = validate(*results.save(tmp_path / "judge"))
    assert card.agreement.cohen_kappa.value == pytest.approx(0.25)
    assert card.judge_id == JUDGE
    assert card.agreement.confusion.n_excluded == 1


def test_edits_are_not_human_labels(tmp_path: Path) -> None:
    results = load(tmp_path, facts_eval())
    assert np.isnan(results.labels.matrix).all()
    assert results.n_rated == 0
    assert results.edited == ["q2_epoch_1", "q2_epoch_2", "q3_epoch_2"]


def test_items_keep_epochs_apart(tmp_path: Path) -> None:
    items = {item.id: item for item in load(tmp_path, facts_eval()).items}
    first, second = items["q1_epoch_1"], items["q1_epoch_2"]
    assert (first.input, first.reference) == ("Question q1", "Expected")
    assert (first.output, second.output) == ("Reply q1.1", "Reply q1.2")
    assert second.metadata == {
        "model": "mockllm/model",
        "sample_id": "q1",
        "epoch": 2,
        "metadata": {"topic": "geography"},
    }


def test_no_verdict_of_its_own_is_unscored(tmp_path: Path) -> None:
    samples = [
        sample("null", 1, graded(None)),
        sample("nan", 1, graded(NAN, "No majority")),
        sample("missing", 1, None),
        sample("by-hand", 1, edit(None, "C")),
        sample("rescued", 1, edit(graded(NAN, NOT_FOUND), "C")),
        # Before 0.3.245 an unreadable grade was stored as incorrect.
        sample("old", 1, graded("I", NOT_FOUND)),
        sample("good", 1, graded("I")),
    ]
    results = load(tmp_path, samples)
    ids = [f"{name}_epoch_1" for name in ("null", "nan", "missing", "by-hand", "rescued", "old")]
    assert results.unscored == ids
    assert [v.item_id for v in results.verdicts] == ["good_epoch_1"]


def test_withdrawn_and_errored_samples_keep_no_verdict(tmp_path: Path) -> None:
    samples = [
        sample("zeroed", 1, edit(graded("C"), "I", "zeroed"), "C"),
        # score_on_error grades whatever the sample had produced when it failed.
        sample("partial", 1, graded("I"), "I", error={"message": "RuntimeError()"}),
    ]
    results = load(tmp_path, samples, human="human")
    assert results.withdrawn == ["zeroed_epoch_1"]
    assert results.errored == ["partial_epoch_1"]
    assert results.verdicts == []


def test_a_log_without_scores_is_an_error_unless_every_sample_failed(tmp_path: Path) -> None:
    unscored = sample("q1", 1, None, scores=None)
    failed = sample("q2", 1, None, scores={}, error={"message": "TimeoutError()"})
    with pytest.raises(InputError, match="the log has no scores"):
        load(tmp_path, [unscored, failed])
    results = load(tmp_path, [failed])
    assert (results.errored, results.unscored) == (["q2_epoch_1"], [])


def test_choosing_between_several_judges(tmp_path: Path) -> None:
    two = sample(1, 1, graded("C"))
    two["scores"][f"{JUDGE}1"] = graded("I")
    path = write_json(tmp_path / "log.json", [two], results=None)
    with pytest.raises(InputError, match="several model graders .*match, model_graded_qa, "):
        load_inspect(path)
    verdict = load_inspect(path, scorer=f"{JUDGE}1").verdicts[0]
    assert (verdict.item_id, verdict.label, verdict.judge_id) == ("1_epoch_1", 0, f"{JUDGE}1")
    with pytest.raises(InputError, match="no score named 'tone'"):
        load_inspect(path, scorer="tone")


def test_a_renamed_judge_is_found_by_its_scorer(tmp_path: Path) -> None:
    renamed = sample(1, 1, None)
    renamed["scores"]["accuracy"] = graded("I")
    names = {"match": "match", "accuracy": "model_graded_fact"}
    path = write_json(tmp_path / "log.json", [renamed], results=header(names)["results"])
    assert load_inspect(path).verdicts[0].judge_id == "accuracy"


def test_custom_grades(tmp_path: Path) -> None:
    samples = [sample(n, 1, graded(v)) for n, v in enumerate([True, False, 0.5, {"tone": "C"}])]
    with pytest.raises(InputError, match="never gave 'C' or 'I'; grades found: .*True"):
        load(tmp_path, samples)
    results = load(tmp_path, samples, grades={1: 1, 0: 0})
    assert [v.label for v in results.verdicts] == [1, 0]
    assert results.other_grades == {"2_epoch_1": 0.5, "3_epoch_1": {"tone": "C"}}
    with pytest.raises(InputError, match="1 \\(pass\\) or 0 \\(fail\\)"):
        load(tmp_path, samples, grades={"P": 0.5})  # type: ignore[dict-item]


def test_conversations_images_and_older_output(tmp_path: Path) -> None:
    image = [
        {"type": "text", "text": "What is this?"},
        {"type": "image", "image": "attachment://1"},
    ]
    parts = [{"type": "reasoning", "reasoning": "Hmm"}, {"type": "text", "text": "A cat"}]
    chat = [{"role": "system", "content": "Be brief"}, {"role": "user", "content": image}]
    older = {"model": "m", "choices": [{"message": {"role": "assistant", "content": parts}}]}
    samples = [
        sample(1, 1, graded("C"), input=chat, output=older, target=["cat", "kitten"]),
        sample(2, 1, graded("C"), input=chat[1:], output={"choices": []}, target=["cat"]),
    ]
    first, second = load(tmp_path, samples).items
    assert first.input == "system: Be brief\n\nuser: What is this?\n[image]"
    assert (first.output, first.reference) == ("A cat", '["cat", "kitten"]')
    assert second.input == "What is this?\n[image]"
    assert (second.output, second.reference) == ("", "cat")


def test_an_interrupted_or_rewritten_eval_log(tmp_path: Path) -> None:
    path = tmp_path / "log.eval"
    member = "samples/a/b_epoch_1.json"
    with adapter._zipfile().ZipFile(path, "w") as archive, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        archive.writestr("_journal/start.json", json.dumps({"version": 2, "eval": {}}))
        archive.writestr(member, json.dumps(sample("a/b", 1, graded("I"))))
        archive.writestr(member, json.dumps(sample("a/b", 1, graded("C"))))
    assert [(v.item_id, v.label) for v in load_inspect(path).verdicts] == [("a/b_epoch_1", 1)]


def test_a_log_with_chunked_samples_is_refused(tmp_path: Path) -> None:
    path = write_eval(tmp_path / "log", [sample("q1", 1, graded("C"))])
    with adapter._zipfile().ZipFile(path, "a") as archive:
        archive.writestr("samples/q2_epoch_1/sample.json", json.dumps(sample("q2", 1, None)))
        archive.writestr("samples/q2_epoch_1/events/0.json", "[]")
    with pytest.raises(InputError, match="stores its samples in chunks"):
        load_inspect(path)


@pytest.mark.skipif(sys.version_info >= (3, 14), reason="Python reads Zstandard itself")
def test_eval_log_without_the_extra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    new = write_eval(tmp_path / "new", facts_eval())
    old = write_deflated(tmp_path / "old", facts_eval())
    monkeypatch.setitem(sys.modules, "backports.zstd.zipfile", None)  # as if not installed
    with pytest.raises(InputError, match=r'pip install "judge-checker\[inspect\]"'):
        load_inspect(new)
    assert len(load_inspect(old).verdicts) == 9


def test_bad_samples_are_errors(tmp_path: Path) -> None:
    good = sample("q1", 1, graded("C"), "C")
    for samples, message in [
        ([good, good], "q1_epoch_1: this sample and epoch appear twice"),
        ([{k: v for k, v in good.items() if k != "epoch"}], "no id or epoch"),
        ([sample("q1", 1, graded("C"), "P")], "the human grade is 'P'"),
        ([sample("q1", 1, graded("C"))], "no score named 'human'; scores found: match, "),
        ([sample("q1", 1, None, "C")], "no model_graded_qa or model_graded_fact"),
        ([], "the log has no samples"),
        ([1], "samples must be a list of objects"),
    ]:
        with pytest.raises(InputError, match=message):
            load(tmp_path, samples, human="human")


@pytest.mark.parametrize(
    ("file", "text", "message"),
    [
        ("r.json", "{", "line 1: invalid JSON"),
        ("r.json", "[]", "expected a JSON object"),
        ("r.json", '{"results": {}}', "expected eval and version"),
        ("r.json", '{"version": 3, "eval": {}}', "version 3 is newer than 2"),
        ("r.json", "\udcff", "not valid UTF-8"),
        ("r.eval", "not a zip", "not a readable .eval log"),
        ("r.csv", "a,b\n", "unsupported file type"),
    ],
)
def test_bad_files_are_errors(tmp_path: Path, file: str, text: str, message: str) -> None:
    (tmp_path / file).write_text(text, encoding="utf-8", errors="surrogateescape")
    with pytest.raises(InputError, match=message):
        load_inspect(tmp_path / file)
    with pytest.raises(InputError, match="file not found"):
        load_inspect(tmp_path / "missing.json")
