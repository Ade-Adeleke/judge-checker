# Check an Inspect model grader against human grades

[Inspect](https://inspect.aisi.org.uk) can grade answers with a model (`model_graded_qa` and
`model_graded_fact`). judge-checker reads its logs and tells you how often that grader agrees with a
person. It makes no LLM calls and does not need Inspect installed.

Written against log format version 2 in the source and documentation of **Inspect 0.3.297**. Both
`.eval` and `.json` logs work. Inspect compresses `.eval` logs with Zstandard, which Python reads
from version 3.14; on older versions install the extra:

```bash
pip install "judge-checker[inspect]"
```

## 1. Record human grades

Grade for the same question the grader was asked, without looking at its grade, and grade samples it
passed as well as ones it failed. Then do one of these.

**In the log.** `edit_score()` adds a score when the name is new, so give the human grades their own:

```python
from inspect_ai.log import ProvenanceData, edit_score, read_eval_log, write_eval_log
from inspect_ai.scorer import ScoreEdit

log = read_eval_log("log.eval")
grade = ScoreEdit(value="C", provenance=ProvenanceData(author="alice", reason="manual review"))
edit_score(log, sample_id="capital-au", epoch=1, score_name="human", edit=grade)
write_eval_log(log, "reviewed.eval")
```

**In a file.** Load the log without `human`, call `save`, and fill in `human_label` (1 or 0) in
`labels.jsonl`. Samples you leave as `null` count as excluded.

Do not correct the grader's own score instead. People correct the grades they disagree with, so those
edits hold its mistakes and few of its correct grades. judge-checker lists them in `edited` and does
not use them as labels.

## 2. Measure the agreement

```python
from judge_checker import validate
from judge_checker.adapters.inspect import load_inspect

results = load_inspect("reviewed.eval", human="human")
print(f"{results.n_rated} graded by a person, {len(results.errored)} errored")

labels, verdicts = results.save("inspect-judge")  # labels.jsonl and verdicts.jsonl
print(validate(labels, verdicts).to_markdown())
```

The saved files also work with `judge-checker validate --labels ... --verdicts ...`, including its
`--fail-under-kappa` gate.

## What is compared

**Which score is the judge.** The one score that came from `model_graded_qa` or `model_graded_fact`.
If there are several, or your grader is a custom scorer, name it: `scorer="model_graded_qa1"`. Other
scores (`match`, `includes` and so on) are ignored.

**The judge's own grade.** `edit_score()` overwrites a score and keeps the original first in its
`history`. The adapter reads that original, so a corrected log does not make the grader look better.

**Pass and fail.** `C` (correct) is a pass and `I` (incorrect) is a fail. Everything else is listed in
`other_grades` with its value, because it is neither:

- `P` (partial): Inspect's `accuracy` counts it as 0.5.
- `N` (no answer): Inspect counts it as 0. The built-in graders do not offer it, but a custom
  `grade_pattern` can.
- numbers, booleans and other text from a custom scorer.

`grades` decides them, for both the judge and the human: `grades={"P": 0, "N": 0}`. If a grader gives
many partial grades, do decide: leaving them out drops the answers it was least sure of.

**Epochs.** Each epoch has its own output and grade, so each is a separate item with the id
`<sample id>_epoch_<epoch>`. The reduced score across epochs is never read. The intervals treat items
as independent. Epochs of one sample are often alike, so with many epochs the intervals are narrower
than they should be.

Samples that cannot be compared are listed by id and never counted as a pass or a fail:

| Field | Samples |
|---|---|
| `unrated` | No human grade. Kept with a missing label, so the judge card counts them as excluded. |
| `errored` | The sample has an `error`. Inspect records a failed solver and a failed grader call the same way. A score given anyway (`score_on_error`) is not used. |
| `unscored` | The grader's reply had no readable grade (Inspect stores `NaN`), or it has no score of its own for the sample. |
| `withdrawn` | The sample was invalidated, or `exclude_samples()` or `zero_samples()` replaced its scores. |
| `other_grades` | The grade is neither pass nor fail (see above). |

Before 0.3.245 Inspect stored an unreadable reply as `I`. The adapter recognises it by its
explanation ("Grade not found in model output") and lists it in `unscored`.

## Limits

- Samples that never ran are not in the log, so they cannot be listed.
- An `.eval` log with a single sample above 200 MiB of JSON is refused, because Inspect splits it in
  a way Python's zip reader does not follow. Convert it first:
  `inspect log convert log.eval --to json --output-dir converted`.
- Two rare forms are refused with an error. Format version 3 was written by 0.3.195 to 0.3.199, only
  when `INSPECT_LOG_FORMAT_V3` was set. Samples stored in chunks come only from a hidden command in
  0.3.297.
- The adapter cannot tell whether the author of a grade was a person.
