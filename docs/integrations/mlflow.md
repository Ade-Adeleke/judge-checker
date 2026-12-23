# Check an MLflow judge against human feedback

[MLflow](https://mlflow.org) can score traces with LLM judges and lets people leave feedback on the
same traces. judge-checker reads exported traces and tells you how often one of those judges agrees
with a person. It makes no LLM calls and does not need MLflow installed.

Written against **MLflow 3.19.0**: its source, its documentation and traces it exported. It is for
`mlflow.genai.evaluate()` and other feedback on traces, not for the older `mlflow.evaluate()` of
MLflow 2.

## 1. Collect human feedback

Rate the same question the judge was asked, without looking at its verdict, and rate traces it passed
as well as ones it failed. Then do one of these.

**In MLflow.** Add feedback with the judge's name, as MLflow's own
[judge alignment](https://mlflow.org/docs/latest/genai/eval-monitor/scorers/llm-judge/alignment)
asks. You can use the **+** next to the judge's feedback, a review queue with a Pass/Fail question, or
code:

```python
import mlflow
from mlflow.entities import AssessmentSource

mlflow.log_feedback(
    trace_id="tr-...",
    name="correctness",  # the judge's name
    value=True,
    source=AssessmentSource(source_type="HUMAN", source_id="alice"),
)
```

**In a file.** Load the traces as below, call `save`, and fill in `human_label` (1 or 0) in
`labels.jsonl`. Lines you leave as `null` count as excluded. When there is no human feedback to write,
`save` refuses to overwrite a `labels.jsonl`.

Do not edit the judge's own feedback instead. People edit the verdicts they disagree with, so those
edits hold its mistakes and few of its correct verdicts. judge-checker lists them in `overridden` and
does not use them as labels.

## 2. Export the traces

Export after rating. From MLflow 3.19 the command line can write every trace of an evaluation run:

```bash
mlflow traces search --experiment-id 1 --run-id <run id> --output jsonl --all-pages > traces.jsonl
```

With earlier versions of MLflow 3, use Python:

```python
import mlflow

with open("traces.jsonl", "w", encoding="utf-8") as file:
    for trace in mlflow.search_traces(run_id="<run id>", return_type="list"):
        file.write(trace.to_json() + "\n")
```

The traces hold your prompts, outputs and user names, so treat the file accordingly.

The table in `EvaluationResult.result_df` and the output of `mlflow traces evaluate --output json`
do not work: they show one value per name, without saying whether a judge or a person gave it.

## 3. Measure the agreement

```python
from judge_checker import validate
from judge_checker.adapters.mlflow import load_mlflow

results = load_mlflow("traces.jsonl", judge="correctness")
print(f"{results.n_rated} rated by a person, {len(results.judge_errors)} judge errors")

labels, verdicts = results.save("mlflow-judge")  # labels.jsonl and verdicts.jsonl
print(validate(labels, verdicts).to_markdown())
```

The saved files also work with `judge-checker validate --labels ... --verdicts ...`, including its
`--fail-under-kappa` gate.

## What is compared

**Which feedback is the judge's.** The feedback with the name you give as `judge`, or the only name
with feedback from an LLM judge. MLflow records who gave each feedback (`LLM_JUDGE`, `CODE` or
`HUMAN`), and human feedback is never read as the judge's. A custom scorer that returns a plain value
is recorded as `CODE` even if it calls an LLM, so name it.

**Which feedback is a person's.** `HUMAN` feedback with the judge's name, or the name you give as
`human`. As in MLflow's alignment, capital letters do not matter. Expectations, such as
`expected_response`, are stored as `HUMAN` too. They say what the answer should have been, not
whether it passed, so they are never labels.

**Several people.** Each reviewer keeps their own column, named after MLflow's `source_id`.
`validate` then compares the judge with their majority and reports how well they agree with each
other. Pass `annotator="alice"` to compare with one of them. The `source_id` is often an email address,
and it becomes a column name in `labels.jsonl`.

**The judge's own verdict.** Editing a judge's feedback in MLflow's UI, or calling
`override_feedback()`, keeps the original and marks it as no longer valid. The adapter reads that
original, so corrected traces do not make the judge look better. A person's correction of their own
rating is read as you would expect: the newer one counts.

**Pass and fail.** True and `"yes"` are a pass, false and `"no"` are a fail. MLflow uses the same rule
when a scorer has no `pass_if`. Other values are neither until `values` decides them, for the judge
and for people: `values={"good": 1, "poor": 0}`. Numbers need it too, because a 1 can be the lowest
score of a scale. If a judge gives many other values, do decide: leaving them out drops the answers
it was least sure of.

**Evaluation runs.** Evaluating a trace again adds a second verdict to it. `run_id` reads the judge's
verdicts from one run. Human feedback counts whatever its run.

Traces that cannot be compared are listed by id and never counted as a pass or a fail:

| Field | Traces |
|---|---|
| `judge_errors` | The judge failed. MLflow stores this as feedback with an `error`, and for an exception with the source `CODE`. |
| `no_verdict` | The judge's feedback has no value. |
| `not_judged` | No feedback from this judge, for example because the app itself failed, or only on a step inside the trace. |
| `several_judges` | Several results from this judge: evaluated in several runs, or a judge such as `RetrievalGroundedness` that gives one for each retrieval. |
| `other_values` | The value is neither pass nor fail (see above). |

These point at traces that do have a verdict:

| Field | Traces |
|---|---|
| `unrated` | No human label. Kept with a missing label, so the judge card counts them as excluded. |
| `unused_ratings` | Human feedback that is not a label, with the reason: it replaces a verdict, is on a single step, is neither pass nor fail, or the same reviewer gave both a pass and a fail. |
| `overridden` | Someone replaced the judge's feedback. The verdict is the original. |
| `updated` | The judge's feedback was changed in place, which `update_assessment()` does. MLflow does not keep the earlier value, so the verdict may not be the judge's. A change to only the rationale looks the same, and with MLflow's file store so does deleting a replacement. |
| `no_output` | No output in the file, for example after `--no-include-spans`. |

## Limits

- MLflow's open-source UI signs all feedback from the trace page as `User`. Two people who rate a
  trace there look like one. If they disagree, the trace gets no label.
- Judges of whole conversations are refused. MLflow stores their verdict on the first trace of the
  session, whose output is only the first reply.
- Without spans in the file, feedback on a step cannot be told from feedback on the whole trace.
- `mlflow traces search --output json` writes one page of 100 traces. If more follow, the file is
  refused.
- Databricks stores traces in other ways too (Unity Catalog). Exports from there were not checked.
- `override_feedback()` without a `source` records `CODE`. If the judge is recorded as `CODE` too, the
  replacement looks like the judge's own newer result and is read as such.
- The adapter relies on the source type MLflow recorded. It cannot tell whether `HUMAN` feedback
  really came from a person.
