# Check a DeepEval metric against human labels

[DeepEval](https://deepeval.com) scores outputs with LLM-judged metrics such as G-Eval, answer
relevancy and faithfulness. judge-checker reads a test run DeepEval saved and tells you how often one
of those metrics agrees with a person. It makes no LLM calls and does not need DeepEval installed.

Written against the source and documentation of **DeepEval 4.3.7**.

## 1. Save the test run

Give DeepEval a results folder. It then writes one `test_run_<time>.json` for each run:

```python
from deepeval import evaluate
from deepeval.evaluate import DisplayConfig

evaluate(test_cases, metrics, display_config=DisplayConfig(results_folder="evals"))
```

With `deepeval test run`, set `DEEPEVAL_RESULTS_FOLDER=evals` instead. The latest run is also in
`.deepeval/.latest_run_full.json`.

If DeepEval keeps your runs in SQLite (`deepeval set-local-store sqlite`), export one run by its id:

```bash
sqlite3 .deepeval/deepeval.db "SELECT payload_json FROM test_runs WHERE id = 3" > test_run.json
```

## 2. Label the outputs

DeepEval's file has **no human verdicts**: no field in it says whether a person would pass or fail
the output. (`expectedOutput` is a reference answer, `comments` is free text, and `expectedLabel`
belongs to classifiers.) So you add the labels:

```python
from judge_checker.adapters.deepeval import load_deepeval

results = load_deepeval("evals/test_run_20261223_101500.json", metric="Correctness [GEval]")
labels, verdicts = results.save("deepeval-judge")  # labels.jsonl and verdicts.jsonl

for item in results.items:  # what to label, without the metric's verdict
    print(item.id, item.input, item.output, sep="\n", end="\n\n")
```

Fill in `human_label` (1 for pass, 0 for fail) in `labels.jsonl`. Judge the same question the metric
was asked, without looking at its verdict, and label outputs it passed as well as ones it failed.
Lines you leave as `null` count as excluded. `save` refuses to overwrite a `labels.jsonl`.

The labels belong to these outputs. If you run DeepEval again and the outputs change, label them
again.

## 3. Measure the agreement

```bash
judge-checker validate --labels deepeval-judge/labels.jsonl --verdicts deepeval-judge/verdicts.jsonl
```

`--fail-under-kappa` turns this into a CI gate.

## What is compared

**Which metric is the judge.** The only metric in the run, or the one you name with `metric`, spelled
as in the file. DeepEval usually adds ` [GEval]` to the name of a G-Eval metric.

**Pass and fail.** The metric's own `success`, as DeepEval recorded it. The adapter does not compare
the score with the threshold itself, because the direction depends on the version. Since 4.2.0 every
metric passes at or above its threshold. Before that, some metrics (such as Hallucination, Bias,
Toxicity and Misuse) passed at or below it, and the file does not say so. Strict mode needs no
special rule: it changes the threshold and the score, and `success` already reflects both.

**Not the test case's `success`.** That one combines all metrics, turns false when a metric errors,
ignores metrics marked `flaky`, and starts as true before any metric has run.

**Conversations.** Each conversational test case is one item. Its output is the whole conversation
and its input is the scenario. Ids are `conversation-<order>`, and `test-case-<order>` for the others,
because DeepEval numbers the two lists separately.

**Cached results.** With `deepeval test run -c`, DeepEval reuses a metric's earlier result for an
identical test case and metric. That is the judge's own verdict, so it counts. The file does not mark
it as cached.

Test cases that cannot be compared are listed by id and never counted as a pass or a fail:

| Field | Test cases |
|---|---|
| `judge_errors` | The metric failed or timed out. DeepEval stores this as `success: false` with an `error`. |
| `no_verdict` | The metric ran but has no pass or fail: it is score-only (`threshold=None`), or it recorded no score, which can happen in a traced run when your app itself failed. DeepEval's own totals count a missing score as an error. |
| `not_run` | No result from this metric: it was skipped (`skip_on_missing_params`), or not used for this test case. |
| `several_judges` | Several results under this name. Give the metrics different names. |

`no_output` lists test cases that do have a verdict but were saved without an output, for example
when the metric judged retrieval or tool calls. Leave their label as `null` unless you can judge them
from the rest of the item.

## Limits

- DeepEval leaves a test case out of the file when all its metrics were skipped and it has no trace.
  Those cannot be listed.
- Metrics on single spans of a trace are not read. They judge one step, not the output.
- Expectations and classifiers are stored apart
  from metrics and are not read.
- Images and PDFs appear as DeepEval's placeholder, such as `[DEEPEVAL:IMAGE:<id>]`.
- DeepEval's TypeScript package is documented to save the same data. The adapter was written from the
  Python source only. Arena comparisons (`compare()`) were not checked either.
- The intervals treat items as independent. Many test cases built from one input make them narrower
  than they should be.
