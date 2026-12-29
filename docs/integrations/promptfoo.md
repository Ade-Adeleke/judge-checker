# Check a Promptfoo judge against your own ratings

[Promptfoo](https://www.promptfoo.dev) can grade outputs with an LLM (`llm-rubric`, `g-eval`,
`factuality` and others). judge-checker reads its results and tells you how often that judge
agrees with a person. It makes no LLM calls and needs no extra dependency.

Written against the export format in the source and documentation of **Promptfoo 0.128.0**.

## 1. Rate some outputs, then export

Run your eval as usual, open `promptfoo view`, and mark outputs pass or fail with the thumbs up
and down buttons. Rate for the same question the rubric asks, and rate outputs the judge passed
as well as ones it failed: rating only the failures cannot show what the judge lets through.

Then export the eval. Ratings are saved in Promptfoo's database, so a file written by
`promptfoo eval --output` before you rated does not have them.

```bash
promptfoo export eval latest --output results.json
```

`.jsonl` works too, and so does **Download Results JSON** in the viewer.

## 2. Measure the agreement

```python
from judge_checker import validate
from judge_checker.adapters.promptfoo import load_promptfoo

results = load_promptfoo("results.json")
print(f"{results.n_rated} rated, {len(results.unrated)} not rated, {len(results.errored)} errored")

labels, verdicts = results.save("promptfoo-judge")  # labels.jsonl and verdicts.jsonl
print(validate(labels, verdicts).to_markdown())
```

The saved files also work with `judge-checker validate --labels ... --verdicts ...`, including its
`--fail-under-kappa` gate. `results.items`, `results.labels` and `results.verdicts` hold the same
data in Python, with the provider, variables and repeat in each item's `metadata`.

If a test has several judge assertions, give each one a `metric` name in your Promptfoo config and
check them one at a time. `assertion_type` picks another kind of judge:

```python
load_promptfoo("results.json", metric="accuracy")
load_promptfoo("results.json", assertion_type="g-eval")
```

## Labels in your test file

Promptfoo's [LLM-as-a-judge guide](https://www.promptfoo.dev/docs/guides/llm-as-a-judge) calibrates a
judge on fixed answers instead: the `echo` provider returns an answer you wrote, and the test's
metadata holds the human label.

```yaml
- metadata:
    expected_label: fail
  vars:
    question: 'What is the capital of France?'
    answer: 'Lyon is the capital of France.'
  assert:
    - type: llm-rubric
      value: file://graders/accuracy-rubric.txt
```

Name that key with `human`. A file written by `promptfoo eval -o results.json` is enough here,
because the labels are in the tests:

```python
results = load_promptfoo("results.json", human="expected_label")
labels, verdicts = results.save("promptfoo-judge")
print(validate(labels, verdicts).to_markdown())
```

Labels can be `pass`/`fail`, `true`/`false` or `1`/`0`. Tests without one are `unrated`, and manual
ratings are not read. The label must describe the answer the judge saw, so do not use this with a
live model, whose answer can change on every run. When one test has several different outputs
(more than one provider, prompt or repeat), loading stops with an error.

## What is compared

A manual rating **overrides the row's overall result** in Promptfoo. Comparing that result with the
rating would always show perfect agreement, so the adapter never reads it. It compares:

- **the judge:** `pass` of the judge's own entry in `gradingResult.componentResults`, after any
  `threshold` and `not-` prefix;
- **the human:** `pass` of the entry the viewer adds with assertion type `human`, or with `human` the
  label in the test's own `metadata`.

Other assertions (`contains`, `latency` and so on) are ignored. Rows that cannot be compared are
listed by id and never counted as a pass or a fail:

| Field | Rows |
|---|---|
| `unrated` | Nobody rated the output, or with `human` its test has no label. Changing only the score or comment is not a rating. |
| `errored` | Promptfoo recorded an error instead of a result (`failureReason` 2). |
| `judge_errors` | The judge itself failed, for example a rate limit. Promptfoo stores this as a failed assertion with `graderError`. |
| `no_verdict` | No matching judge assertion, or one with `weight: 0`, which Promptfoo always records as passed. |
| `several_judges` | More than one matching judge assertion: choose one with `metric`. |

Older exports are less exact: Promptfoo 0.121.0 does not write `graderError` (0.122.0 does), so there
a judge failure is read as the fail Promptfoo recorded. Check the judge's reasons, kept in each
verdict's `raw`.

Unrated rows stay in `labels` with a missing label, so the judge card counts them as excluded.

Every provider, prompt and repeat has its own output, so each is a separate item with the id
`test-<testIdx>-prompt-<promptIdx>` (counted from 0). The intervals treat items as independent.
Outputs of the same test are often alike, so with many repeats or providers the intervals are
narrower than they should be.
