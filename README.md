# judge-checker

**Check whether your LLM judge can be trusted, and correct the scores it produces.**

Every eval tool asks an LLM for a score. judge-checker tells you whether to believe it.

> **Status: early development.** The 0.0.1 release on PyPI is a placeholder. From a clone you
> can already validate a judge against human labels on pass/fail, ordinal (for example 1 to 5)
> and nominal scales: `judge-checker validate` writes a judge card (JSON and Markdown). Running
> judges, corrected pass rates and bias probes are planned.

## Quick start

You have human labels and verdicts your judge already produced (no LLM calls needed).

```bash
git clone https://github.com/Ade-Adeleke/judge-checker && cd judge-checker
pip install -e .
judge-checker validate --labels examples/labels.jsonl --verdicts examples/verdicts.jsonl
```

This prints a Markdown judge card (excerpt):

```text
# Judge card: judge

- Labels: labels.jsonl (annotator: human)
- Verdicts: verdicts.jsonl
- Items: 196 used of 200 labelled (4 excluded: missing human label)
- Intervals: 95% analytic (Wilson; Fleiss-Cohen-Everitt for kappa)

## Agreement with human labels

| Statistic | Estimate | 95% CI | n |
|---|---|---|---|
| Percent agreement (not chance-corrected) | 0.842 | 0.784 to 0.886 | 196 |
| Cohen's kappa | 0.680 | 0.577 to 0.783 | 196 |
| Sensitivity | 0.877 | 0.801 to 0.927 | 106 |
| Specificity | 0.800 | 0.706 to 0.870 | 90 |
| False-pass rate | 0.200 | 0.130 to 0.294 | 90 |
| False-fail rate | 0.123 | 0.073 to 0.199 | 106 |

## Confusion matrix

| | Judge pass | Judge fail |
|---|---|---|
| Human pass | 93 | 13 |
| Human fail | 18 | 72 |
```

The full card also lists warnings and the method behind every number. `examples/` holds a
synthetic dataset (regenerate it with `python examples/make_example.py`).

### Ordinal and nominal scales

For scores such as 1 to 5, add `--scale ordinal`. Close misses count for less than far misses
(quadratic weighted kappa), and Krippendorff's alpha is reported too:

```bash
judge-checker validate --scale ordinal \
  --labels examples/ordinal_labels.jsonl --verdicts examples/ordinal_verdicts.jsonl
```

```text
## Agreement with human labels

| Statistic | Estimate | 95% CI | n |
|---|---|---|---|
| Percent agreement (not chance-corrected) | 0.760 | 0.696 to 0.815 | 196 |
| Cohen's kappa | 0.673 | 0.592 to 0.754 | 196 |
| Weighted kappa (quadratic) | 0.927 | 0.904 to 0.949 | 196 |
| Krippendorff's alpha (ordinal) | 0.894 | 0.845 to 0.928 | 196 |

## Confusion matrix

| | Judge 1 | Judge 2 | Judge 3 | Judge 4 | Judge 5 |
|---|---|---|---|---|---|
| Human 1 | 12 | 3 | 0 | 0 | 0 |
| Human 2 | 4 | 13 | 4 | 0 | 0 |
| Human 3 | 0 | 2 | 27 | 3 | 0 |
| Human 4 | 0 | 0 | 6 | 32 | 11 |
| Human 5 | 0 | 0 | 0 | 14 | 65 |
```

The scale is the whole numbers from the lowest to the highest score seen; declare it with
`--levels 1-7` if some levels never appear. For unordered categories (for example
`safe`/`spam`/`unsafe`) use `--scale nominal`; the judge may use a category the humans never did.
A scale may have at most 101 levels (enough for 0 to 100 scores), so a mistyped score such as `100000` is an error rather than a hang. If the judge uses a nominal category no human used, the card warns, since it is often a spelling difference such as `1.0` against `1`.
The `--fail-under-kappa` gate uses the weighted kappa for ordinal scales.

### Options

| Flag | Meaning |
|---|---|
| `--out DIR` | Write `card.json` and/or `card.md` into `DIR` (created if needed). Without it the card is printed. |
| `--format md,json` | Which formats to produce (default `md`). Several formats need `--out`. |
| `--ci 0.95` | Confidence level. |
| `--scale binary\|ordinal\|nominal` | The label scale (default `binary`). |
| `--levels MIN-MAX` | Ordinal scale, such as `1-5` (default: the scores seen). |
| `--bootstrap N --seed S` | Seeded bootstrap over items (`N` from 100 to 1,000,000; `S` of 0 or more). Default: off for binary (analytic intervals); 1000 resamples for Krippendorff's alpha on ordinal and nominal scales. |
| `--annotator NAME` | Which annotator to compare with, when the labels file has several. |
| `--judge-id NAME` | Which judge to validate when the verdicts file has a `judge_id` column with several judges; otherwise just a name for the judge. |
| `--fail-under-kappa X` | Exit with code 1 if kappa is below `X` or cannot be computed (quadratic weighted kappa for ordinal, Cohen's kappa otherwise). |

Exit codes: `0` ok, `1` a gate failed (the card is still written), `2` bad input or usage.
Same inputs and seed give byte-identical cards.

### In CI

```yaml
- run: >
    judge-checker validate --labels labels.jsonl --verdicts verdicts.jsonl
    --out judge-card --format json,md --fail-under-kappa 0.6
```

### From Python

```python
from judge_checker import validate

card = validate("examples/labels.jsonl", "examples/verdicts.jsonl", fail_under_kappa=0.6)
k = card.agreement.cohen_kappa
print(
    f"kappa {k.value:.2f} (95% CI {k.ci_low:.2f} to {k.ci_high:.2f}), "
    f"gates passed: {card.gates_passed}"
)
```

```text
kappa 0.68 (95% CI 0.58 to 0.78), gates passed: True
```

`card.to_json()` and `card.to_markdown()` render the card. The JSON is strict (undefined
numbers are `null`), carries a `schema_version`, and is described in
[docs/judge-card.md](docs/judge-card.md). Lower-level pieces (`load_labels`, `load_verdicts`,
`align_verdicts`, `binary_agreement`) are exported too.

## What is measured

**Binary (pass/fail):** percent agreement (reported, but flagged as not chance-corrected),
Cohen's kappa, the confusion matrix, sensitivity, specificity, and the false-pass and
false-fail rates. Intervals are analytic (Wilson for proportions; the Fleiss-Cohen-Everitt
standard error for kappa) or a seeded bootstrap over items.

**Ordinal and nominal:** percent agreement, Cohen's kappa, quadratic weighted kappa (ordinal),
Krippendorff's alpha (ordinal or nominal level) and the confusion matrix. Kappa intervals are
analytic; alpha's interval is a seeded bootstrap over items.

Kappa is checked against scikit-learn, its standard error against statsmodels and alpha
against the `krippendorff` package in the test suite. Statistics that cannot be computed (for
example specificity when humans marked nothing fail) are reported as undefined with a warning,
never as a silent zero.

## Input files

JSONL or CSV, in two shapes:

- **wide:** `id` plus `human_label` (one annotator) or `human_label_<annotator>` columns.
  Optional `input`, `output`, `reference`; other columns are kept as metadata.
- **long:** `id`, `annotator`, `label`, one row per label.

Verdicts: `id` and `judge_label` columns (optional `sample_index`, `judge_id`, `raw`). If the
file has several judges in a `judge_id` column, pick one with `--judge-id`.

Labels depend on the scale. Binary: `pass`/`fail`, `1`/`0` or `true`/`false` in any case.
Ordinal: whole numbers (`3`, `"3"` and `3.0` are the same). Nominal: any text or numbers
(trimmed, case-sensitive). An empty cell is a missing human label; the judge must answer every
item. Bad input fails with the file name and line number.

## Planned

- Pairwise (A/B) labels, combining several annotators, Fleiss' kappa and a human ceiling
- Running judges (LLM) and consistency checks
- Pass rates corrected for the judge's error rate, with confidence intervals
- Bias probes (position, length, self-preference)
- Adapters for Inspect, DeepEval, Promptfoo and MLflow
- HTML report and README badge

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

Apache-2.0
