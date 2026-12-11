# judge-checker

**Check whether your LLM judge can be trusted, and correct the scores it produces.**

Every eval tool asks an LLM for a score. judge-checker tells you whether to believe it.

> **Status: early development.** The 0.0.1 release on PyPI is a placeholder. From a clone you
> can already validate a judge against human labels: `judge-checker validate` writes a judge
> card (JSON and Markdown). Running judges, corrected pass rates and bias probes are planned.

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

### Options

| Flag | Meaning |
|---|---|
| `--out DIR` | Write `card.json` and/or `card.md` into `DIR` (created if needed). Without it the card is printed. |
| `--format md,json` | Which formats to produce (default `md`). Several formats need `--out`. |
| `--ci 0.95` | Confidence level. |
| `--bootstrap N --seed S` | Seeded bootstrap over items (`N` from 100 to 1,000,000; `S` of 0 or more) instead of analytic intervals. |
| `--annotator NAME` | Which annotator to compare with, when the labels file has several. |
| `--judge-id NAME` | Which judge to validate when the verdicts file has a `judge_id` column with several judges; otherwise just a name for the judge. |
| `--fail-under-kappa X` | Exit with code 1 if Cohen's kappa is below `X` (or cannot be computed). |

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

For binary (pass/fail) labels: percent agreement (reported, but flagged as not
chance-corrected), Cohen's kappa, the confusion matrix, sensitivity, specificity, and the
false-pass and false-fail rates. Intervals are analytic (Wilson for proportions; the
Fleiss-Cohen-Everitt standard error for kappa) or a seeded bootstrap over items. Kappa is
checked against scikit-learn and its standard error against statsmodels in the test suite.
Statistics that cannot be computed (for example specificity when humans marked nothing fail)
are reported as undefined with a warning, never as a silent zero.

## Input files

JSONL or CSV, in two shapes:

- **wide:** `id` plus `human_label` (one annotator) or `human_label_<annotator>` columns.
  Optional `input`, `output`, `reference`; other columns are kept as metadata.
- **long:** `id`, `annotator`, `label`, one row per label.

Verdicts: `id` and `judge_label` columns (optional `sample_index`, `judge_id`, `raw`).
Labels may be `pass`/`fail`, `1`/`0` or `true`/`false` in any case. An empty cell is a
missing label. Bad input fails with the file name and line number.

## Planned

- Ordinal and pairwise labels, several annotators, Krippendorff's alpha, a human ceiling
- Running judges (LLM) and consistency checks
- Pass rates corrected for the judge's error rate, with confidence intervals
- Bias probes (position, length, self-preference)
- Adapters for Inspect, DeepEval, Promptfoo and MLflow
- HTML report and README badge

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

Apache-2.0
