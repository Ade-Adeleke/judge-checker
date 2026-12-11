# judge-checker

**Check whether your LLM judge can be trusted, and correct the scores it produces.**

Every eval tool asks an LLM for a score. judge-checker tells you whether to believe it.

> **Status: early development.** The 0.0.1 release on PyPI is a placeholder. Binary agreement
> from existing verdicts works in Python today (install from a clone, below). The
> `judge-checker validate` command and the judge card are the next phase.

## What works today

You have human labels and verdicts your judge already produced (no LLM calls needed).
judge-checker loads both and reports how well the judge agrees with the humans, with a
confidence interval on every number.

```bash
git clone https://github.com/Ade-Adeleke/judge-checker && cd judge-checker
pip install -e .
```

```python
from judge_checker import align_verdicts, binary_agreement, load_labels, load_verdicts

labels = load_labels("examples/labels.jsonl")
verdicts = load_verdicts("examples/verdicts.jsonl")
judge = align_verdicts(labels, verdicts)

result = binary_agreement(labels.matrix[:, 0], judge)  # first (only) annotator
for name in ("cohen_kappa", "sensitivity", "specificity"):
    e = getattr(result, name)
    print(f"{name}: {e.value:.2f} (95% CI {e.ci_low:.2f} to {e.ci_high:.2f}, n={e.n})")
print(result.warnings)
```

```text
cohen_kappa: 0.68 (95% CI 0.58 to 0.78, n=196)
sensitivity: 0.88 (95% CI 0.80 to 0.93, n=106)
specificity: 0.80 (95% CI 0.71 to 0.87, n=90)
['4 items with a missing human label were excluded.']
```

`examples/` holds a synthetic dataset (regenerate it with `python examples/make_example.py`).

### Statistics

For binary (pass/fail) labels: percent agreement (reported, but flagged as not
chance-corrected), Cohen's kappa, the confusion matrix, sensitivity, specificity, and the
false-pass and false-fail rates. Intervals default to 95%. They are analytic (Wilson for
proportions; the Fleiss-Cohen-Everitt standard error for kappa), or a seeded bootstrap over
items with `binary_agreement(..., bootstrap=2000, seed=0)`. Kappa is checked against
scikit-learn and its standard error against statsmodels in the test suite. Statistics that
cannot be computed (for example specificity when humans marked nothing fail) come back as
`nan` with a warning, never as a silent zero.

### Input files

JSONL or CSV, in two shapes:

- **wide:** `id` plus `human_label` (one annotator) or `human_label_<annotator>` columns.
  Optional `input`, `output`, `reference`; other columns are kept as metadata.
- **long:** `id`, `annotator`, `label`, one row per label.

Verdicts: `id` and `judge_label` columns (optional `sample_index`, `judge_id`, `raw`).
Labels may be `pass`/`fail`, `1`/`0` or `true`/`false` in any case. An empty cell is a
missing label. Bad input fails with the file name and line number.

## Planned

- `judge-checker validate` and a judge card (JSON and Markdown)
- Ordinal and pairwise labels, several annotators, Krippendorff's alpha, a human ceiling
- Pass rates corrected for the judge's error rate, with confidence intervals
- Bias probes (position, length, self-preference)
- Adapters for Inspect, DeepEval, Promptfoo and MLflow

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

Apache-2.0
