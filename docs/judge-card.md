# The judge card

`judge-checker validate` (or `judge_checker.validate()`) produces a judge card. It is rendered
as strict JSON (`card.json`) and Markdown (`card.md`). The card contains no timestamps and no
absolute paths, so the same inputs, flags and seed always give the same bytes.

## Schema version

`schema_version` is a string, currently `"1"`. It changes whenever a field is removed or its
meaning changes. Adding a field does not change it.

## Fields (JSON)

| Field | Meaning |
|---|---|
| `schema_version` | See above. |
| `judge_checker_version` | Package version that wrote the card. |
| `judge_id` | The judge validated: `--judge-id` (selects rows when the verdicts file names several judges), the verdicts' `judge_id` column, or `judge`. |
| `label_kind` | `binary`. |
| `labels_file`, `verdicts_file` | File base names only. |
| `annotator` | Whose human labels were compared with the judge. |
| `n_items_labelled` | Items in the labels file, including those with a missing label. |
| `ci_level` | Confidence level of every interval. |
| `interval_method` | `analytic` or `bootstrap`. |
| `bootstrap_resamples`, `seed` | Bootstrap settings (`0` resamples for analytic intervals). |
| `agreement.confusion` | `tp`, `fn`, `fp`, `tn` (human pass is the positive class) and `n_excluded` (items dropped for a missing human label). |
| `agreement.percent_agreement`, `cohen_kappa`, `sensitivity`, `specificity`, `false_pass_rate`, `false_fail_rate` | Each an estimate: `value`, `ci_low`, `ci_high`, `method`, `n`, `ci_level`. |
| `agreement.warnings` | Plain sentences about anything undefined or less trustworthy. |
| `gates` | One entry per CI gate: `name`, `threshold`, `value`, `passed`. Empty without gate flags. |

## Undefined values

JSON has no `NaN`, so a statistic that cannot be computed has `null` in `value`, `ci_low` and
`ci_high`, and a warning explains why. Read back, `null` becomes `nan`. A kappa gate on an
undefined kappa fails.

## Definitions

- sensitivity = P(judge pass | human pass); specificity = P(judge fail | human fail)
- false-pass rate = P(judge pass | human fail); false-fail rate = P(judge fail | human pass)
- Percent agreement is not chance-corrected; prefer Cohen's kappa.
- Cohen's kappa is exactly 0 when only one rater used a single class (its interval is then
  undefined). When humans and judge both used the same single class, kappa itself is undefined
  (`null`).
