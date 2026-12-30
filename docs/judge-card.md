# The judge card

`judge-checker validate` (or `judge_checker.validate()`) produces a judge card. It is rendered
as strict JSON (`card.json`) and Markdown (`card.md`). The card contains no timestamps and no
absolute paths, so the same inputs, flags and seed always give the same bytes.

## Schema version

`schema_version` is a string, currently `"1"`. It changes whenever a field is removed or its
meaning changes. Adding a field does not change it: the optional sections below were
added without a version change and are left out of the JSON when absent.

`judge-checker report card.json --format md` reads version `"1"` of any card.
Judge cards omit `card_type`. Comparison cards set it to `"comparison"` and reliability cards
set it to `"reliability"`.
An unknown type or a missing or unsupported version exits with code 2.
A saved failed gate is displayed as a failure, but rendering the report still exits
successfully. Run `validate` or `compare` to enforce gates in CI.

## Fields (JSON)

| Field | Meaning |
|---|---|
| `schema_version` | See above. |
| `judge_checker_version` | Package version that wrote the card. |
| `judge_id` | The judge validated: `--judge-id` (selects rows when the verdicts file names several judges), the verdicts' `judge_id` column, or `judge`. |
| `label_kind` | `binary`, `ordinal`, `nominal` or `pairwise` (the `--scale`). |
| `labels_file`, `verdicts_file` | File base names only. When a judge was run (`estimate`, `validate --judge`) `verdicts_file` reads `live run of <judge id>`. |
| `annotator` | Whose human labels were compared with the judge: one annotator's name, or `consensus (majority of 3 annotators: a, b, c)` (or `unanimous`) when the labels file has several and `--annotator` was not given. |
| `n_items_labelled` | Items in the labels file, including those with a missing label. |
| `ci_level` | Confidence level of every interval. |
| `interval_method` | `analytic`, `bootstrap` (binary with `--bootstrap`) or `mixed` (kappa and percent agreement analytic, with a bootstrap alongside: Krippendorff's alpha on ordinal and nominal scales, or the `human_agreement` block when there are several annotators). |
| `bootstrap_resamples`, `seed` | Bootstrap settings (`0` resamples for analytic intervals; for ordinal and nominal scales the default is 1000, used for alpha). |
| `agreement.confusion` | `tp`, `fn`, `fp`, `tn` (human pass is the positive class) and `n_excluded` (items dropped for a missing human label). |
| `agreement.percent_agreement`, `cohen_kappa`, `sensitivity`, `specificity`, `false_pass_rate`, `false_fail_rate` | Each an estimate: `value`, `ci_low`, `ci_high`, `method`, `n`, `ci_level`. |
| `agreement.warnings` | Plain sentences about anything undefined or less trustworthy. |
| `human_agreement` | Present only when the labels file has several annotators (left out of the JSON otherwise); see below. |
| `gates` | One entry per CI gate: `name`, `threshold`, `value`, `passed`. Empty without gate flags. `--fail-over-flip-rate R` adds `flip_rate <= R`. |
| `corrected_pass_rate` | Present only from `estimate` with `--test`: the corrected pass rate, raw pass rate, sensitivity, specificity, Youden's J, `reliable`, `clipped` and warnings (see `docs/methods.md`). |
| `label_budget` | With `corrected_pass_rate`: `extra_pass`, `extra_fail` and `extra_total` labels to reach `target_half_width` (`--target-half-width`, default 0.05), `attainable` for calibration labels alone, `extra_test` for additional unlabelled test items (`null` if no finite estimate), and a `note`. |
| `consistency` | Present only with `--runs` of 2 or more: `flip_rate`, `rerun_flip_rate` (the flip rate between two runs) and `fleiss_kappa` across runs, `runs`, `n_items`, `n_incomplete`, `flipped_ids` (first 10) and warnings. |
| `judge_settings` | Present only for an LLM judge: `model`, `temperature`, `seed`. |
| `probes` | Present only from `probe` (`judge-checker probe`): one entry per bias probe; see below. `--fail-over-bias X` adds a gate `<probe> \|<metric>\| <= X` for each probe that ran. |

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

## Ordinal and nominal cards

For `label_kind` of `ordinal` or `nominal`, `agreement` has these fields instead of the binary
ones:

| Field | Meaning |
|---|---|
| `scale` | `ordinal` or `nominal`. |
| `levels` | Level names in ascending order (ordinal: the scores; nominal: the categories, humans' first and then judge-only ones, each group sorted). |
| `confusion` | `k x k` counts; rows are human levels, columns judge levels. |
| `n_excluded` | Items dropped for a missing human label. |
| `percent_agreement`, `cohen_kappa` | Estimates (percent agreement is not chance-corrected). |
| `weighted_kappa` | Quadratic weighted kappa, ordinal only (`null` for nominal). |
| `krippendorff_alpha`, `alpha_level` | Alpha and its level of measurement (`ordinal` or `nominal`); its interval is a bootstrap percentile interval. |
| `warnings` | Plain sentences about anything undefined or less trustworthy. |

`--fail-under-kappa` gates `weighted_kappa` for ordinal cards and `cohen_kappa` otherwise; the
gate `name` says which. Cohen's kappa and weighted kappa are `0` with an undefined interval when
humans or the judge used a single category, and undefined when both did.

## Several annotators

When the labels file has two or more annotators the judge is compared with their consensus
(`--combine majority`, the default: the single most-voted label; or `unanimous`). Items with no
consensus (a tie or, for `unanimous`, any disagreement) or fewer than `--min-labels` labels are
excluded before the statistics, and `agreement.warnings` says how many. Items nobody labelled
stay in `agreement.confusion.n_excluded` (or `n_excluded` on ordinal and nominal cards).

`human_agreement` (present whenever there are two or more annotators, even with `--annotator`):

| Field | Meaning |
|---|---|
| `annotators`, `rule`, `min_labels` | The annotators, and the consensus rule and minimum used for the ceiling. |
| `fleiss_kappa` | Fleiss' kappa over the items labelled by every annotator (`n` is that count); `null` when no item was. |
| `krippendorff_alpha`, `alpha_level` | Alpha over every item with two or more labels; `ordinal` level on ordinal scales, `nominal` otherwise. |
| `ceiling`, `ceiling_kappa` | The mean over annotators of their kappa against the consensus of the others. `ceiling_kappa` is `weighted_kappa` for ordinal scales and `cohen_kappa` otherwise: the same kappa the judge is gated on. |
| `judge_like_for_like` | The judge's kappa against each annotator's leave-one-annotator-out consensus (on the items that annotator labelled), averaged. Compare this, not the judge's kappa against the full consensus, with `ceiling`: leave-one-out consensuses drop the items where the others tie, so the two figures are scored on different items. |
| `per_annotator` | One `{annotator, kappa}` per annotator: that annotator against the consensus of the others. A kappa that cannot be computed (no item to compare, or either side used a single category) is `null`, is left out of the `ceiling` average and `judge_like_for_like`, and has a warning. |
| `n_resamples` | Bootstrap resamples (the `--bootstrap` value, or 1000 when it is 0 or unset). |
| `warnings` | Anything undefined or averaged over fewer annotators. |

All intervals here are seeded item-level percentile bootstraps. A `judge_like_for_like` near the
`ceiling` means the judge agrees with the consensus about as well as a human annotator does
with the others; one far below it means the judge is doing worse than a typical human.

## Pairwise cards

For `label_kind` of `pairwise` the card is a nominal card (see above) whose `levels` are always
`["A", "B", "tie"]`, in that order, and whose `confusion` is always 3 by 3 (rows human, columns
judge) even when a category never occurs. `weighted_kappa` is `null`, `alpha_level` is
`nominal`, and the `--fail-under-kappa` gate uses `cohen_kappa`. Several annotators add
`human_agreement` exactly as for nominal scales.

## Bias probes

Each entry of `probes` describes one probe (see `docs/methods.md` for the methods):

| Field | Meaning |
| --- | --- |
| `name` | `position`, `length`, `self-preference`, or a custom probe's name. |
| `metric` | What `headline` measures: `flip_rate` (position, length) or `excess_pass_gap` (self-preference). |
| `headline` | An estimate (`value`, `ci_low`, `ci_high`, `method`, `n`, `ci_level`), or `null` when the probe was skipped. |
| `direction` | One sentence in words, such as `more passes when padded (8 fail to pass, 2 pass to fail)`. |
| `estimates` | Named estimates: `mean_shift` (length, ordinal), `toward_padded` (length, pairwise), `excess_own`, `excess_other`, `false_pass_own`, `false_pass_other` (self-preference). |
| `counts` | Named counts: `kept_a`, `kept_b`, `tie_changed` (position), `fail_to_pass`, `pass_to_fail` (length, binary), `own`, `other`, `left_out` (self-preference). |
| `p_value` | Self-preference on a binary scale: the two-proportion z-test of the false-pass rates; otherwise `null`. |
| `examples` | Up to 5 items that changed, in id order: `id`, `before`, `after` (for self-preference, the human label and the judge's). |
| `example_columns` | The two column names the Markdown card shows for `before` and `after`: `["Before", "After"]`, or `["Human", "Judge"]` for self-preference. |
| `n_items` | Items the probe scored. |
| `skipped` | Why the probe did not run, or `null`. |
| `warnings` | Notes such as items left out (with a separate note for model names that have no readable family) or small groups. The Markdown card shows them for skipped probes too. |

## Badge

`--format badge` (on `validate`, `estimate`, `probe` and `report`) and `card.to_badge()` turn a
judge card into JSON for a [shields.io endpoint badge](https://shields.io/badges/endpoint-badge).

- **Number:** the kappa that `--fail-under-kappa` gates, with its interval: `judge weighted kappa`
  for ordinal cards, `judge kappa` (Cohen's) otherwise. The confidence level is added when it is
  not 95%.
- **Colour:** the first row that applies.

| Card | Colour | Message |
|---|---|---|
| Any gate failed, including flip-rate and bias gates | red | ends with `gate failed` |
| Kappa is undefined | grey | `undefined` |
| Kappa has no interval (for example, one side used a single class) | grey | `0.00, no interval` |
| The judge agreed on every item | grey | `1.00 [1.00, 1.00], all 12 agree` |
| Lower end of the interval at least 0.8 | bright green | `0.90 [0.84, 0.96]` |
| at least 0.6 | green | |
| at least 0.4 | yellow | |
| at least 0.2 | orange | |
| below 0.2 | red | |

The cut points are those of Landis & Koch (1977), who called them arbitrary; a value exactly on
one reaches it, as for the gates. They are a convention, not proof that a judge is good enough
for your use; for that, set a gate. Passing a gate does not improve the colour. Perfect
agreement is grey because its interval has no width even for two items, so it says nothing about
how sure the number is.

Numbers have two decimals. A number just below a cut point, the gate's threshold or 1 is rounded
down, so 0.7996 shows as `0.79` and never as `0.80`.

`isError` is `true` when a gate failed or kappa is undefined. shields.io then ignores a colour or
message set in the badge's address.

The badge leaves out the card's warnings, the item count, the human agreement and the probe
results. Link it to the card. Comparison and reliability cards have no badge (exit code 2).

## Judge comparison cards

`judge-checker compare` and `judge_checker.compare_judges()` produce a separate card for
comparing two judges on the same human-labelled items. Look for `"card_type": "comparison"` in
JSON. All differences are Judge B minus Judge A (`B - A`).

| Field | Meaning |
| --- | --- |
| `card_type` | Always `"comparison"`. |
| `schema_version` | Comparison card schema, currently `"1"`. |
| `judge_checker_version` | Package version that wrote the card. |
| `label_kind` | `binary`, `ordinal`, `nominal` or `pairwise`. |
| `judge_a_id`, `judge_b_id` | Baseline (A) and candidate (B) judge ids. |
| `labels_file`, `verdicts_a_file`, `verdicts_b_file` | File base names only (`verdicts_a_file` and `verdicts_b_file` match when both judges come from one multi-judge file). |
| `annotator`, `n_items_labelled` | Annotator or consensus description, and total items in the labels file. |
| `ci_level`, `bootstrap_resamples`, `seed` | Confidence level and paired item-level bootstrap settings. |
| `comparison` | Paired statistics (`scale: "binary"` or `scale: "ordinal"\|"nominal"`): `paired_correctness`, individual `judge_a` and `judge_b` agreements, paired proportion differences (Newcombe Method 10 CI + exact McNemar `p_value`), paired kappa/alpha differences (paired bootstrap CI), `inter_judge` agreement, and `warnings`. |
| `gates` | One entry per CI gate: `--fail-under-delta-kappa X` adds `delta_weighted_kappa >= X` (ordinal) or `delta_cohen_kappa >= X` (other scales). |

Comparison cards render with `judge-checker report card.json --format md` and `--format html`
(as well as `card.to_markdown()` and `card.to_html()`). See [Methods](methods.md#comparing-two-judges)
for the paired estimators and simulation checks.

## Agent reliability cards

`judge-checker reliability` and `judge_checker.check_reliability()` produce a separate
card for repeated trials. Look for `"card_type": "reliability"` in JSON. Existing judge
cards do not have this field.

| Field | Meaning |
| --- | --- |
| `card_type` | Always `"reliability"`. |
| `schema_version` | Reliability card schema, currently `"1"`. |
| `judge_checker_version` | Package version that wrote the card. |
| `k` | Number of trials drawn per task, without replacement. |
| `seed`, `bootstrap_resamples` | Random seed and number of task resamples. |
| `pass_at_k`, `pass_power_k` | Mean probabilities of at least one success and of all successes, respectively. |
| `tasks` | All tasks in descending order of `pass_at_k - pass_power_k`. |

Each mean has a `value`, a task count `n`, a confidence level `ci_level`, bounds `ci_low`
and `ci_high`, and a `method` of `"task bootstrap (percentile)"`. With `--bootstrap 0`,
the bounds are `null` and the method is `"none"`.

Each task has an `id`, counts of `trials` and `successes`, the empirical `variance` of
its binary outcomes (`p(1-p)` for `p = successes/trials`), and numeric scores
`pass_at_k` and `pass_power_k`. See [Methods](methods.md) for the estimators.
