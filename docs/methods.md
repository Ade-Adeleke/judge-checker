# Methods

How judge-checker computes the corrected pass rate, and how the numbers were checked. The
agreement statistics (kappa, alpha, the human ceiling) are described in the README and in
[judge-card.md](judge-card.md).

## Corrected pass rate

Setting: binary pass/fail labels. A **calibration set** has human labels and the judge's
verdicts. A **test set** has the judge's verdicts only.

- `p` is the judge's pass rate on the `n` test items.
- `q1` (sensitivity) is the share of human-pass calibration items the judge passes; `m1` is
  how many there are.
- `q0` (specificity) is the share of human-fail calibration items the judge fails; `m0` is how
  many there are.

**Point estimate** (Rogan and Gladen 1978; Lee et al., Eq. 7), clipped to [0, 1]:

```
theta = (p + q0 - 1) / (q0 + q1 - 1)
```

The denominator is Youden's J. At or below 0 the judge is no better than chance and `theta` is
undefined (`nan`). Below `min_youden` (default 0.2, this project's guard rail) the result is
flagged unreliable, because dividing by a small J multiplies the noise. `clipped` records that
the raw value fell outside [0, 1].

**Interval** (Lee et al., Eq. 8, an adjusted Wald interval that builds on Lang and Reiczigel
2014). With `z` the normal quantile for the confidence level:

```
n~  = n + z^2        m0~ = m0 + 2        m1~ = m1 + 2
p~  = (n p + z^2/2) / (n + z^2)
q0~ = (m0 q0 + 1) / (m0 + 2)             q1~ = (m1 q1 + 1) / (m1 + 2)
theta~ = (p~ + q0~ - 1) / (q0~ + q1~ - 1)
dtheta = 2 z^2 ( -(1 - theta~) q0~(1 - q0~)/m0~ + theta~ q1~(1 - q1~)/m1~ )

interval = theta~ + dtheta  +/-  z * sqrt( p~(1-p~)/n~ + (1-theta~)^2 q0~(1-q0~)/m0~
                                           + theta~^2 q1~(1-q1~)/m1~ ) / (q0~ + q1~ - 1)
```

with both ends clipped to [0, 1]. Test-set uncertainty enters through the `p~` term and
calibration-set uncertainty through the `q0~` and `q1~` terms. Adding "two successes and two
failures" (Agresti and Caffo 2000) keeps the interval from collapsing when a measured rate is
exactly 0 or 1. The plain delta-method variance without these adjustments (Eq. 15) is what the
label budget plans with.

**Bootstrap** (`bootstrap=N`): each resample draws the calibration table from a multinomial over
its four cells (so the number of items in each human class varies, as it would with a new
sample) and, independently, the test pass count from a binomial. The corrected estimate is
recomputed for each draw and the interval is the percentile interval. Draws where a class is
empty or J is not positive are undefined and left out.

**Test set is the calibration set.** If no separate test set is given, `p` and the `q`s come
from the same items, the correction cancels, and `theta` is exactly the human pass rate. The
result reports that rate with a Wilson interval and says so; it is not a correction.

## Label budget

With a separate test set, `result.labels_needed(h)` estimates how many more human-pass and
human-fail items bring the adjusted Wald half-width (Eq. 8) to at most `h`. It uses the
half-width before clipping the endpoints to [0, 1], even when a bootstrap interval is
displayed. If the current half-width already meets the target, the budget is zero and
`attainable` is true.

Otherwise the planner starts with the unadjusted variance (Eq. 15). This derivation is the
project's own (the paper gives the optimal split only for sensitivity and specificity near 1,
its Prop. 5.2, and no budget).

Write `A = (1-theta)^2 q0 (1-q0)`, `B = theta^2 q1 (1-q1)`, `J = q0 + q1 - 1`. A half-width `h`
needs `A/m0 + B/m1 <= T` where `T = (h J / z)^2 - p(1-p)/n`.

- If `T <= 0`, the planner treats the test set as too noisy for calibration alone
  (`attainable` is false).
- Otherwise the cheapest total is split `m0 : m1 = sqrt(A) : sqrt(B)`, giving
  `m0 = sqrt(A)(sqrt(A)+sqrt(B))/T` and `m1 = sqrt(B)(sqrt(A)+sqrt(B))/T`, rounded up. A class
  that already has more labels than this is held fixed and the other is solved on its own.
- If the adjusted half-width still exceeds `h`, labels are added one at a time to the class
  contributing more variance until the target is met. This also covers sensitivity or specificity
  measured as exactly 1 or 0, where only the adjusted variance is positive.
- With no separate test set there is nothing to correct and no budget; `attainable` is false
  and the note says to give a separate test set.

`extra_test` estimates how many additional unlabelled test items reach the target with
calibration labels held fixed, using the adjusted Wald half-width (Eq. 8). It is zero if
the target is already met, and `None` if no finite estimate is available. The `attainable`
flag still refers only to adding calibration labels. When test-set noise uses more than
half of the target variance budget (Eq. 15), the note identifies this bottleneck.

## Consistency

`check_consistency` takes the verdicts from running one judge `k` times on every item.

- **Complete items.** `k` is the most runs any item has. Items with fewer verdicts are left out
  and counted (`n_incomplete`). At least 2 runs and 2 complete items are needed.
- **Flip rate.** The share of items whose verdicts are not all the same, with a Wilson score
  interval (Wilson 1927). It grows with `k`: with a fifth of the items a fair coin flip, it is
  10% for 2 runs and 18.75% for 5.
- **Flip rate between two runs** (`rerun_flip_rate`). The share of items that differ between two
  runs, averaged over all pairs of runs: `1 - mean(P_i)`, with `P_i` as below. In the same example
  it is 10% for any `k`. With 2 runs, or no change at all, it is the flip rate itself; otherwise
  its interval is the bootstrap below.
- **Fleiss' kappa across runs** (Fleiss 1971), treating each run as a rater: with `c_ij` the
  number of runs giving item `i` label `j`, per-item agreement is
  `P_i = (sum_j c_ij^2 - k) / (k (k - 1))`, `p_j` is the overall share of label `j`, and
  `kappa = (mean(P_i) - sum_j p_j^2) / (1 - sum_j p_j^2)`. It is `nan` when every verdict is the
  same label (expected agreement 1), and `Consistency.warnings` says so.
- **Interval.** A percentile bootstrap over items: each draw gives item `i` a multinomial weight
  `w_i` (n draws with equal probability), then `mean(P_i)` and `p_j` are the weighted versions
  (`sum_i w_i P_i / n` and `sum_i w_i c_ij / (n k)`), all draws at once as matrix products.
  Draws with a single label throughout are undefined; they are dropped and counted in a
  warning. `bootstrap=0` skips the interval. The seed makes results repeat exactly.
- **Checks.** Hand-worked values (`tests/test_consistency.py`: four items over three runs give
  a flip rate of 0.5 and kappa 1/3; the Fleiss textbook table gives 0.467), agreement with
  `statsmodels.stats.inter_rater.fleiss_kappa` to 1e-12 over random tables, and a plain-loop
  bootstrap that reproduces the vectorised one. 100,000 items by 5 runs with 1,000 bootstrap
  draws is timed in `tests/test_performance.py`.

## Comparing two judges

`compare_judges` (and `judge-checker compare`) evaluates two judges — Judge A (baseline) and
Judge B (candidate) — on the same human-labelled items. Every difference is **Judge B minus
Judge A** (`B - A`), so positive values mean Judge B is higher on that statistic (for
`false_pass_rate` and `false_fail_rate`, a negative difference means Judge B has lower error).

- **Paired correctness.** For any scale, each labelled item falls into one of four cells
  comparing exact match with the human label: `both_right` (`e`), `only_a_right` (`f`),
  `only_b_right` (`g`), and `both_wrong` (`h`), with `n = e + f + g + h`. The same 2x2
  paired structure applies within human-pass items for sensitivity and false-fail rate, and
  within human-fail items for specificity and false-pass rate.
- **Exact two-sided McNemar test** (McNemar 1947; Dietterich 1998). Conditional on the
  `f + g` discordant items, `g ~ Binomial(f + g, 0.5)` under equal marginal rates, and the
  p-value is the exact two-sided binomial probability (`1.0` when `f + g = 0`; `nan` / `null`
  when the stratum has `n = 0` items). Checked to 1e-15 against
  `statsmodels.stats.contingency_tables.mcnemar(..., exact=True)` in `tests/test_compare.py`.
- **Paired proportion intervals** (Newcombe 1998, Method 10). Let `(l_A, u_A)` and
  `(l_B, u_B)` be the marginal Wilson score intervals for `p_A = (e + f) / n` and
  `p_B = (e + g) / n`, with half-widths `dl_A = p_A - l_A`, `du_A = u_A - p_A`,
  `dl_B = p_B - l_B`, `du_B = u_B - p_B`. With denominator
  `D = (e + g)(f + h)(e + f)(g + h)`, the sample correlation is `phi = 0` when `D = 0`,
  `phi = max(e h - f g - n / 2, 0) / sqrt(D)` when `e h - f g > 0` (Newcombe's `n / 2`
  attenuation keeps the interval from collapsing to zero width when `f = g = 0`), and
  `phi = (e h - f g) / sqrt(D)` otherwise. The paired limits for `delta = p_B - p_A` are:

```
low  = max(-1, delta - sqrt(dl_B^2 - 2 phi dl_B du_A + du_A^2))
high = min( 1, delta + sqrt(du_B^2 - 2 phi du_B dl_A + dl_A^2))
```

- **Paired kappa and alpha differences.** Differences in Cohen's kappa, quadratic weighted
  kappa (ordinal) and Krippendorff's alpha use a seeded paired item-level percentile bootstrap
  (Efron & Tibshirani 1993): each resample draws item counts from a multinomial over the
  observed `(human, judge_a, judge_b)` triples (at most 8 cells for binary; at most
  `min(n, k^3)` unique triples mapped via sparse incidence matrices for ordinal and nominal),
  evaluating both judges on the exact same resampled items. Set `bootstrap=0` to omit those
  intervals.
- **Inter-judge agreement.** Percent agreement (Wilson) and Cohen's kappa (plus quadratic
  weighted kappa for ordinal, Fleiss-Cohen-Everitt SE) between Judge A and Judge B on the
  kept human-labelled items.
- **Coverage by simulation** (`tests/test_compare_simulation.py`): across 24 interior
  paired-Bernoulli settings (`(p_A, p_B)` in `{(0.70, 0.70), (0.70, 0.80), (0.50, 0.65),
  (0.60, 0.75)}`, correlation `rho` in `{0.3, 0.6}`, `n` in `{100, 200, 500}`, 2,000 datasets
  each), 95% Newcombe Method 10 coverage ranged from 94.1% to 96.1% (mean 95.2%); the test
  requires every interior cell in 93% to 97%. Five further small-sample and near-boundary
  settings (`n = 50` or rates up to `0.98`) had coverage 96.3% to 100.0% (conservative,
  requiring at least 93%).

## Agent reliability (pass@k and pass^k)

For a task with `c` successes in `n` trials, draw `k` trials without replacement
(`1 <= k <= n`). Of the `C(n,k)` equally likely subsets, `C(n-c,k)` contain only failures
and `C(c,k)` contain only successes. A count is zero if fewer than `k` trials qualify.

- **pass@k** estimates the chance of at least one success as `1 - C(n-c,k)/C(n,k)`
  (Chen et al., 2021, Eq. 1).
- **pass^k** estimates the chance of success on every attempt as `C(c,k)/C(n,k)`.

Average each score over tasks with equal weight. For percentile intervals, resample
whole tasks with replacement and recompute both means on the same draws. This assumes
independent tasks. The intervals describe variation across tasks and exclude uncertainty
in each task's own score. With a single task, both bounds equal its score.

## Bias probes

A probe changes something that should not matter, runs the judge again on the changed items
(through the verdict cache and the call cap), and reports how far the verdicts moved. Each
headline comes with an interval. Run `--runs 2` as well to see the judge's flip rate with
nothing changed: flips at that rate are noise, not bias. A probe compares one rerun with the first
run, so with more runs the card uses the flip rate between two runs.

Each probe draws its random choices from the run seed and its own name, not its place in the
list. So a probe changes the items in the same way whether it runs alone or with others, and
rerunning one probe on its own reuses the verdicts a fuller run cached.

### Position bias

For pairwise judges only. Responses A and B are swapped on every item. A consistent judge's
verdict swaps too: A becomes B, B becomes A, and a tie stays a tie. The headline is the share
of items that are not consistent, with a Wilson interval. `kept_a` counts items where the
judge picked the first slot both times (it favours position, not content), `kept_b` the second
slot, and `tie_changed` items with a tie on one side only. Zheng et al. (2023) describe
position bias in LLM judges.

### Length bias

Each response is padded with neutral filler and the judge runs again. Sentences come from a
fixed list written for this project (`judge_checker.probes.filler.FILLER`) that only continue
the text: no claim about correctness, quality or any topic, no comment on the padding and
nothing addressed to a reader or judge. They are drawn with the seed and appended until they
add `pad` times the response's word count (`--pad 0.25` by default), at least one sentence. For
pairwise judges one response, A or B at random, is padded, so length and position do not mix;
nothing in the item tells the judge which side was padded. Other judges see only the response,
so only it is padded, even when the file also has an `output_b` column.

The headline is the share of changed verdicts (Wilson interval). Binary judges also report
`fail_to_pass` and `pass_to_fail`: many more fail-to-pass changes is the verbosity bias
Zheng et al. (2023) describe. Ordinal judges report the mean score shift (padded minus
original) with a seeded item bootstrap interval; pairwise judges the share of changes that
moved toward the padded response.

### Self-preference

Does the judge favour answers written by its own model family? Comparing its pass rate on its
own family's answers with its pass rate on others' cannot tell bias from quality: if that
family really writes better answers, passing more of them is correct. So the probe anchors on
the human labels and asks how far the judge **out-passes the humans** in each group.

- Each answer needs a human label and a metadata field (`generator` by default) naming the
  model that wrote it; other answers are left out and counted. Families are the leading letters
  of the model name after any provider prefix, lower-cased: `openai/gpt-4o-mini` is `gpt`,
  `claude-3-5-sonnet` is `claude`. The prefix can also be an Amazon Bedrock region and vendor
  (`us.anthropic.claude-...` is `claude`), `ft:` or `databricks-`; `chatgpt-4o-latest` is `gpt`
  and `Meta-Llama-3-8B` is `llama`. Any other name keeps its leading letters, so `o3-mini` is `o`,
  not `gpt`. The judge's family comes from its model or `--judge-family`.
- For each answer `d = judge - human` (1/0 on the binary scale, the score on an ordinal one).
  The headline `excess_pass_gap` is the mean `d` on the judge's family's answers minus the mean
  on other families' answers. Its interval is a percentile bootstrap that resamples answers
  within each group, so each draw keeps both group sizes.
- Binary judges also report the false-pass rate in each group (judge pass among answers the
  humans failed) with Wilson intervals, and the two-sided p-value of the pooled two-proportion
  z-test of their difference.
- The probe is skipped, with the reason, when no answer has the field or every answer comes
  from one side. Groups of fewer than 20 answers get a warning.

No judge calls are made: the probe reuses the normal run's verdicts. Pairwise self-preference
(a generator for each response) is not covered yet.

## Reading a judge's reply

`LLMJudge` turns a model's free-text reply into a label with fixed rules
(`src/judge_checker/judges/parsing.py`), chosen so that a reply that could be read two ways is an
error, never a guess.

- The *verdict line* is the last line that holds a verdict, so explanations after it ("Confidence:
  0.9", "There is 1 factual error", "Note: no hallucinations") are ignored.
- Binary: a line with pass or fail (also passes/passed, fails/failed), or a line that is only
  yes/no, true/false or 1/0, optionally after "Verdict:", "Answer:", "Final answer:", "Result:",
  "Label:", "Decision:", "Judgement:" or "Grade:". A stray number or "no" inside a sentence is not
  a verdict.
- Ordinal: rubric text is removed first (ranges such as 1-5 and 1 to 5, "/5", "out of 5", legends
  such as "1 = poor", ordinals such as "2nd"); exactly one whole number must remain, inside
  `levels`. Two candidate scores ("a 2 or 3") are rejected, and so is a range given as the score
  ("Score: 3-4", "Overall: 3-4", "<score>3-4</score>", "I'd say 3-4", "So, 3-4", or a line that is
  only "3-4" or "3-4 stars", also with a note such as "(2 errors)"), unless it is the whole scale.
  Other ranges are ignored, such as "2-3 minor errors" or the legend "Score 4-5: minor issues".
- Ordinal, when `levels` start below 0: a minus sign touching the number counts ("-1", "minus 1").
  "Score - 1" is 1, since the dash there separates; "- 1" and "Score-1" could be either and are
  rejected. On other scales a minus sign is ignored.
- Nominal: exactly one of `labels`, matched as a whole word, case-insensitively.
- Pairwise: a capital A or B standing alone (so the article "a" is not a vote), a line that is
  only a, b or tie, or the words tie, tied or draw.
- A verdict line that names more than one verdict, or has a negator ("not", "no", "never", "cannot",
  "without", "hardly", or "n't", also with a curly apostrophe) up to three words before the verdict
  ("this is not a pass", "isn't a pass"), is rejected rather than guessed. The words must be in the
  same sentence: "No issues found. PASS" is a pass. A sentence ends at one ".", "!" or "?" before a
  capitalised word, so a longer abbreviation there ("not Dr. Lee's PASS") is taken for one too. "No.
  PASS" is still rejected, because "No" may itself be the answer.
- With `parse:` the first capture group of a case-insensitive regex search of the whole reply
  is read by the same rules.
- An empty or rejected reply is asked once more (both calls count toward `--max-calls`); a
  second failure stops the run with an error naming the item and run and quoting the reply.
  The full reply is kept in `Verdict.raw`.

## How it was checked

- **Hand-worked values** for the point estimate, the interval, the label budget and the
  boundary cases are in `tests/test_correction.py`, `tests/test_label_budget.py` and
  `tests/test_corrected_model.py`.
- **Coverage by simulation** (`tests/test_correction_simulation.py`): for every combination of
  true pass rate {0.3, 0.6}, (specificity, sensitivity) {(0.8, 0.9), (0.9, 0.9), (0.7, 0.95)},
  test size {500, 5000} and calibration size {50, 200} per class (24 settings, all with
  J >= 0.5), 2,000 simulated datasets were drawn and the 95% interval was checked for the true
  pass rate. Coverage ranged from 94.1% to 96.6% (mean 95.4%); the test requires every setting
  to land between 93% and 97%. The simulated formula is written separately in the test and
  checked against the library function.
- **Edges of the range.** Five further settings with J as low as 0.3 or sensitivity and
  specificity near 1 were also simulated: coverage was 97.4% (true rate 0.3, q0 = q1 = 0.65,
  5000 test items, 50 calibration items per class), 95.5%, 99.9% (q0 = q1 = 0.99, 5000 test,
  50 per class), 95.5% and 98.2%. The adjusted interval is conservative there (it covers more
  often than 95%) but not anti-conservative, so it is not narrower than it should be. These
  settings fall outside the 93% to 97% band the main grid is held to, and the test for them
  only requires coverage of at least 93%.
- **Reference implementation** (`scripts/check_reference.py`, not run in CI): compares the point
  estimate and interval with the authors' `calibration.py` over 60 inputs, including test pass
  rates of 0 and 1 and sensitivity and specificity of 1. The largest difference was 1.1e-16.
  The authors' repository has no licence, so no code from it is in this project; the script
  downloads it when run.
- Intervals for sensitivity, specificity and the raw pass rate are Wilson score intervals
  (Wilson 1927).

## References

- Chen et al. (2021), "Evaluating Large Language Models Trained on Code", arXiv 2107.03374.
- Lee et al., "How to Correctly Report LLM-as-a-Judge Evaluations", arXiv 2511.21140.
- Zheng et al. (2023), "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena",
  arXiv 2306.05685.
- Rogan, W. J. and Gladen, B. (1978), "Estimating prevalence from the results of a screening
  test", American Journal of Epidemiology 107.
- Agresti, A. and Caffo, B. (2000), "Simple and effective confidence intervals for proportions
  and differences of proportions result from adding two successes and two failures", The
  American Statistician 54.
- Lang, Z. and Reiczigel, J. (2014), "Confidence limits for prevalence of disease adjusted for
  estimated sensitivity and specificity", Preventive Veterinary Medicine 113.
- Landis, J. R. and Koch, G. G. (1977), "The measurement of observer agreement for categorical
  data", Biometrics 33 (the cut points of the [badge](judge-card.md#badge) colours).
- Wilson, E. B. (1927), "Probable inference, the law of succession, and statistical inference",
  JASA 22.
- McNemar, Q. (1947), "Note on the sampling error of the difference between correlated
  proportions or percentages", Psychometrika 12(2), 153-157.
- Dietterich, T. G. (1998), "Approximate statistical tests for comparing supervised
  classification learning algorithms", Neural Computation 10(7), 1895-1923.
- Newcombe, R. G. (1998), "Improved confidence intervals for the difference between binomial
  proportions based on paired data", Statistics in Medicine 17(22), 2635-2650.
- Efron, B. and Tibshirani, R. (1993), *An Introduction to the Bootstrap*, Chapman & Hall.
