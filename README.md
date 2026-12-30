# judge-checker

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25670838.svg)](https://doi.org/10.5281/zenodo.25670838)
[![Example judge kappa 0.68, interval 0.58 to 0.78](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2FAde-Adeleke%2Fjudge-checker%2Fmain%2Fexamples%2Fbadge.json&label=example%20judge%20kappa)](#readme-badge)

**Check whether your LLM judge can be trusted, and correct the scores it produces.**

Every eval tool asks an LLM for a score. judge-checker tells you whether to believe it.

> **Status: v0.7 is released.** Install it with `pip install judge-checker`, or
> `pip install "judge-checker[llm]"` to run LLM judges. Validate a judge you have already run
> against human labels on pass/fail, ordinal (for example 1 to 5), nominal and pairwise (A/B/tie)
> scales, from one annotator or several (`judge-checker validate`), or describe an LLM judge in
> a YAML file and get agreement, consistency across runs and a pass rate corrected for the
> judge's error rate from one command (`judge-checker estimate`). `judge-checker probe` checks
> the judge for position, length and self-preference bias. Each run writes a judge card (JSON
> and Markdown), and `judge-checker report` turns a saved card into a printable HTML page
> (`pip install "judge-checker[html]"`). Adapters read the judges you already run in Promptfoo,
> Inspect, DeepEval and MLflow (`judge_checker.adapters`). For agents, `judge-checker reliability`
> reports pass@k and pass^k from repeated trials. `--format badge` gives a README badge, and a
> [GitHub Action](#github-action) gates pull requests on the judge. See the
> [roadmap](https://github.com/Ade-Adeleke/judge-checker/issues/40).

## Quick start

Before you install, consider starring the project on GitHub, which helps other people find it.

<a href="https://github.com/Ade-Adeleke/judge-checker"><img alt="The Star button is at the top right of the judge-checker page on GitHub" src="https://raw.githubusercontent.com/Ade-Adeleke/judge-checker/main/docs/images/star.svg" width="860"></a>

You have human labels and verdicts your judge already produced (no LLM calls needed).

```bash
pip install judge-checker
judge-checker example          # writes the synthetic example files to ./examples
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

The full card also lists warnings and the method behind every number. `judge-checker example`
writes a synthetic dataset to `./examples` (`--out DIR` picks another folder, `--force`
overwrites existing files). From a source checkout, regenerate it with
`python examples/make_example.py`.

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

### Pairwise (A/B/tie)

For comparisons where the judge, and the humans, pick response A, response B or a tie, use
`--scale pairwise`. Labels are `A`, `B` or `tie` in any capitalisation, and the scoring is the
nominal one (Cohen's kappa and Krippendorff's alpha, no weighting), always over the three
categories so the confusion matrix is 3 by 3 even if one never occurs:

```bash
judge-checker validate --scale pairwise \
  --labels examples/pairwise_labels.jsonl --verdicts examples/pairwise_verdicts.jsonl
```

```text
## Agreement with human labels

| Statistic | Estimate | 95% CI | n |
|---|---|---|---|
| Percent agreement (not chance-corrected) | 0.766 | 0.701 to 0.820 | 192 |
| Cohen's kappa | 0.646 | 0.556 to 0.736 | 192 |
| Krippendorff's alpha (nominal) | 0.646 | 0.553 to 0.733 | 192 |

## Confusion matrix

| | Judge A | Judge B | Judge tie |
|---|---|---|---|
| Human A | 58 | 5 | 4 |
| Human B | 15 | 50 | 8 |
| Human tie | 5 | 8 | 39 |
```

Several annotators work as for the other scales. This release does not yet probe position bias
(swapping A and B); that arrives with the bias probes.

### Several annotators

When the labels file has several annotators (`human_label_<name>` columns, or long format), the
judge is compared with their **consensus**: the label most annotators gave. Items where the
annotators tie are excluded and counted. The card also shows how well the humans agree with
each other, a yardstick for how much agreement to expect from a judge:

```bash
judge-checker validate \
  --labels examples/multi_labels.jsonl --verdicts examples/multi_verdicts.jsonl
```

```text
# Judge card: judge

- Labels: multi_labels.jsonl (annotator: consensus (majority of 3 annotators: ann1, ann2, ann3))
- Verdicts: multi_verdicts.jsonl
- Items: 197 used of 200 labelled (3 excluded: no consensus label)

## Agreement with human labels

| Statistic | Estimate | 95% CI | n |
|---|---|---|---|
| Percent agreement (not chance-corrected) | 0.766 | 0.703 to 0.820 | 197 |
| Cohen's kappa | 0.528 | 0.408 to 0.647 | 197 |
| Sensitivity | 0.782 | 0.696 to 0.849 | 110 |
| Specificity | 0.747 | 0.647 to 0.827 | 87 |

...

## Human agreement

| Statistic | Estimate | 95% CI | n |
|---|---|---|---|
| Fleiss' kappa | 0.654 | 0.563 to 0.737 | 161 |
| Krippendorff's alpha (nominal) | 0.682 | 0.597 to 0.759 | 199 |
| Human ceiling (mean leave-one-annotator-out Cohen's kappa) | 0.800 | 0.734 to 0.857 | 199 |
| Judge against the same leave-one-annotator-out consensuses | 0.595 | 0.475 to 0.699 | 199 |

| Annotator | Kappa against the others | 95% CI | n |
|---|---|---|---|
| ann1 | 0.798 | 0.701 to 0.883 | 162 |
| ann2 | 0.796 | 0.699 to 0.881 | 158 |
| ann3 | 0.806 | 0.708 to 0.889 | 157 |

Judge kappa against the consensus: 0.528.

The ceiling averages each annotator against the consensus of the *others*, which leaves out items where the others tie. Judge against the same leave-one-annotator-out consensuses: 0.595 (0.475 to 0.699); human ceiling: 0.800.

- Fleiss' kappa uses only the 161 items labelled by every annotator (of 200 items with any label).

## Warnings

- 3 items where the annotators tied or disagreed were excluded.
```

The judge's kappa against the full consensus (0.53) is not directly comparable with the
ceiling (0.80), because each annotator is scored only on items where the *other* annotators do
not tie. The card therefore also scores the judge against those same leave-one-annotator-out
consensuses (0.60): the like-for-like figure to set beside the ceiling. Here the judge agrees
with the consensus less well than a typical human annotator does with the others. Use
`--combine unanimous` to keep only items every annotator agrees on, `--min-labels N` to
require at least `N` labels per item, and `--annotator NAME` to compare with one annotator
instead.

### Options

| Flag | Meaning |
|---|---|
| `--out DIR` | Write `card.json`, `card.md` and/or `badge.json` into `DIR` (created if needed). Without it the card is printed. |
| `--format md,json,badge` | Which formats to produce (default `md`). Several formats need `--out`. `badge` is the JSON for a [README badge](#readme-badge). |
| `--ci 0.95` | Confidence level. |
| `--scale binary\|ordinal\|nominal\|pairwise` | The label scale (default `binary`). |
| `--levels MIN-MAX` | Ordinal scale, such as `1-5` (default: the scores seen). |
| `--bootstrap N --seed S` | Seeded bootstrap over items (`N` from 100 to 1,000,000; `S` of 0 or more). Default: off for binary (analytic intervals); 1000 resamples for Krippendorff's alpha on ordinal and nominal scales. |
| `--annotator NAME` | Compare with one annotator. Default: their consensus when the file has several. |
| `--combine majority\|unanimous` | How several annotators become one label (default `majority`; ties and disagreements are excluded and counted). |
| `--min-labels N` | Exclude items with fewer than `N` labels (default 1). |
| `--judge-id NAME` | Which judge to validate when the verdicts file has a `judge_id` column with several judges; otherwise just a name for the judge. |
| `--fail-under-kappa X` | Exit with code 1 if kappa is below `X` or cannot be computed (quadratic weighted kappa for ordinal, Cohen's kappa otherwise). |

Exit codes: `0` ok, `1` a gate failed (the card is still written), `2` bad input or usage.
`judge-checker --version` prints the installed version.
Same inputs and seed give byte-identical cards.

### GitHub Action

One step checks the judge on every pull request:

```yaml
- uses: actions/checkout@v7
- uses: Ade-Adeleke/judge-checker@v0.7.0
  with:
    labels: labels.jsonl
    verdicts: verdicts.jsonl
    fail-under-kappa: 0.6
```

It fails the run when kappa is below the threshold. Either way, the judge card is shown on the
run's summary page and uploaded as an artifact. The version you pin also fixes every package the
action uses. It runs on Linux and macOS runners.

| Input | Meaning |
|---|---|
| `labels` | Human labels (`.jsonl` or `.csv`). Required. |
| `verdicts` | The judge's saved verdicts. Give this or `judge`. |
| `judge` | A `judge.yaml` to [run as a live judge](#running-a-judge-and-checking-consistency). |
| `max-calls` | The most model calls a live judge may make. Required with `judge`. |
| `fail-under-kappa` | Fail when kappa is below this. |
| `args` | More `validate` options, such as `--scale ordinal --levels 1-5`. |
| `artifact-name` | Name of the uploaded card (default `judge-card`). `""` uploads nothing. |

Later steps can read the outputs `kappa`, `card-dir` and `exit-code`. A live judge needs its key in
the step's `env`, from a repository secret:

```yaml
- uses: Ade-Adeleke/judge-checker@v0.7.0
  if: ${{ !github.event.pull_request.head.repo.fork }}  # forks get no secrets
  with:
    labels: labels.jsonl
    judge: judge.yaml
    max-calls: 500
    fail-under-kappa: 0.6
  env:
    OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
```

### In CI without the action

Add judge-checker to your project's development dependencies, and commit `pyproject.toml` and
`uv.lock`. The lock file pins judge-checker and every package it uses, so a new release cannot
change your gate until you update it:

```bash
uv add --dev judge-checker     # "judge-checker[llm]" to run a live judge
```

```yaml
- run: uv sync --locked --only-dev
- run: >
    uv run --no-sync judge-checker validate --labels labels.jsonl --verdicts verdicts.jsonl
    --out judge-card --format json,md --fail-under-kappa 0.6
```

[examples/github-action.yml](examples/github-action.yml) is a complete GitHub Actions workflow to
copy: it fails the run when the gate fails, uploads the card either way and keeps a README badge
up to date. It reads saved verdicts, so it needs no API key, and it says how to run a live judge
and what to change if you don't use uv.

### README badge

The badge at the top of this page uses [the bundled example's output](examples/badge.json).
To reproduce it from the repository root, run the command below.

`--format badge` writes `badge.json`, which [shields.io](https://shields.io/badges/endpoint-badge)
turns into a badge. The example data gives:

```bash
judge-checker validate --labels examples/labels.jsonl --verdicts examples/verdicts.jsonl \
  --format badge
```

```json
{
  "schemaVersion": 1,
  "label": "judge kappa",
  "message": "0.68 [0.58, 0.78]",
  "color": "yellow"
}
```

1. **Make the file:** add `badge` to the formats of your run, as in `--out judge-card
   --format json,md,badge`, or use a saved card:
   `judge-checker report judge-card/card.json --format badge > badge.json`.
2. **Host it** at a public `https` address, for example by committing it to a public repository
   and using its `raw.githubusercontent.com` address, or with GitHub Pages. shields.io refuses
   `github.com` addresses and cannot read private repositories. The
   [example workflow](examples/github-action.yml) does this for you on a separate branch.
3. **Show it**, linked to the full card:

```markdown
[![judge kappa](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2FOWNER%2FREPO%2Fmain%2Fjudge-card%2Fbadge.json)](judge-card/card.md)
```

With several judges, add `&label=helpfulness%20kappa` to the image address to name each one.

The colour follows the **lower end of the interval**, so a high kappa from few items does not
look strong. A failed gate makes the badge red. The badge does not show the card's warnings,
which is why it should link to the card. The full rule is in
[docs/judge-card.md](docs/judge-card.md#badge). The file changes only when what the badge shows
changes. If `validate` stops on bad input (exit code 2), the old file stays as it was.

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

`card.to_json()` and `card.to_markdown()` render the card, and `card.to_html()` (with the
`html` extra) makes one self-contained, printable HTML page. `card.to_badge()` gives the badge
JSON. The card's own JSON is strict (undefined numbers are `null`), carries a `schema_version`,
and is described in [docs/judge-card.md](docs/judge-card.md). Lower-level pieces (`load_labels`, `load_verdicts`,
`align_verdicts`, `binary_agreement`) are exported too.

## Corrected pass rate

A judge's raw pass rate is biased: it passes some answers humans would fail and fails some they
would pass. If you have human labels on a *calibration* set and the judge's verdicts on a
separate *test* set, `correct_pass_rate` adjusts the test pass rate for the judge's measured
sensitivity and specificity, with an interval that includes the uncertainty from both sets:

```python
from judge_checker import correct_pass_rate

result = correct_pass_rate(
    "examples/corrected_labels.jsonl",  # human labels (calibration items)
    "examples/corrected_verdicts.jsonl",  # the judge's verdicts on those items
    "examples/corrected_test_verdicts.jsonl",  # the judge's verdicts on the test items
)
c = result.corrected
print(f"judge's raw pass rate  {result.raw_pass_rate.value:.3f}")
print(f"corrected pass rate    {c.value:.3f} (95% CI {c.ci_low:.3f} to {c.ci_high:.3f})")
print(
    f"sensitivity {result.sensitivity.value:.2f}, specificity {result.specificity.value:.2f}, "
    f"Youden's J {result.youden_j:.2f}, reliable: {result.reliable}"
)
print(result.labels_needed(0.05))
```

```text
judge's raw pass rate  0.501
corrected pass rate    0.396 (95% CI 0.325 to 0.457)
sensitivity 0.95, specificity 0.79, Youden's J 0.75, reliable: True
target_half_width=0.05 extra_pass=0 extra_fail=193 extra_total=193 attainable=True note='' extra_test=None
```

`extra_test=None` means there is no finite test-set-only estimate with the existing
calibration labels.

The synthetic test items truly pass 40% of the time; the judge says 50%, and the correction
recovers 0.396. `labels_needed(0.05)` says 193 more human-*fail* labels would shrink the
reported interval's half-width to 0.05 (the split between pass and fail labels is chosen to cost
the fewest). Without a separate test set there is nothing to correct, so it says so instead.

- The interval is the adjusted Wald interval of Lee et al. (arXiv 2511.21140);
  `bootstrap=1000` gives a seeded percentile bootstrap instead.
- **Guard rails:** if Youden's J (sensitivity + specificity - 1) is below `min_youden`
  (default 0.2) `reliable` is false and a warning says why; at or below 0 the judge is no
  better than chance and the result is undefined (`nan`, `null` in JSON). `clipped` says the
  estimate fell outside 0 to 1 and was cut back.
- **No separate test set:** leave out the third file and the "corrected" rate is just the human
  pass rate on the calibration items; the result says so.
- Binary pass/fail labels only. Correction for ordinal and pairwise labels is planned after
  v1.0. How the numbers are computed, and how they were checked, is in
  [docs/methods.md](docs/methods.md). There is no command-line command for this yet.

## Running a judge and checking consistency

A judge that gives different answers to the same question on different runs cannot be trusted
however well it agrees with humans on average. Wrap any function in `CallableJudge`, run it
several times per item with `run_judge`, then ask `check_consistency` how often the verdicts
changed:

```python
import random

from judge_checker import CallableJudge, check_consistency, load_labels, run_judge, save_verdicts

items = load_labels("examples/corrected_labels.jsonl").items


def toy(item, sample_index):
    """Passes 80% of the time, but the same answer every time for the same item and run."""
    return "pass" if random.Random(f"{item.id}-{sample_index}").random() < 0.8 else "fail"


judge = CallableJudge(toy, id="toy", params={"p_pass": 0.8})
result = run_judge(judge, items, runs=3, cache=None)
save_verdicts(result.verdicts, "toy_verdicts.jsonl")
print(f"{result.n_calls} judge calls, {result.n_cached} from the cache")

c = check_consistency(result.verdicts)
f, k = c.flip_rate, c.fleiss_kappa
print(f"{c.n_items} items x {c.runs} runs")
print(f"flip rate     {f.value:.3f} (95% CI {f.ci_low:.3f} to {f.ci_high:.3f})")
print(f"Fleiss kappa  {k.value:.3f} (95% CI {k.ci_low:.3f} to {k.ci_high:.3f})")
```

```text
900 judge calls, 0 from the cache
300 items x 3 runs
flip rate     0.453 (95% CI 0.398 to 0.510)
Fleiss kappa  0.014 (95% CI -0.054 to 0.083)
```

The toy judge ignores the item and flips a biased coin, so its verdicts barely agree across runs
(kappa about 0): 45% of items changed verdict at least once. A stable judge has a flip rate near
0 and a kappa near 1. The flip rate is the share of items with at least one disagreement
(Wilson interval); Fleiss' kappa treats each run as a rater (interval: seeded bootstrap over
items). `c.flipped_ids` lists the first ten items that flipped.

- **Stored verdicts work too.** `check_consistency("toy_verdicts.jsonl")` reads a verdicts file
  with several rows per item (a `sample_index` column), so verdicts from any tool can be checked.
  For files with several judges pass `judge_id=`; for ordinal or nominal labels pass `kind=`.
- **Cache.** With the default `cache="default"`, every judge call is stored in a SQLite file
  (macOS `~/Library/Caches/judge-checker`, Linux `$XDG_CACHE_HOME` or `~/.cache/judge-checker`,
  Windows `%LOCALAPPDATA%/judge-checker/Cache`; override with `JUDGE_CHECKER_CACHE_DIR`, or pass
  a `VerdictCache(path)`). The key covers the judge's id, parameters and fingerprint, the item's
  content and the run number. If a run fails halfway, running it again continues from the
  finished verdicts. `cache=None` turns the cache off.
- **What the fingerprint cannot see.** `CallableJudge` fingerprints the function's source, so
  editing it makes new calls. It cannot see values captured in closures, or things read from
  files or the network: put those in `params=` or set `cache_key=` yourself (for example a
  prompt version), otherwise old verdicts may be served after the change.
- To run an LLM judge from a YAML file, see the next section.

## Checking an LLM judge from the command line

Describe the judge in a `judge.yaml`: the model (any [LiteLLM](https://docs.litellm.ai/) model
name), the prompt, and how to read its reply. This needs the `llm` extra:
`pip install "judge-checker[llm]"`.

```yaml
id: helpfulness-v1
model: gpt-4o-mini
prompt: |
  Question: {{input}}
  Answer: {{output}}
  Is the answer correct? Reply with exactly one word: pass or fail.
temperature: 0.0
seed: 7
api_key_env: OPENAI_API_KEY   # the provider's standard variable name; the key is never stored
```

[`examples/judge.yaml`](examples/judge.yaml) is a commented copy to start from.

```bash
export OPENAI_API_KEY=...
judge-checker estimate --labels labels.jsonl --judge judge.yaml --test prod.jsonl \
    --runs 3 --max-calls 2000 --out card/ --format json,md
```

`estimate` runs the judge on every labelled item (`--runs` times) and once on every test item
(`prod.jsonl` needs `id` and `output` columns, no labels), then writes one judge card:
agreement with the humans, consistency across runs, the corrected pass rate on the test items
and how many more labels would tighten it. `validate --labels labels.jsonl --judge judge.yaml`
does the same without a test set. Before the first call it prints how many verdicts the run
needs, how many are already cached, and the most calls the rest could take (an unreadable
reply is asked again once, so up to two calls per verdict).

- **Placeholders** are `{{input}}`, `{{output}}`, `{{reference}}` and, for pairwise judges,
  `{{output_b}}`. Single braces are left alone, so JSON in a prompt needs no escaping.
  `prompt_file:` reads the prompt from a file next to the YAML.
- **Reading the reply.** The last line that holds a verdict decides, so explanations after it
  are ignored: pass/fail (or a line that is only yes/no, true/false or 1/0) for binary, the one
  whole number left after rubric text such as "1-5" or "/5" for ordinal (inside
  `levels: [1, 5]`; with a minus sign if the levels start below 0), one of `labels: [...]` for
  nominal, a capital A or B, or tie/draw, for pairwise. A verdict line that names both verdicts,
  negates one ("this is not a pass") or gives a range as the score ("Overall: 3-4") is not
  guessed: the judge is asked once more, then the run stops with an error naming the item.
  `parse: 'VERDICT:\s*(\w+)'` reads the verdict from a capture group instead. Other keys:
  `kind`, `max_tokens` (64), `timeout` (60), `num_retries` (2). The run's `--scale` follows the
  judge's `kind` and its ordinal scale comes from the judge's `levels`, so `--levels` is
  refused with `--judge`.
- **Checked before any call.** Unknown or repeated keys, `levels` or `labels` on a kind that
  does not use them, labels that differ only in case, a pairwise prompt without both
  `{{output}}` and `{{output_b}}`, a `temperature` below 0, a `timeout` of 0 or less and a
  `max_tokens` below 1 are each refused with an error naming the key (and the line, for a
  repeated key).
- **Cost control.** `--max-calls N` stops the run before call N+1 (a retry included); only
  calls not served from the cache count. Finished verdicts stay in the cache, so the same command with a higher cap
  continues where it stopped. `--no-cache` and `--cache-dir DIR` control the cache.
- **Repeated runs.** Run `n` sends the provider `seed + n`, so runs are not forced to be
  identical. At `temperature: 0` many models still answer the same way every run, so expect a
  flip rate near 0; the card records the temperature and seed next to the consistency numbers.
  `--fail-over-flip-rate 0.1` fails a CI job when the judge flips on more than 10% of items.
- **Keys.** LiteLLM reads the key from the environment under the provider's standard name
  (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY` and so on; see
  [LiteLLM's provider list](https://docs.litellm.ai/docs/providers)), so `api_key_env` must be
  that name. judge-checker only checks that the variable is set before the first call; it does
  not pass the key on, so a custom name such as `MY_KEY` passes the check and then fails at the
  provider. judge-checker never stores the key, and removes it (and any environment value
  whose name ends in KEY, TOKEN, SECRET or PASSWORD) from error messages. A provider response
  that is not a chat completion stops the run at once with an error describing its shape.

The same from Python, here with a stand-in for the model so it runs offline:

```python
from judge_checker import LLMJudge, estimate


def offline_model(**request):
    """Stands in for litellm.completion so this runs without a key or network."""
    prompt = request["messages"][0]["content"]
    verdict = "fail" if prompt.count("7") else "pass"
    return {"choices": [{"message": {"content": f"Verdict: {verdict}"}}]}


judge = LLMJudge(
    id="offline",
    model="none",
    prompt="Response: {{output}}\nReply with one word: pass or fail.",
    seed=0,
    completion=offline_model,
)
card = estimate("examples/corrected_labels.jsonl", judge, runs=2, cache=None)
k = card.agreement.cohen_kappa
print(f"{judge.calls_made} model calls")
print(f"Cohen's kappa {k.value:.3f} (95% CI {k.ci_low:.3f} to {k.ci_high:.3f})")
print(f"flip rate {card.consistency.flip_rate.value:.3f}")
print(card.judge_settings)
```

```text
600 model calls
Cohen's kappa 0.073 (95% CI -0.022 to 0.168)
flip rate 0.000
{'model': 'none', 'temperature': 0.0, 'seed': 0}
```

This stand-in judge is perfectly consistent (it never flips) and nearly useless (kappa about
0.07): consistency is necessary for trust, not sufficient. `load_judge("judge.yaml")` builds the
same `LLMJudge` from a file; pass `test="prod.jsonl"` to `estimate` for the corrected pass rate.

## Bias probes

A probe changes something that should not matter, runs the judge again, and reports how far
its verdicts moved, with an interval:

- **position** (pairwise judges): swaps responses A and B. A fair judge's verdict swaps too;
  the card reports how often it did not, and which slot the judge favours.
- **length**: pads each response with neutral filler (`--pad 0.25` adds a quarter more words)
  from a fixed list of sentences that say nothing about the answer. Many fail-to-pass changes
  is a verbosity bias.
- **self-preference** (binary and ordinal judges): needs a column naming the model that wrote
  each answer (`--generator-field`, default `generator`). Comparing raw pass rates would
  confuse bias with quality, so the probe compares how far the judge out-passes the humans on
  its own model family's answers (`gpt`, `claude`, ... from the model name, or
  `--judge-family`) with how far it out-passes them on other families'. No extra calls.

```bash
judge-checker probe --labels labels.jsonl --judge judge.yaml \
    --probes position,length,self-preference --out card/ --format json,md
```

Leave out `--probes` to run every probe that applies. Before any call it prints the calls the
normal run and each probe need; probe calls go through the same cache and `--max-calls` cap as
`estimate`, so a stopped run continues where it left off. The card is the usual judge card plus
a "Bias probes" section: each probe's headline with its interval, its direction in words, its
details and up to five items that changed. With `--runs 2` the card also shows the judge's flip
rate with nothing changed, the noise floor: probe flip rates near it may be noise, not bias.
`--fail-over-bias 0.1` fails a CI job when any probe's headline is above 0.1.

From Python, here with a stand-in judge so it runs offline:

```python
from judge_checker import CallableJudge, probe


def wordy_judge(item):
    """A stand-in judge with a verbosity bias: it passes anything over 12 words."""
    return "pass" if len(item.output.split()) > 12 else "fail"


judge = CallableJudge(wordy_judge, id="wordy")
card = probe("examples/corrected_labels.jsonl", judge, probes=["length"], pad=4.0, cache=None)
length = card.probes[0]
h = length.headline
print(f"flip rate {h.value:.3f} (95% CI {h.ci_low:.3f} to {h.ci_high:.3f})")
print(length.direction)
```

```text
flip rate 1.000 (95% CI 0.987 to 1.000)
more passes when padded (300 fail to pass, 0 pass to fail)
```

`probes=` also takes your own probe: any object with a `name` and `check`, `perturb` and
`measure` methods (the `judge_checker.Probe` protocol). It never calls the judge itself:
`perturb` returns changed copies of the items and `probe()` runs them, so caching, the call cap
and the planned-calls line work for custom probes too. Methods are in
[docs/methods.md](docs/methods.md#bias-probes).

## Comparing two judges

When choosing between two judge prompts or models evaluated on the same human-labelled items,
`judge-checker compare` runs paired statistical tests rather than comparing independent
intervals. Every difference is **Judge B minus Judge A** (`B - A`):

```bash
judge-checker compare --labels labels.jsonl \
  --verdicts-a baseline.jsonl --verdicts-b candidate.jsonl \
  --fail-under-delta-kappa 0.0
```

If both judges live in one file with a `judge_id` column, pass `--verdicts all_verdicts.jsonl`
(add `--judge-a NAME --judge-b NAME` when the file has more than two judges). All four scales
(`binary`, `ordinal`, `nominal`, `pairwise`) and multi-annotator consensus work as in
`validate`.

In Python:

```python
from judge_checker import compare_judges

card = compare_judges("labels.jsonl", "baseline.jsonl", "candidate.jsonl")
diff = card.comparison.cohen_kappa.difference
print(f"delta kappa {diff.value:+.3f} (95% CI {diff.ci_low:+.3f} to {diff.ci_high:+.3f})")
print(f"McNemar exact p = {card.comparison.percent_agreement.p_value:.4g}")
```

Proportion differences (percent agreement, and for binary judges sensitivity, specificity,
false-pass and false-fail rates) report exact two-sided McNemar p-values and Newcombe (1998)
Method 10 paired Wilson score intervals; kappa and alpha differences use a seeded paired
item-level bootstrap. `--fail-under-delta-kappa X` gates CI runs on `delta_weighted_kappa`
(ordinal) or `delta_cohen_kappa` (other scales). Saved comparison cards render with
`judge-checker report card.json --format md|html`. See [docs/methods.md](docs/methods.md#comparing-two-judges).

## Agent reliability from repeated trials

Give each attempt its own row in `trials.csv` (or a JSONL object with the same fields).

```csv
id,label
a,pass
a,fail
b,pass
b,pass
```

```bash
judge-checker reliability --trials trials.csv --k 2 --format md,json --out results
```

In Python, use the same file with the public API.

```python
from judge_checker import check_reliability, load_trials

card = check_reliability(load_trials("trials.csv"), k=2)
```

For these two tasks, **pass@2** (at least one success) is 1 and **pass^2** (two successes)
is 0.5. Each task gets equal weight. With `c` successes in `n` trials, the estimates are
`1 - C(n-c,k)/C(n,k)` and `C(c,k)/C(n,k)`, counting subsets without replacement. Every
task needs at least `k` trials. A missing outcome is an error. Each row counts as a trial,
so remove accidental duplicates first.

The card uses percentile intervals over resampled tasks (`--ci 0.95 --bootstrap 1000 --seed 0`).
The intervals assume independent tasks and describe variability across tasks. With one task
both interval endpoints equal its score.
Markdown shows the ten largest gaps and JSON includes all tasks. Variance is the empirical
variance of binary outcomes, `p(1-p)` for `p = c/n`.

## Read a saved card

Use the `results/card.json` from the example above or a judge card saved by `validate`.
The report uses the recorded estimates, intervals and gate outcomes. It does not need
the source files or call a judge.

```bash
judge-checker report results/card.json --format md
pip install "judge-checker[html]"
judge-checker report results/card.json --format html > report.html
```

Markdown is the default. The HTML file works offline and can be printed from a browser. In
Python, `to_html()` on a judge, comparison or reliability card gives the same page.
See [the card schema](docs/judge-card.md#schema-version) for compatible inputs.

## What is measured

**Binary (pass/fail):** percent agreement (reported, but flagged as not chance-corrected),
Cohen's kappa, the confusion matrix, sensitivity, specificity, and the false-pass and
false-fail rates. Intervals are analytic (Wilson for proportions; the Fleiss-Cohen-Everitt
standard error for kappa) or a seeded bootstrap over items.

**Ordinal and nominal:** percent agreement, Cohen's kappa, quadratic weighted kappa (ordinal),
Krippendorff's alpha (ordinal or nominal level) and the confusion matrix. Kappa intervals are
analytic; alpha's interval is a seeded bootstrap over items.

**Pairwise (A/B/tie):** the nominal statistics over the three fixed categories `A`, `B`, `tie`.

**Several annotators:** the judge is compared with the consensus label (`majority`: the single
most-voted label; `unanimous`: everyone agrees; ties are excluded, counted and never broken at
random). The card adds Fleiss' kappa (items labelled by every annotator), Krippendorff's alpha
(every item with two or more labels, so missing labels are fine), and the human ceiling: each
annotator's kappa against the consensus of the others, averaged; and the judge scored on that
same footing, so the two can be compared. These intervals are seeded
item-level bootstraps (1000 resamples unless `--bootstrap` says otherwise).

Kappa is checked against scikit-learn, its standard error and Fleiss' kappa against statsmodels
and alpha against the `krippendorff` package in the test suite. Statistics that cannot be computed (for
example specificity when humans marked nothing fail) are reported as undefined with a warning,
never as a silent zero.

## Input files

JSONL or CSV, in two shapes:

- **wide:** `id` plus `human_label` (one annotator) or `human_label_<annotator>` columns.
  Optional `input`, `output`, `reference`; other columns are kept as metadata.
- **long:** `id`, `annotator`, `label`, one row per label.

Verdicts: `id` and `judge_label` columns (optional `sample_index`, `judge_id`, `raw`). If the
file has several judges in a `judge_id` column, pick one with `--judge-id`.

Labels depend on the scale. Pairwise: `A`, `B` or `tie` in any capitalisation (pairwise files may
also carry an `output_b` column for the second response). Binary: `pass`/`fail`, `1`/`0` or `true`/`false` in any case.
Ordinal: whole numbers (`3`, `"3"` and `3.0` are the same). Nominal: any text or numbers
(trimmed, case-sensitive). An empty cell is a missing human label (with several annotators, an
annotator who skipped an item); the judge must answer every item. Bad input fails with the file name and line number.

**From Promptfoo:** `load_promptfoo("results.json")` reads an `llm-rubric` (or other) judge's
verdicts and the pass/fail ratings you gave in Promptfoo's web viewer. Add `human="expected_label"`
to read labels from your tests' metadata instead. See
[docs/integrations/promptfoo.md](docs/integrations/promptfoo.md).

**From Inspect:** `load_inspect("log.eval", human="human")` reads a model grader's verdicts and the
grades a person added to the log. See [docs/integrations/inspect.md](docs/integrations/inspect.md).

**From DeepEval:** `load_deepeval("test_run.json", metric="Correctness [GEval]")` reads one metric's
verdicts from a saved test run. DeepEval stores no human verdicts there, so you fill in the labels
file it saves. See [docs/integrations/deepeval.md](docs/integrations/deepeval.md).

**From MLflow:** `load_mlflow("traces.jsonl", judge="correctness")` reads a judge's verdicts and the
human feedback on the same traces, from one or several reviewers. See
[docs/integrations/mlflow.md](docs/integrations/mlflow.md).

## Performance

End to end (loading the files included), `validate` on 100,000 items takes about 3 to 4 seconds
on a laptop: binary with a 1000-resample bootstrap, a 5-level ordinal scale, or three
annotators. `tests/test_performance.py` guards this.

## Planned

v0.7 reads human labels from [Promptfoo test metadata](docs/integrations/promptfoo.md). Next is a
stable API with a docs site (v1.0). The
[roadmap issue](https://github.com/Ade-Adeleke/judge-checker/issues/40) tracks every item and its
milestone. Ideas and requests are welcome as new issues.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Citing judge-checker

If you use judge-checker in a paper or report, please cite it. GitHub's "Cite this repository"
button gives APA and BibTeX from [CITATION.cff](CITATION.cff), which also names the version you
used. Each release is archived on Zenodo: the DOI
[10.5281/zenodo.25670838](https://doi.org/10.5281/zenodo.25670838) always points to the latest version, and each
version's own DOI is listed on that page.

## Contributors

Thank you to everyone who has contributed:
[@Boulea7](https://github.com/Boulea7),
[@c990china](https://github.com/c990china),
[@davidcelekli](https://github.com/davidcelekli),
[@Djekia](https://github.com/Djekia),
[@gvdnikhil](https://github.com/gvdnikhil),
[@k48561276-a11y](https://github.com/k48561276-a11y),
[@labudoge](https://github.com/labudoge),
[@Lazarus-coder](https://github.com/Lazarus-coder),
[@NANA-YMS](https://github.com/NANA-YMS),
[@tahaakkbar](https://github.com/tahaakkbar) and
[@ysfce](https://github.com/ysfce).

## Licence

Apache-2.0
