# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- `estimate()` and `probe()` now check their arguments (`bootstrap`, `seed`, `annotator`,
  `combine`, `min_labels`, `fail_under_kappa`, `max_calls`, and `min_youden` with a test set)
  before the judge is called. Before, a typo in one of them was found only after the judge had
  scored every item, so a paid model was paid for a run that then stopped with an error.
  `probe(fail_over_bias=nan)` or `inf` is also refused now, instead of making a gate whose
  threshold could not be written to the card. Contributed by @ryoaonetsuki.

### Changed

- The repository is now `moshood-adekunjo/judge-checker`, because the owner's GitHub username changed.
  If your workflow uses `Ade-Adeleke/judge-checker@v0.7.1`, change it to
  `moshood-adekunjo/judge-checker@v0.7.1`. The PyPI package name is unchanged.

## [0.7.1] - 2027-01-01

### Fixed

- A judge's reply cut off at `max_tokens` is now unreadable (asked once more, then the run stops
  with an error that says to raise `max_tokens`). Before, "Let me check. A weak answer would fail",
  cut off there, was read as a fail. Verdicts already in the cache keep the label they were read
  with, so rerun with `--no-cache` or a new `--cache-dir` if your judge's replies may have been cut
  off (#107). Contributed by @tundelayi.
- A nominal judge reply naming a label that contains another label, such as "partially correct"
  when "correct" is also a label, is now read as the longer label. Before, it was rejected as
  naming several labels. Contributed by @Nafay-0.
- A nominal judge reply that writes a label with a hyphen or a different space, such as
  "partially-correct" for "partially correct", is now read as that label. A label joined to
  another word by a hyphen, such as "non-compliant" when "compliant" is a label, is unreadable
  rather than guessed. Labels that differ only in spaces or hyphens are refused. Verdicts
  already in the cache keep the label they were read with, so rerun with `--no-cache` or a new
  `--cache-dir` if your judge's replies may have used hyphens or extra spaces (#110).
  Contributed by @fanxing1936.

## [0.7.0] - 2026-12-29

### Added

- `load_promptfoo(..., human="expected_label")` reads human labels from each test's metadata, the way
  Promptfoo's LLM-as-a-judge guide stores them. It stops with an error when one label would cover
  different outputs of the same test (#101).

## [0.6.1] - 2026-12-29

### Fixed

- A verdict negated with a curly apostrophe is now unreadable, as with a straight one (asked once
  more, then the run stops). Before, "The answer doesn’t pass" was read as a pass, "I can’t choose
  A" as a vote for A and "This isn’t safe" as `safe`. Verdicts already in the cache keep the label
  they were read with, so rerun with `--no-cache` or a new `--cache-dir` if your judge explains its
  verdicts. Contributed by @gvdnikhil.

## [0.6.0] - 2026-12-28

### Added

- A GitHub Action: `uses: Ade-Adeleke/judge-checker@v0.6.0` checks saved verdicts or runs a live
  judge, fails the run when kappa is below `fail-under-kappa`, and shows and uploads the judge card
  either way. It installs the versions in this repository's `uv.lock`.

### Changed

- The example GitHub Actions workflow and the README install judge-checker from your project's
  development dependencies (`uv add --dev judge-checker`). `uv.lock` then pins the packages it uses
  too; before, only judge-checker itself was pinned. Workflows you already copied keep working.

### Fixed

- The example-data tests now pass on Windows with both `core.autocrlf=true` and
  `core.autocrlf=false`: `examples/make_example.py` writes LF line endings, and
  `.gitattributes` keeps `*.jsonl` files LF on checkout. The workflow example test that
  needs Bash is skipped on Windows. Contributed by @Djekia.

## [0.5.3] - 2026-12-28

### Added

- The contributor guide explains how to agree on a design, prepare an AI-assisted
  contribution and check what reviewers expect. Contributed by @tahaakkbar.
- `CITATION.cff` lists 张朗宁 (@Boulea7) as an author, for pass@k and pass^k on agent trials and for
  rendering saved cards as Markdown or HTML.

### Fixed

- An ordinal judge's reply keeps its minus sign when `levels` start below 0: "Score: -1" on
  `levels: [-1, 1]` was read as 1, the best score instead of the worst. "Score: 3-4" is now
  unreadable (asked once more, then the run stops); before, the range was dropped and a number in
  an earlier line, such as "2 factual errors", became the score. Verdicts already in the cache keep
  the label they were read with, so give such judges `--no-cache` or a new `--cache-dir`.
  Contributed by @davidcelekli.
- A range given as an ordinal score is also unreadable in other words: "Overall: 3-4",
  "<score>3-4</score>", "I'd say 3-4", "So, 3-4", "3-4 stars" and "Score: 3-4 (2 errors)". Before,
  a number in an earlier line, or in the note, became the score. "Score: 3.5-4", which was read as
  3, is unreadable too. Contributed by @davidcelekli.

## [0.5.2] - 2026-12-27

### Added

- `CITATION.cff` lists David M. Celekli (@davidcelekli) as an author, for the adapters, the README
  badge and the GitHub Actions example. `CONTRIBUTING.md` says how contributors are credited.
- The README shows the example judge's kappa and links to the command that generated the badge.
  Contributed by @tahaakkbar.
- The README and `CITATION.cff` give judge-checker's Zenodo DOI, `10.5281/zenodo.25670838`, which always
  points to the latest release.

### Fixed

- The noise floor beside the bias probes no longer grows with `--runs`. It was the share of items
  that changed in any run, but a probe compares a single rerun, so with 5 runs a judge that changes
  10% of its verdicts could show a floor of 18.75%, and real bias read as noise. It is now the
  share that differs between two runs, also in the card as `consistency.rerun_flip_rate`. With 2
  runs nothing changes. Contributed by @davidcelekli.
- The label budget now returns zero extra labels and marks the target as attainable when the
  adjusted Wald half-width already meets it before clipping. A note explains when the
  reported bootstrap half-width still exceeds the target. Contributed by @labudoge.
- Ordinal cards now check the full set of scores when comparing the judge with each
  leave-one-annotator-out consensus. A judge score seen only on a tied item could block
  a valid card, and a human score outside the declared range could go unnoticed.
  Contributed by @labudoge.
- The self-preference probe reads the model family behind a host's name. Amazon Bedrock's
  `us.anthropic.claude-...` was the family `us`, `ft:gpt-4o-mini:...` was `ft` and
  `chatgpt-4o-latest` was `chatgpt`, so a judge's own family's answers could count as another's
  and hide its bias. They are now `claude`, `gpt` and `gpt`. A gap on such names can change; use
  `--judge-family claude`, not `anthropic`, for Bedrock's Claude. Contributed by @davidcelekli.

## [0.5.1] - 2026-12-26

### Added

- `CITATION.cff`, so GitHub shows "Cite this repository" and Zenodo can archive each release
  with the same details. `scripts/release_check.py` checks its version matches the package and,
  with `--release`, that its `date-released` matches the changelog.

### Fixed

- Weighted kappa's confidence interval no longer shrinks to a single point when the ratings
  use only a narrow part of a wide ordinal scale (for example 0 and 1 on a 0 to 100 scale).
  The variance is the same Fleiss, Cohen and Everitt formula, computed without the rounding
  error that removed it. Cards on such scales now show wider, correct intervals, so a badge
  colour can change. Contributed by @labudoge.
- The judge's like-for-like kappa (`judge_like_for_like`) now leaves out an annotator whose
  own kappa against the others is undefined, as the human ceiling already did, in the estimate
  and in every bootstrap resample. Contributed by @Lazarus-coder.

## [0.5.0] - 2026-12-25

### Added

- README badge: `--format badge` on `validate`, `estimate`, `probe` and `report` (and
  `card.to_badge()`) gives the JSON for a shields.io endpoint badge, such as `judge kappa
  0.68 [0.58, 0.78]`. The colour follows the lower end of the interval, and a failed gate makes
  it red. See `docs/judge-card.md`. Contributed by @davidcelekli.
- Example GitHub Actions workflow, `examples/github-action.yml`: validates a judge from saved
  verdicts, fails the run when a gate fails, and still uploads the card and updates the README
  badge. The badge is kept on its own branch and is never updated from a pull request.
  Contributed by @davidcelekli.
- Test-set budget: `labels_needed()` also reports `extra_test`, how many more unlabelled test
  items would reach the target half-width with the calibration labels held fixed, and its note
  says when the test set, rather than the labels, is what limits the interval. Judge cards show
  both budgets. Contributed by @NANA-YMS.

### Fixed

- Close custom verdict caches even when input validation or call planning fails.
  Contributed by @k48561276-a11y.
- The release check (`scripts/release_check.py`) names missing wheel modules with forward
  slashes on Windows too, as the wheel does. Contributed by @c990china.

## [0.4.0] - 2026-12-23

### Added

- Promptfoo adapter: `judge_checker.adapters.promptfoo.load_promptfoo()` reads a results export
  (JSON, JSONL or the web viewer's download) into items, the judge's own verdicts and the manual
  ratings, so you can check a Promptfoo judge against your ratings. Rows that errored, were not
  rated, or have no single judge verdict are listed by id. Written against Promptfoo 0.128.0; see
  `docs/integrations/promptfoo.md`. Contributed by @davidcelekli.
- Inspect adapter: `judge_checker.adapters.inspect.load_inspect()` reads an Inspect log (`.eval` or
  `.json`) into items, a model grader's own verdicts and the human grades added to the log. Each
  epoch is its own item, a verdict edited after the run is read as the judge gave it, and samples
  that errored, were not scored, were withdrawn or got partial credit are listed by id. Before
  Python 3.14, `.eval` logs need the `inspect` extra (`backports.zstd`). Written against Inspect
  0.3.297; see `docs/integrations/inspect.md`. Contributed by @davidcelekli.
- DeepEval adapter: `judge_checker.adapters.deepeval.load_deepeval()` reads one metric's own
  verdicts from a test run DeepEval saved as JSON, for single-turn and conversational test cases.
  The file has no human verdicts, so you fill in the saved `labels.jsonl`. Test cases where the
  metric errored, gave no pass or fail, did not run or appears more than once are listed by id.
  Written against DeepEval 4.3.7; see `docs/integrations/deepeval.md`. Contributed by @davidcelekli.
- MLflow adapter: `judge_checker.adapters.mlflow.load_mlflow()` reads exported MLflow traces into
  items, a judge's own verdicts and the human feedback on the same traces, with a column for each
  reviewer. A verdict someone replaced is read as the judge gave it. Traces where the judge failed,
  gave no pass or fail, did not run or gave several results are listed by id. Written against MLflow
  3.19.0; see `docs/integrations/mlflow.md`. Contributed by @davidcelekli.

### Fixed

- `LLMJudge` no longer refuses a verdict as negated because of a word in the sentence before it, as
  in "No issues found. PASS". A negator in the verdict's own sentence is still refused. Contributed
  by @davidcelekli.

## [0.3.0] - 2026-12-22

### Added

- `judge-checker report` renders saved judge and reliability cards as Markdown or
  standalone, printable HTML (with the `html` extra), without rerunning an evaluation.
  `to_html()` on both cards gives the same page from Python. Contributed by @Boulea7.
- Bias probes: `judge-checker probe` and `probe()` run position (pairwise: swap A and B),
  length (pad responses with neutral filler) and self-preference (does the judge out-pass the
  humans more on its own model family's answers?) probes, each with a headline estimate and
  interval, a direction in words, details and example items, in a new optional `probes`
  section of the judge card. Probe calls share the verdict cache, `--max-calls` and the
  planned-calls line; `--runs 2` adds the noise floor and `--fail-over-bias` a CI gate.
  Each probe is seeded by its name, so it changes the items the same way alone or with
  others, and a probe rerun on its own reuses cached verdicts.
- The `Probe` protocol (`check`, `perturb`, `measure`) for custom probes, with
  `PositionProbe`, `LengthProbe` and `SelfPreferenceProbe` exported.

### Changed

- A judge card whose ordinal or nominal confusion matrix is not one row and one column per
  level is now refused when it is loaded (`JudgeCard.model_validate`), not only by
  `judge-checker report`.

## [0.2.0] - 2026-12-20

### Removed

- Support for Python 3.10, which reached end of life in October 2026. judge-checker now needs
  Python 3.11 or newer; 0.1.1 still installs on 3.10. This also clears the security advisories
  for the `filelock` version locked for 3.10 (a dependency of the optional `llm` extra and dev
  tools), for which no fixed release supports 3.10.

### Added

- Support for Python 3.14 and 3.15: tested in CI on Linux and macOS, and listed in the
  package classifiers.
- `judge-checker reliability` and `check_reliability()` report pass@k and pass^k from repeated
  agent trials, with task bootstrap intervals, per-task variance and the tasks where the two
  differ most, in a versioned reliability card (`load_trials()` reads the trials). Contributed
  by @Boulea7.
- `LLMJudge`: a prompt template and any LiteLLM model, with strict reply parsing (the last line
  holding a verdict decides; rubric numbers and trailing explanations are ignored; both
  verdicts or a negated verdict is an error), one retry, provider seed
  `seed + n` for run `n`, and keys scrubbed from errors. `load_judge()` reads it from a
  `judge.yaml`. LiteLLM and PyYAML are in the `llm` extra.
- `judge-checker estimate --labels --judge --test` and `estimate()`: run a judge on the
  labelled and test items and write one card with agreement, corrected pass rate, label budget
  and (with `--runs`) consistency. `validate --judge judge.yaml` runs a judge instead of
  reading `--verdicts`. `load_items()` reads unlabelled items.
- Cost control: a planned-calls line before any call, `--max-calls` (also `run_judge(...,
  max_calls=)`, resumable from the cache) and `plan_calls()`, plus `--no-cache` and
  `--cache-dir`.
- `examples/judge.yaml`, a commented binary judge to start from.
- Stricter judge settings, checked before any call: repeated `judge.yaml` keys (with the line),
  `levels` or `labels` on a kind that does not use them, labels that differ only in case, a
  pairwise prompt without both `{{output}}` and `{{output_b}}`, a negative `temperature`, a
  `timeout` of 0 or less and a `max_tokens` below 1 (0 was silently replaced by 64);
  `validate --judge` refuses `--levels`, which it used to ignore.
- Clearer run messages: the planned-calls line says how many verdicts are needed, cached and
  left to fetch, and the most calls that could take; when `estimate` reaches `max_calls` in the
  test run, the message names the whole cap and counts the calls from both runs; a provider
  response that is not a chat completion fails at once with its shape, instead of being retried
  as an "empty reply". The docs say `api_key_env` must be the provider's standard variable name.
- The judge card gains optional `corrected_pass_rate`, `label_budget`, `consistency` and
  `judge_settings` sections (left out when absent; `schema_version` stays "1") and a
  `--fail-over-flip-rate` gate.
- Running judges: the `Judge` protocol and `CallableJudge` (wraps any function), `run_judge()`
  (several runs per item, resumes from the cache after a failure) and `save_verdicts()`. Judge
  failures and labels off the scale raise `JudgeError` naming the item and run.
- A verdict cache (`VerdictCache`, standard-library SQLite, default folder per platform or
  `JUDGE_CHECKER_CACHE_DIR`), keyed on the judge's id, parameters and fingerprint, the item and
  the run number.
- The cache commits every verdict (write-ahead logging), so several processes can share it, and
  a failing cache warns and continues (default cache) or raises `InputError` (explicit one).
- Clearer errors for `runs`, `bootstrap`, `cache=`, a judge without an `id` and an empty verdict
  list, and a warning when a judge cannot be fingerprinted (so is not cached).
- `check_consistency()` and `Consistency`: flip rate (Wilson) and Fleiss' kappa across runs
  (seeded item bootstrap), from verdicts in memory or a multi-run verdicts file.
- `correct_pass_rate()` returns a pass rate corrected for the judge's measured sensitivity and
  specificity (Rogan-Gladen), with Lee et al.'s adjusted Wald interval (Eq. 8) or a seeded
  bootstrap, guard rails (Youden's J below `min_youden`, clipping) and `labels_needed()` for
  how many more human labels would reach a target half-width. Binary labels only.
  Also exported: `CorrectedPassRate`, `LabelBudget`.
- Synthetic `corrected_*` example files (calibration labels and verdicts, and a separate test
  verdicts file with a known true pass rate), written by `judge-checker example`.
- `docs/methods.md`, `scripts/check_reference.py` (compares with the authors' reference code;
  not run in CI) and a simulation test of interval coverage.

## [0.1.1] - 2026-12-15

### Added

- `judge-checker example` writes the synthetic example files (binary, ordinal, pairwise and
  three-annotator) to `./examples`, so the README quick start works after a plain
  `pip install`. The files now ship in the wheel.
- The release check verifies the wheel holds the example files and runs `judge-checker example`
  in the clean install.

### Changed

- PyPI metadata: homepage, documentation, changelog and issue links, the supported Python
  versions (3.10 to 3.13) and the `Typing :: Typed` classifier.
- `docs/releasing.md` no longer says the `pypi` environment needs approval: GitHub does not
  offer required reviewers on this plan, so publishing a release uploads straight away.

## [0.1.0] - 2026-12-11

### Added

- Project tooling: `uv`, `ruff`, `mypy --strict`, `pytest` with coverage, pre-commit.
- GitHub Actions CI on Python 3.10 to 3.13, Linux and macOS.
- Typed-package marker (`py.typed`), optional extras and community files.
- Data models: `Item`, `Verdict`, `Estimate` (pydantic) and `LabelSet`.
- `load_labels` for binary human labels in JSONL or CSV, wide and long shapes, one or several
  annotators, missing labels kept as missing.
- `load_verdicts` and `align_verdicts` to use judge verdicts you already have (no LLM calls).
- Line-numbered `InputError` messages for bad input files.
- Seeded synthetic example dataset in `examples/` and `examples/make_example.py` to regenerate it.
- Binary agreement statistics: `binary_agreement`, `confusion_matrix`, percent agreement,
  Cohen's kappa, sensitivity, specificity, false-pass and false-fail rates, with Wilson or
  Fleiss-Cohen-Everitt intervals and an optional seeded item-level bootstrap.
- `Estimate` can hold `nan` for undefined statistics and round-trips it through JSON.
- README now documents installation, the Python API, statistics and input formats.
- `judge-checker validate` command: `--labels`, `--verdicts`, `--out`, `--format`, `--seed`,
  `--ci`, `--bootstrap`, `--annotator`, `--judge-id` and `--fail-under-kappa`, with exit codes
  0 (ok), 1 (gate failed) and 2 (usage or input error).
- `JudgeCard` (versioned with `schema_version`) and `validate()`; strict JSON and Markdown
  renderings; `docs/judge-card.md`.
- README now documents the CLI, options, exit codes, a CI snippet and the Python API.
- Ordinal and nominal labels: `load_labels`/`load_verdicts` accept `kind`, `validate(scale=...)`
  and `--scale ordinal|nominal` (with `--levels MIN-MAX` for ordinal scales).
- Quadratic weighted kappa, unweighted multi-category Cohen's kappa and Krippendorff's alpha
  (nominal, ordinal, interval) with a seeded item-level bootstrap interval for alpha; checked
  against scikit-learn, statsmodels and the `krippendorff` package.
- `CategoricalAgreement` card payload, Markdown rendering for ordinal and nominal cards, and a
  seeded ordinal example dataset (`examples/ordinal_*.jsonl`).
- Scales are limited to 101 levels, and out-of-scale values (including on items with no human label) are errors that name the item.
- Nominal cards warn when the judge used categories no human used.
- Several annotators: `validate` compares the judge with the consensus (`combine="majority"`
  or `"unanimous"`, `min_labels`), excludes and counts ties, and `--combine`/`--min-labels`
  expose this. `annotator=` still picks one annotator.
- `human_agreement` on the card for two or more annotators: Fleiss' kappa, Krippendorff's alpha
  with missing data, per-annotator kappas, the leave-one-annotator-out human ceiling and the judge scored on the
  same footing (`judge_like_for_like`), with
  seeded bootstrap intervals; Fleiss' kappa is checked against statsmodels and alpha against
  the `krippendorff` package.
- Seeded three-annotator example dataset (`examples/multi_*.jsonl`).
- Pairwise (A/B/tie) labels: `--scale pairwise` scores them as three fixed nominal categories
  (`A`, `B`, `tie`), with a seeded example dataset (`examples/pairwise_*.jsonl`).
- `judge-checker --version`.
- `scripts/release_check.py` (build, archive and clean-install checks; `--release` also requires a dated changelog heading) and a CI job for it, a CI
  gate on `stats/` coverage of at least 90%, end-to-end timing tests at 100,000 items, and a test
  that every public function has a runnable docstring example. `docs/releasing.md` is the owner's
  release checklist.

### Changed

- Undefined estimates are written as `null` in JSON (strict JSON) instead of `NaN`.
- `JudgeCard.interval_method` can now be `mixed`; `bootstrap` defaults per scale.
- A labels file with several annotators no longer needs `--annotator`: the consensus is used.
- Several annotators: an annotator whose kappa is 0 by construction (a single category) is now
  undefined and left out of the human ceiling; errors and warnings about `--combine` and
  `--min-labels` give advice that fits the options used, and those options on a single-annotator
  file are flagged as having no effect.
- The package metadata no longer says placeholder (version 0.1.0, Alpha).
- `.github/workflows/publish.yml` publishes to PyPI (trusted publishing) when a GitHub release
  is published; it re-runs the release check first.
