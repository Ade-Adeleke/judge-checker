# Contributing

Thanks for helping make LLM judges more trustworthy.

## Before you start

For anything larger than a small fix, open an issue or comment on an existing one.
Describe the problem and the change you propose. Agree on the design with the
maintainer before writing code.

Until v1.0, the maintainer decides what belongs in the project and how the public
API works. If you disagree, discuss the alternatives in the issue. A short example
of how someone would call the API helps others compare them.

## Setup

```bash
uv sync --all-extras
uv run pre-commit install
```

## Checks (run before every PR)

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest
```

## Conventions

- **Commits:** small and focused, conventional-commit style (`feat:`, `fix:`, `docs:`, `test:`, `build:`, `ci:`).
- **Statistics are tests-first.** Write the test from a hand-worked example or a reference library
  (scikit-learn, statsmodels, `krippendorff`) before the implementation.
- **Cite your source.** Every statistic's docstring names the paper or text it implements and includes a short example.
- **Determinism.** Every random process takes a seed; the same inputs and seed must give identical results.
- **Light core.** Core dependencies are `numpy`, `scipy`, `pydantic` and `typer`; anything else is an optional extra.
- **Data.** Use only public or synthetic data. Never contribute material from an employer or any private source.
  Before using a public dataset, record its licence in [docs/datasets.md](docs/datasets.md); do not commit datasets,
  write a download script instead.
- **Changelog.** For user-visible changes, add an entry under *Unreleased* in
  [CHANGELOG.md](CHANGELOG.md). Describe what changes for users and end with
  `Contributed by @handle.` using your GitHub handle.

## AI-assisted contributions

AI assistance is welcome. Review the entire change and be ready to explain each part.
The same testing and documentation requirements apply whichever tools you use.

## What to expect in review

Reviewers check that tests cover the behavior, the docs and examples match it, and
the changelog gives contributors credit. For a new statistic, they also check the
implementation against the cited source and the test against the reference result.
Link the source and point to the test in your pull request.

Review time varies. For example, the maintainer responded to
[#84](https://github.com/moshood-adekunjo/judge-checker/pull/84) in about an hour and
[#82](https://github.com/moshood-adekunjo/judge-checker/pull/82) in about 15 hours.
These examples give a sense of timing without promising a deadline. Allow extra
time for revisions before merge.

## How contributors are credited

- **Everyone** with a merged pull request is thanked in the README's Contributors section and in the
  changelog entry for their change.
- **Authors of substantial features** can also be listed in [CITATION.cff](CITATION.cff), which GitHub's
  "Cite this repository" button and the Zenodo DOI record use. A substantial feature is a new capability
  for users, merged with its tests and docs: for example a new statistic, an adapter for another tool, a
  bias probe, a report format or a CLI command.

You are listed as an author only if you want to be, under the name you choose, optionally with an ORCID iD
and affiliation. New authors are added in the next release after they agree. The maintainer comes first,
then other authors in alphabetical order by family name. Borderline cases are the maintainer's call; if you
think your work qualifies, just ask. Questions are welcome in
[the discussion](https://github.com/moshood-adekunjo/judge-checker/discussions/79).
