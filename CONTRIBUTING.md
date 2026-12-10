# Contributing

Thanks for helping make LLM judges more trustworthy.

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
- **Changelog.** Add an entry under *Unreleased* in `CHANGELOG.md` for user-visible changes.
