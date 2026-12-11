# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
