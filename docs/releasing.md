# Releasing

This is the owner's checklist for publishing a release. The assistant that prepared 0.1.0 has
**not** done any of the steps below: nothing has been tagged, uploaded or pushed for release.

## Before tagging

1. Merge the release pull request into `main` and let CI pass (lint, types, tests on Python 3.10
   to 3.13, the `stats/` coverage gate, and the `release-check` job).
2. On a clean checkout of `main`, run the release check yourself:

   ```bash
   uv sync --all-extras
   uv run python scripts/release_check.py
   ```

   It confirms the version in `pyproject.toml`, `src/judge_checker/_version.py` and
   `CHANGELOG.md` agree, builds the wheel and sdist into a temporary directory, checks the
   wheel is typed and neither archive contains `CLAUDE.md` or the planning notes, installs the
   wheel into a clean virtual environment and runs `judge-checker --version` and
   `judge-checker validate` on the bundled examples. It never uploads anything.
3. In `CHANGELOG.md`, change `## [0.1.0] - unreleased` to the release date.

## Tagging and publishing (owner only)

4. Tag the release commit `v0.1.0` and push the tag.
5. Publish to PyPI with trusted publishing (no stored token): configure the PyPI project's
   trusted publisher for this repository's release workflow, then run that workflow from the
   tag. The 0.0.1 placeholder already on PyPI is replaced by 0.1.0.
6. Install from PyPI in a new virtual environment and run
   `judge-checker --version` and the quick start from the README.

## Notes

- Do not build and upload from a working tree that has local-only files. The sdist excludes
  `CLAUDE.md` and `docs/superpowers`, and `scripts/release_check.py` fails if they appear, but
  uploading from CI on a fresh checkout is the safer route.
