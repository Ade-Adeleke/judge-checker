# Releasing

The owner's checklist for publishing a release. Nothing in this repository tags, uploads or
publishes by itself: the CI `release-check` job only builds into a temporary directory and
tests the result.

## Before tagging

1. Merge the release pull request into `main` and let CI pass (lint, types, tests on Python 3.10
   to 3.13, the `stats/` coverage gate, and the `release-check` job).
2. In `CHANGELOG.md`, change `## [0.1.0] - unreleased` to the release date and commit it.
3. On a clean checkout of `main`, run the release check with `--release`:

   ```bash
   uv sync --all-extras
   uv run python scripts/release_check.py --release
   ```

   It confirms the version in `pyproject.toml`, `src/judge_checker/_version.py` and
   `CHANGELOG.md` agree and the heading is dated (that is what `--release` adds), builds the
   wheel and sdist into a temporary directory, checks the wheel is typed and holds every module
   and that neither archive contains `CLAUDE.md`, the planning notes, `.env` files, `dist/` (or
   `tests/` in the wheel), installs the wheel into a clean virtual environment, and runs
   `judge-checker --version` and `judge-checker validate` on the bundled examples. It never
   uploads anything.

## Tagging and publishing

4. Tag the release commit `v0.1.0` and push the tag.
5. Publish to PyPI. **There is no publish workflow in this repository yet**, so this step needs
   one of two things first:
   - Write a GitHub Actions workflow that runs on a release or tag, builds with `uv build`, and
     uploads with PyPI trusted publishing (`pypa/gh-action-pypi-publish` with
     `id-token: write`), then register that workflow as a trusted publisher on the PyPI project.
     No stored token is needed.
   - Or upload by hand with an API token. Do this only from a fresh clone of the tag, never from
     a working tree with local-only files, and run `scripts/release_check.py --release` first.
6. PyPI keeps the 0.0.1 placeholder alongside 0.1.0 (a release cannot be replaced; it can be
   yanked). Install 0.1.0 from PyPI in a new virtual environment and run
   `judge-checker --version` and the quick start from the README.

## Notes

- The sdist excludes `CLAUDE.md` and `docs/superpowers` (see `[tool.hatch.build.targets.sdist]`
  in `pyproject.toml`), and the release check fails if they, or other private files, appear.
- The README status line says v0.1 is not yet published. Update it when you publish.
