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
   and that neither archive contains private files, `.env` files or `dist/` (or `tests/` in the
   wheel), installs the wheel into a clean virtual environment, and runs
   `judge-checker --version` and `judge-checker validate` on the bundled examples. It never
   uploads anything.

## One-time setup

Publishing uses PyPI trusted publishing, so no API token is stored anywhere.

- On PyPI, open the `judge-checker` project, then Publishing, and add a trusted publisher:
  owner `Ade-Adeleke`, repository `judge-checker`, workflow `publish.yml`, environment `pypi`.
- On GitHub, open Settings, then Environments, and create an environment named `pypi`. Add
  yourself as a required reviewer so every publish waits for your approval.

## Tagging and publishing

4. Tag the release commit `v0.1.0` and push the tag.
5. On GitHub, create a release from the tag `v0.1.0` and publish it. That starts the
   `Publish` workflow (`.github/workflows/publish.yml`). It re-runs
   `scripts/release_check.py --release`, checks the tag matches the package version, builds the
   wheel and sdist, and then waits for you to approve the `pypi` environment. Approve it to
   upload. Nothing is uploaded by a push or a tag alone.
6. PyPI keeps the 0.0.1 placeholder alongside 0.1.0 (a release cannot be replaced; it can be
   yanked). Install 0.1.0 from PyPI in a new virtual environment and run
   `judge-checker --version` and the quick start from the README.

## Notes

- The sdist leaves out private files (see `[tool.hatch.build.targets.sdist]` in
  `pyproject.toml`), and the release check fails if they appear.
- The README status line says v0.1 is not yet published. Update it when you publish.
