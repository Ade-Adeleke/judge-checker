"""Check that judge-checker is ready to release. Never uploads, tags or pushes anything.

Run from the repository root: ``uv run python scripts/release_check.py``. Add ``--release``
once the changelog heading carries the release date (an ``unreleased`` heading then fails).

Checks, in order (the first failure stops the run with a non-zero exit and the reason):

1. ``pyproject.toml`` and ``src/judge_checker/_version.py`` agree on the version, and
   ``CHANGELOG.md`` has a ``## [<version>]`` heading.
   ``CITATION.cff`` gives the same version; with ``--release`` its ``date-released`` is also
   the date in that heading.
2. ``uv build`` into a temporary directory makes one wheel and one sdist.
3. The wheel has ``py.typed``; neither archive contains private files, ``.env`` files or ``dist/``.
4. A clean virtual environment installs the wheel, and ``judge-checker --version`` prints the
   version.
5. ``judge-checker validate`` runs on the files ``judge-checker example`` writes (binary, ordinal,
   pairwise and several annotators) and prints a judge card.

Only the standard library is used here; ``uv`` must be on the PATH.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EXAMPLE_RUNS = (
    ("binary", [], "labels.jsonl", "verdicts.jsonl"),
    ("ordinal", ["--scale", "ordinal"], "ordinal_labels.jsonl", "ordinal_verdicts.jsonl"),
    ("pairwise", ["--scale", "pairwise"], "pairwise_labels.jsonl", "pairwise_verdicts.jsonl"),
    ("several annotators", [], "multi_labels.jsonl", "multi_verdicts.jsonl"),
)
# Names that must be in neither archive (matched case-insensitively), then per archive.
FORBIDDEN_BOTH = ("claude.md", "superpowers")
FORBIDDEN_WHEEL = ("tests/", "dist/")
FORBIDDEN_SDIST = ("dist/",)


class ReleaseCheckError(Exception):
    """A release check failed; the message says what and how to fix it."""


def read_versions(root: Path) -> tuple[str, str]:
    """Return the version in ``pyproject.toml`` and the one in ``_version.py``."""
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    module = (root / "src/judge_checker/_version.py").read_text(encoding="utf-8")
    a = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    b = re.search(r'^__version__\s*=\s*"([^"]+)"', module, re.MULTILINE)
    if a is None or b is None:
        raise ReleaseCheckError("could not read the version from pyproject.toml or _version.py")
    return a.group(1), b.group(1)


def check_versions(root: Path, *, release: bool = False) -> str:
    """Check both version strings agree and the changelog has a heading; return the version.

    With ``release=True`` the heading must also be dated (not ``unreleased``).
    """
    from_pyproject, from_module = read_versions(root)
    if from_pyproject != from_module:
        raise ReleaseCheckError(
            f"pyproject.toml says {from_pyproject} but src/judge_checker/_version.py says "
            f"{from_module}; make them the same"
        )
    changelog = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    if not re.search(rf"^## \[{re.escape(from_pyproject)}\]", changelog, re.MULTILINE):
        raise ReleaseCheckError(
            f"CHANGELOG.md has no heading '## [{from_pyproject}]'; add the release section"
        )
    if release:
        heading = re.search(rf"^## \[{re.escape(from_pyproject)}\].*$", changelog, re.MULTILINE)
        if heading is not None and "unreleased" in heading.group(0).lower():
            raise ReleaseCheckError(
                f"CHANGELOG.md heading '{heading.group(0)}' still says unreleased; "
                "put the release date in it before releasing"
            )
    return from_pyproject


def check_citation(root: Path, version: str, *, release: bool = False) -> None:
    """Check ``CITATION.cff`` gives ``version``; with ``release=True``, the changelog's date too.

    GitHub's "Cite this repository" button and Zenodo both read this file, so a stale version
    or date would be published with the release.
    """
    path = root / "CITATION.cff"
    if not path.is_file():
        raise ReleaseCheckError("CITATION.cff is missing; restore it from the repository")
    citation = path.read_text(encoding="utf-8")
    found = re.search(r'^version:\s*["\']?([^"\'\s]+)', citation, re.MULTILINE)
    if found is None:
        raise ReleaseCheckError("CITATION.cff has no top-level 'version:' line")
    if found.group(1) != version:
        raise ReleaseCheckError(
            f"CITATION.cff says version {found.group(1)} but pyproject.toml says {version}; "
            "make them the same"
        )
    if not release:
        return
    changelog = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    heading = re.search(rf"^## \[{re.escape(version)}\].*$", changelog, re.MULTILINE)
    changelog_date = re.search(r"\d{4}-\d{2}-\d{2}", heading.group(0)) if heading else None
    cited_date = re.search(r'^date-released:\s*["\']?(\d{4}-\d{2}-\d{2})', citation, re.MULTILINE)
    if changelog_date is None:
        raise ReleaseCheckError(
            f"CHANGELOG.md heading for {version} has no YYYY-MM-DD date "
            "to check CITATION.cff against"
        )
    if cited_date is None or cited_date.group(1) != changelog_date.group(0):
        said = cited_date.group(1) if cited_date else "nothing"
        raise ReleaseCheckError(
            f"CITATION.cff date-released says {said} but CHANGELOG.md says "
            f"{changelog_date.group(0)} for {version}; make them the same"
        )


def _is_secret_file(name: str) -> bool:
    base = name.rsplit("/", 1)[-1].lower()
    return base == ".env" or base.startswith(".env.")


def check_archives(wheel: Path, sdist: Path, root: Path | None = None) -> None:
    """Check the wheel is typed and complete and neither archive leaks private files.

    With ``root``, every ``.py`` file under ``src/judge_checker`` must be in the wheel.
    """
    with zipfile.ZipFile(wheel) as z:
        wheel_names = z.namelist()
    if "judge_checker/py.typed" not in wheel_names:
        raise ReleaseCheckError(f"{wheel.name} has no judge_checker/py.typed")
    with tarfile.open(sdist) as t:
        sdist_names = t.getnames()
    for archive, names, extra in (
        (wheel.name, wheel_names, FORBIDDEN_WHEEL),
        (sdist.name, sdist_names, FORBIDDEN_SDIST),
    ):
        for name in names:
            lowered = name.lower()
            hit = next((b for b in (*FORBIDDEN_BOTH, *extra) if b in lowered), None)
            if hit is None and _is_secret_file(name):
                hit = ".env"
            if hit is not None:
                raise ReleaseCheckError(
                    f"{archive} contains {name} ({hit} must not be published); "
                    "exclude it in [tool.hatch.build.targets.sdist] in pyproject.toml"
                )
    if root is not None:
        package = root / "src" / "judge_checker"
        missing = sorted(
            path.relative_to(package).as_posix()
            for path in package.rglob("*.py")
            if f"judge_checker/{path.relative_to(package).as_posix()}" not in wheel_names
        )
        if missing:
            raise ReleaseCheckError(f"{wheel.name} is missing modules: {', '.join(missing)}")
        examples = sorted(path.name for path in (root / "examples").glob("*.jsonl"))
        absent = [n for n in examples if f"judge_checker/_examples/{n}" not in wheel_names]
        if absent:
            raise ReleaseCheckError(
                f"{wheel.name} is missing judge_checker/_examples/{absent[0]} (and "
                f"{len(absent) - 1} more); check [tool.hatch.build.targets.wheel.force-include]"
            )


def _run(command: list[str], *, cwd: Path | None = None) -> str:
    done = subprocess.run(command, capture_output=True, text=True, cwd=cwd)
    if done.returncode != 0:
        raise ReleaseCheckError(
            f"command failed ({done.returncode}): {' '.join(command)}\n{done.stdout}{done.stderr}"
        )
    return done.stdout


def build(root: Path, out: Path) -> tuple[Path, Path]:
    """Build the wheel and sdist into ``out`` (never the repository's ``dist/``)."""
    _run(["uv", "build", "--out-dir", str(out)], cwd=root)
    wheels, sdists = sorted(out.glob("*.whl")), sorted(out.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise ReleaseCheckError(f"expected one wheel and one sdist in {out}, found {len(wheels)}")
    return wheels[0], sdists[0]


def smoke_test(wheel: Path, version: str, root: Path, work: Path) -> None:
    """Install the wheel into a clean venv and run the CLI on the files ``example`` writes."""
    venv = work / "venv"
    _run(["uv", "venv", str(venv)])
    bin_dir = venv / ("Scripts" if sys.platform == "win32" else "bin")
    python = bin_dir / ("python.exe" if sys.platform == "win32" else "python")
    cli = bin_dir / ("judge-checker.exe" if sys.platform == "win32" else "judge-checker")
    _run(["uv", "pip", "install", "--python", str(python), str(wheel)])
    shown = _run([str(cli), "--version"]).strip()
    if shown != f"judge-checker {version}":
        raise ReleaseCheckError(f"--version printed {shown!r}, expected 'judge-checker {version}'")
    data = work / "examples"
    written = _run([str(cli), "example", "--out", str(data)])
    if "judge-checker validate" not in written or not (data / "labels.jsonl").is_file():
        raise ReleaseCheckError(f"judge-checker example did not write the files:\n{written}")
    print("  ok: judge-checker example writes the bundled files")
    for name, extra, labels, verdicts in EXAMPLE_RUNS:
        out = _run(
            [
                str(cli),
                "validate",
                "--labels",
                str(data / labels),
                "--verdicts",
                str(data / verdicts),
                *extra,
            ]
        )
        if "# Judge card" not in out or "Cohen's kappa" not in out:
            raise ReleaseCheckError(f"the {name} example did not produce a judge card:\n{out}")
        print(f"  ok: validate on the {name} example")


def main() -> int:
    """Run every check; print one line each; return the exit code."""
    try:
        release = "--release" in sys.argv[1:]
        version = check_versions(ROOT, release=release)
        check_citation(ROOT, version, release=release)
        print(
            f"ok: version {version} agrees in pyproject.toml, _version.py, CHANGELOG.md "
            "and CITATION.cff"
        )
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            wheel, sdist = build(ROOT, work / "dist")
            print(f"ok: built {wheel.name} and {sdist.name}")
            check_archives(wheel, sdist, ROOT)
            print("ok: wheel is typed; no private files in either archive")
            smoke_test(wheel, version, ROOT, work)
            print("ok: clean install runs judge-checker --version and validate")
    except ReleaseCheckError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    print("All release checks passed. Nothing was uploaded, tagged or pushed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
