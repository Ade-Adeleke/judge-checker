"""Check that judge-checker is ready to release. Never uploads, tags or pushes anything.

Run from the repository root: ``uv run python scripts/release_check.py``.

Checks, in order (the first failure stops the run with a non-zero exit and the reason):

1. ``pyproject.toml`` and ``src/judge_checker/_version.py`` agree on the version, and
   ``CHANGELOG.md`` has a ``## [<version>]`` heading.
2. ``uv build`` into a temporary directory makes one wheel and one sdist.
3. The wheel has ``py.typed``; neither archive contains ``CLAUDE.md`` or the planning notes.
4. A clean virtual environment installs the wheel, and ``judge-checker --version`` prints the
   version.
5. ``judge-checker validate`` runs on copies of the bundled examples (binary, ordinal,
   pairwise and several annotators) and prints a judge card.

Only the standard library is used here; ``uv`` must be on the PATH.
"""

from __future__ import annotations

import re
import shutil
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
FORBIDDEN = ("CLAUDE.md", "docs/superpowers", ".superpowers")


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


def check_versions(root: Path) -> str:
    """Check both version strings agree and the changelog has a heading; return the version."""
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
    return from_pyproject


def check_archives(wheel: Path, sdist: Path) -> None:
    """Check the wheel is typed and neither archive leaks private files."""
    with zipfile.ZipFile(wheel) as z:
        wheel_names = z.namelist()
    if "judge_checker/py.typed" not in wheel_names:
        raise ReleaseCheckError(f"{wheel.name} has no judge_checker/py.typed")
    with tarfile.open(sdist) as t:
        sdist_names = t.getnames()
    for archive, names in ((wheel.name, wheel_names), (sdist.name, sdist_names)):
        for name in names:
            for bad in FORBIDDEN:
                if bad in name:
                    raise ReleaseCheckError(
                        f"{archive} contains {name} ({bad} must not be published); "
                        "exclude it in [tool.hatch.build.targets.sdist] in pyproject.toml"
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
    """Install the wheel into a clean venv and run the CLI on copies of the examples."""
    venv = work / "venv"
    _run(["uv", "venv", str(venv)])
    python = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    _run(["uv", "pip", "install", "--python", str(python), str(wheel)])
    shown = _run([str(venv / "bin/judge-checker"), "--version"]).strip()
    if shown != f"judge-checker {version}":
        raise ReleaseCheckError(f"--version printed {shown!r}, expected 'judge-checker {version}'")
    data = work / "examples"
    data.mkdir()
    for name, extra, labels, verdicts in EXAMPLE_RUNS:
        for file in (labels, verdicts):
            shutil.copy(root / "examples" / file, data / file)
        out = _run(
            [
                str(venv / "bin/judge-checker"),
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
        version = check_versions(ROOT)
        print(f"ok: version {version} agrees in pyproject.toml, _version.py and CHANGELOG.md")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            wheel, sdist = build(ROOT, work / "dist")
            print(f"ok: built {wheel.name} and {sdist.name}")
            check_archives(wheel, sdist)
            print("ok: wheel is typed; no CLAUDE.md or planning notes in either archive")
            smoke_test(wheel, version, ROOT, work)
            print("ok: clean install runs judge-checker --version and validate")
    except ReleaseCheckError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    print("All release checks passed. Nothing was uploaded, tagged or pushed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
