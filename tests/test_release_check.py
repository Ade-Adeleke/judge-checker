import importlib.util
import io
import os
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "release_check", ROOT / "scripts/release_check.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["release_check"] = module
    spec.loader.exec_module(module)
    return module


def fake_root(tmp_path: Path, pyproject: str, module: str, changelog: str) -> Path:
    (tmp_path / "src/judge_checker").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text(f'[project]\nname = "x"\nversion = "{pyproject}"\n')
    (tmp_path / "src/judge_checker/_version.py").write_text(f'__version__ = "{module}"\n')
    (tmp_path / "CHANGELOG.md").write_text(changelog)
    return tmp_path


def test_versions_in_the_repo_agree() -> None:
    script = load_script()
    from_pyproject, from_module = script.read_versions(ROOT)
    assert from_pyproject == from_module


def test_version_mismatch_fails_naming_both(tmp_path: Path) -> None:
    script = load_script()
    root = fake_root(tmp_path, "0.2.0", "0.1.0", "## [0.2.0] - x\n")
    with pytest.raises(script.ReleaseCheckError, match=r"0\.2\.0.*0\.1\.0"):
        script.check_versions(root)


def test_changelog_needs_a_heading_for_the_version(tmp_path: Path) -> None:
    script = load_script()
    ok = fake_root(tmp_path, "0.1.0", "0.1.0", "## [Unreleased]\n\n## [0.1.0] - unreleased\n")
    assert script.check_versions(ok) == "0.1.0"
    bad = fake_root(tmp_path / "bad", "0.1.0", "0.1.0", "## [Unreleased]\n")
    with pytest.raises(script.ReleaseCheckError, match=r"CHANGELOG.*\[0\.1\.0\]"):
        script.check_versions(bad)


def write_citation(root: Path, version: str, date: str = "2026-12-25") -> None:
    (root / "CITATION.cff").write_text(
        f'cff-version: 1.2.0\ntitle: "x"\nversion: "{version}"\ndate-released: "{date}"\n'
    )


def test_citation_in_the_repo_agrees_with_the_version() -> None:
    script = load_script()
    version, _ = script.read_versions(ROOT)
    script.check_citation(ROOT, version)


def test_citation_version_must_match(tmp_path: Path) -> None:
    script = load_script()
    root = fake_root(tmp_path, "0.2.0", "0.2.0", "## [0.2.0] - 2026-12-25\n")
    write_citation(root, "0.2.0")
    script.check_citation(root, "0.2.0")
    write_citation(root, "0.1.0")
    with pytest.raises(script.ReleaseCheckError, match=r"CITATION\.cff.*0\.1\.0.*0\.2\.0"):
        script.check_citation(root, "0.2.0")


def test_citation_is_required(tmp_path: Path) -> None:
    script = load_script()
    root = fake_root(tmp_path, "0.2.0", "0.2.0", "## [0.2.0] - 2026-12-25\n")
    with pytest.raises(script.ReleaseCheckError, match="CITATION.cff is missing"):
        script.check_citation(root, "0.2.0")


def test_cff_version_key_is_not_read_as_the_version(tmp_path: Path) -> None:
    script = load_script()
    root = fake_root(tmp_path, "1.2.0", "1.2.0", "## [1.2.0] - 2026-12-25\n")
    (root / "CITATION.cff").write_text('cff-version: 1.2.0\ntitle: "x"\n')
    with pytest.raises(script.ReleaseCheckError, match="no top-level 'version:'"):
        script.check_citation(root, "1.2.0")


def test_citation_date_is_checked_only_for_a_release(tmp_path: Path) -> None:
    script = load_script()
    root = fake_root(tmp_path, "0.2.0", "0.2.0", "## [0.2.0] - 2026-12-25\n")
    write_citation(root, "0.2.0", date="2026-12-20")
    script.check_citation(root, "0.2.0")
    with pytest.raises(script.ReleaseCheckError, match=r"2026-12-20.*2026-12-25"):
        script.check_citation(root, "0.2.0", release=True)
    write_citation(root, "0.2.0", date="2026-12-25")
    script.check_citation(root, "0.2.0", release=True)


def test_citation_date_needs_a_dated_changelog_heading(tmp_path: Path) -> None:
    script = load_script()
    root = fake_root(tmp_path, "0.2.0", "0.2.0", "## [0.2.0] - unreleased\n")
    write_citation(root, "0.2.0")
    with pytest.raises(script.ReleaseCheckError, match="no YYYY-MM-DD date"):
        script.check_citation(root, "0.2.0", release=True)


def make_wheel(path: Path, names: list[str]) -> None:
    with zipfile.ZipFile(path, "w") as z:
        for name in names:
            z.writestr(name, "x")


def make_sdist(path: Path, names: list[str]) -> None:
    with tarfile.open(path, "w:gz") as t:
        for name in names:
            data = b"x"
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))


def test_archives_pass_when_clean_and_fail_on_leaks(tmp_path: Path) -> None:
    script = load_script()
    good_w, good_s = tmp_path / "g.whl", tmp_path / "g.tar.gz"
    make_wheel(good_w, ["judge_checker/__init__.py", "judge_checker/py.typed"])
    make_sdist(good_s, ["x-0.1.0/README.md", "x-0.1.0/src/judge_checker/__init__.py"])
    script.check_archives(good_w, good_s)
    no_marker = tmp_path / "n.whl"
    make_wheel(no_marker, ["judge_checker/__init__.py"])
    with pytest.raises(script.ReleaseCheckError, match="py.typed"):
        script.check_archives(no_marker, good_s)
    leaky = tmp_path / "l.tar.gz"
    make_sdist(leaky, ["x-0.1.0/CLAUDE.md"])
    with pytest.raises(script.ReleaseCheckError, match="CLAUDE.md"):
        script.check_archives(good_w, leaky)
    plans = tmp_path / "p.tar.gz"
    make_sdist(plans, ["x-0.1.0/docs/superpowers/plans/a.md"])
    with pytest.raises(script.ReleaseCheckError, match="superpowers"):
        script.check_archives(good_w, plans)


@pytest.mark.skipif(not os.environ.get("RUN_RELEASE_CHECK"), reason="set RUN_RELEASE_CHECK=1")
def test_full_release_check_passes() -> None:
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts/release_check.py")],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize(
    ("wheel_names", "sdist_names", "needle"),
    [
        (["judge_checker/py.typed", "tests/test_x.py"], ["x/a"], "tests/"),
        (["judge_checker/py.typed", "dist/old.whl"], ["x/a"], "dist/"),
        (["judge_checker/py.typed", "judge_checker/.env"], ["x/a"], ".env"),
        (["judge_checker/py.typed", "judge_checker/claude.md"], ["x/a"], "claude.md"),
        (["judge_checker/py.typed"], ["x-0.1.0/Claude.MD"], "claude.md"),
        (["judge_checker/py.typed"], ["x-0.1.0/.env"], ".env"),
        (["judge_checker/py.typed"], ["x-0.1.0/dist/x.tar.gz"], "dist/"),
    ],
)
def test_archives_reject_more_leaks(
    tmp_path: Path, wheel_names: list[str], sdist_names: list[str], needle: str
) -> None:
    script = load_script()
    wheel, sdist = tmp_path / "w.whl", tmp_path / "s.tar.gz"
    make_wheel(wheel, wheel_names)
    make_sdist(sdist, sdist_names)
    with pytest.raises(script.ReleaseCheckError, match=needle):
        script.check_archives(wheel, sdist)


def test_sdist_may_contain_tests(tmp_path: Path) -> None:
    script = load_script()
    wheel, sdist = tmp_path / "w.whl", tmp_path / "s.tar.gz"
    make_wheel(wheel, ["judge_checker/py.typed"])
    make_sdist(sdist, ["x-0.1.0/tests/test_a.py", "x-0.1.0/src/judge_checker/a.py"])
    script.check_archives(wheel, sdist)


def test_wheel_must_hold_every_package_module(tmp_path: Path) -> None:
    script = load_script()
    root = fake_root(tmp_path / "root", "0.1.0", "0.1.0", "## [0.1.0] - x\n")
    (root / "src/judge_checker/a.py").write_text("")
    (root / "src/judge_checker/sub").mkdir()
    (root / "src/judge_checker/sub/b.py").write_text("")
    wheel, sdist = tmp_path / "w.whl", tmp_path / "s.tar.gz"
    make_sdist(sdist, ["x/a"])
    make_wheel(wheel, ["judge_checker/py.typed", "judge_checker/a.py", "judge_checker/_version.py"])
    with pytest.raises(script.ReleaseCheckError, match=r"sub/b\.py"):
        script.check_archives(wheel, sdist, root)
    make_wheel(
        wheel,
        ["judge_checker/py.typed", "judge_checker/a.py", "judge_checker/sub/b.py",
         "judge_checker/_version.py"],
    )  # fmt: skip
    script.check_archives(wheel, sdist, root)


def test_release_mode_rejects_an_unreleased_heading(tmp_path: Path) -> None:
    script = load_script()
    draft = fake_root(tmp_path / "d", "0.1.0", "0.1.0", "## [0.1.0] - unreleased\n")
    assert script.check_versions(draft) == "0.1.0"
    with pytest.raises(script.ReleaseCheckError, match="unreleased"):
        script.check_versions(draft, release=True)
    dated = fake_root(tmp_path / "t", "0.1.0", "0.1.0", "## [0.1.0] - 2027-01-05\n")
    assert script.check_versions(dated, release=True) == "0.1.0"


def test_wheel_must_hold_the_example_files(tmp_path: Path) -> None:
    script = load_script()
    root = fake_root(tmp_path / "root", "0.1.0", "0.1.0", "## [0.1.0] - x\n")
    (root / "examples").mkdir()
    (root / "examples/labels.jsonl").write_text("")
    wheel, sdist = tmp_path / "w.whl", tmp_path / "s.tar.gz"
    make_sdist(sdist, ["x/a"])
    make_wheel(wheel, ["judge_checker/py.typed", "judge_checker/_version.py"])
    with pytest.raises(script.ReleaseCheckError, match=r"_examples/labels\.jsonl"):
        script.check_archives(wheel, sdist, root)
    make_wheel(
        wheel,
        [
            "judge_checker/py.typed",
            "judge_checker/_version.py",
            "judge_checker/_examples/labels.jsonl",
        ],
    )
    script.check_archives(wheel, sdist, root)
