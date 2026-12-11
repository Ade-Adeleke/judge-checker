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
