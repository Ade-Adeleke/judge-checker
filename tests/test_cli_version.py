from typer.testing import CliRunner

from judge_checker import __version__
from judge_checker.cli import app

runner = CliRunner()


def test_version_flag() -> None:
    r = runner.invoke(app, ["--version"])
    assert r.exit_code == 0, r.stderr
    assert r.stdout.strip() == f"judge-checker {__version__}"
