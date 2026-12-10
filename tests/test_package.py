"""Smoke tests for packaging metadata."""

import importlib.metadata
import importlib.resources
import re

import judge_checker


def test_version_matches_metadata() -> None:
    assert importlib.metadata.version("judge-checker") == judge_checker.__version__


def test_core_dependencies_are_exactly_the_light_set() -> None:
    requires = importlib.metadata.requires("judge-checker") or []
    core = {
        re.split(r"[<>=!~\[ ;]", r, maxsplit=1)[0].lower().replace("_", "-")
        for r in requires
        if "extra ==" not in r
    }
    assert core == {"numpy", "scipy", "pydantic", "typer"}


def test_py_typed_marker_ships() -> None:
    assert importlib.resources.files("judge_checker").joinpath("py.typed").is_file()
