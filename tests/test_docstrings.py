"""Every public function, class and method documents itself with a runnable example."""

import importlib
import inspect
import pkgutil
from collections.abc import Iterator
from types import ModuleType
from typing import Any

import judge_checker

# Public names that cannot carry a doctest, with the reason. Keep this list short.
EXEMPT: dict[str, str] = {
    "judge_checker.cli.validate_command": (
        "a typer command: its help text is its docstring; behaviour is covered with CliRunner "
        "in tests/test_cli*.py and shown in the README"
    ),
    "judge_checker.cli.estimate_command": (
        "a typer command: its help text is its docstring; behaviour is covered with CliRunner "
        "in tests/test_cli_estimate.py and shown in the README"
    ),
    "judge_checker.cli.probe_command": (
        "a typer command: its help text is its docstring; behaviour is covered with CliRunner "
        "in tests/test_cli_probe.py and shown in the README"
    ),
    "judge_checker.cli.example_command": (
        "a typer command: its help text is its docstring; behaviour is covered with CliRunner "
        "in tests/test_cli_example.py and shown in the README"
    ),
}


def modules() -> Iterator[ModuleType]:
    yield judge_checker
    for info in pkgutil.walk_packages(judge_checker.__path__, "judge_checker."):
        yield importlib.import_module(info.name)


def public_objects() -> Iterator[tuple[str, Any]]:
    for module in modules():
        if module.__name__.endswith("__init__"):
            continue
        for name, obj in vars(module).items():
            if name.startswith("_") or getattr(obj, "__module__", None) != module.__name__:
                continue
            if inspect.isfunction(obj):
                yield f"{module.__name__}.{name}", obj
            elif inspect.isclass(obj):
                yield f"{module.__name__}.{name}", obj
                for attr, member in vars(obj).items():
                    if attr.startswith("_") or attr.startswith("model_"):
                        continue
                    target = member.fget if isinstance(member, property) else member
                    if inspect.isfunction(target):
                        yield f"{module.__name__}.{name}.{attr}", target


def test_every_public_object_has_an_example() -> None:
    missing = [
        qualified
        for qualified, obj in public_objects()
        if qualified not in EXEMPT and ">>>" not in (inspect.getdoc(obj) or "")
    ]
    assert not missing, "public objects without a docstring example:\n" + "\n".join(missing)


def test_exemptions_are_still_needed() -> None:
    known = {q for q, _ in public_objects()}
    assert set(EXEMPT) <= known, "an exempt name no longer exists; remove it from EXEMPT"
