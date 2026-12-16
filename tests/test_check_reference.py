import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from judge_checker.stats.correction import adjusted_wald_interval, rogan_gladen

ROOT = Path(__file__).resolve().parent.parent
GRID = [
    (0.6, 200, 0.8, 100, 0.9, 100),
    (0.3, 5000, 0.9, 50, 0.95, 400),
    (0.5, 100, 1.0, 50, 1.0, 50),
]


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "check_reference", ROOT / "scripts/check_reference.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_reference"] = module
    spec.loader.exec_module(module)
    return module


def ours_interval(
    p: float, q0: float, q1: float, n: int, m0: int, m1: int, alpha: float
) -> tuple[float, float]:
    return adjusted_wald_interval(p, n, q0, m0, q1, m1, 1 - alpha)


def ours_point(p: float, q0: float, q1: float) -> float:
    return rogan_gladen(p, q0, q1)[0]


def test_compare_is_zero_when_the_reference_agrees() -> None:
    gaps = load_script().compare(ours_interval, ours_point, GRID)
    assert gaps == {"point": 0.0, "low": 0.0, "high": 0.0}


def test_compare_reports_the_largest_gap() -> None:
    def shifted(
        p: float, q0: float, q1: float, n: int, m0: int, m1: int, alpha: float
    ) -> tuple[float, float]:
        low, high = ours_interval(p, q0, q1, n, m0, m1, alpha)
        return low, high + 0.01

    def off_point(p: float, q0: float, q1: float) -> float:
        return ours_point(p, q0, q1) - 0.02

    gaps = load_script().compare(shifted, off_point, GRID)
    assert gaps["low"] == 0.0
    assert gaps["high"] == pytest.approx(0.01)
    assert gaps["point"] == pytest.approx(0.02)
