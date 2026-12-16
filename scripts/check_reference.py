"""Compare judge-checker's corrected pass rate with the authors' reference code (dev tool).

Lee et al., "How to Correctly Report LLM-as-a-Judge Evaluations" (arXiv 2511.21140) publish
code at https://github.com/UW-Madison-Lee-Lab/LLM-judge-reporting. That repository has no
licence, so nothing from it is copied into this project. This script downloads
``calibration.py`` into a temporary folder when run, imports it, compares its
``point_estimator`` and ``confidence_interval`` with ours on a grid of inputs, and deletes it.
It needs network access, is not part of the tests or CI, and exits 1 if any gap exceeds 1e-9.

Usage: ``uv run python scripts/check_reference.py``
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path

from judge_checker.stats.correction import adjusted_wald_interval, rogan_gladen

URL = (
    "https://raw.githubusercontent.com/UW-Madison-Lee-Lab/LLM-judge-reporting/main/"
    "llm_judge_reporting/calibration.py"
)
TOLERANCE = 1e-9
Case = tuple[float, int, float, int, float, int]  # p, n, q0, m0, q1, m1


def default_grid() -> list[Case]:
    """Return inputs with Youden's J above 0, small and large samples, and the boundaries."""
    cases: list[Case] = []
    for p in (0.0, 0.2, 0.5, 0.8, 1.0):
        for q0, q1 in ((0.8, 0.9), (0.95, 0.99), (1.0, 1.0), (0.7, 0.75)):
            for n, m0, m1 in ((50, 20, 20), (500, 100, 200), (20000, 1000, 1000)):
                cases.append((p, n, q0, m0, q1, m1))
    return cases


def compare(
    reference_interval: Callable[[float, float, float, int, int, int, float], tuple[float, float]],
    reference_point: Callable[[float, float, float], float],
    grid: Sequence[Case],
    alpha: float = 0.05,
) -> dict[str, float]:
    """Return the largest absolute gaps in the point estimate and both interval limits.

    ``reference_interval(p, q0, q1, n, m0, m1, alpha)`` and ``reference_point(p, q0, q1)``
    follow the reference code's argument order.
    """
    gaps = {"point": 0.0, "low": 0.0, "high": 0.0}
    for p, n, q0, m0, q1, m1 in grid:
        ours_low, ours_high = adjusted_wald_interval(p, n, q0, m0, q1, m1, 1 - alpha)
        ref_low, ref_high = reference_interval(p, q0, q1, n, m0, m1, alpha)
        gaps["low"] = max(gaps["low"], abs(ours_low - ref_low))
        gaps["high"] = max(gaps["high"], abs(ours_high - ref_high))
        gaps["point"] = max(
            gaps["point"], abs(rogan_gladen(p, q0, q1)[0] - reference_point(p, q0, q1))
        )
    return gaps


def main() -> int:
    """Download the reference module, compare, print the gaps; return the exit code."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "reference_calibration.py"
        with urllib.request.urlopen(URL, timeout=30) as response:  # noqa: S310
            path.write_bytes(response.read())
        spec = importlib.util.spec_from_file_location("reference_calibration", path)
        if spec is None or spec.loader is None:
            print("could not load the reference module", file=sys.stderr)
            return 2
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        gaps = compare(module.confidence_interval, module.point_estimator, default_grid())
    for name, gap in gaps.items():
        print(f"largest {name} gap: {gap:.3e}")
    worst = max(gaps.values())
    print("OK: matches the reference code" if worst <= TOLERANCE else "MISMATCH with the reference")
    return 0 if worst <= TOLERANCE else 1


if __name__ == "__main__":
    sys.exit(main())
