"""Render a judge card as the JSON a shields.io endpoint badge reads."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from decimal import ROUND_FLOOR, ROUND_HALF_EVEN, Decimal
from typing import TYPE_CHECKING

from judge_checker.stats.categorical import CategoricalAgreement

if TYPE_CHECKING:
    from judge_checker.card import JudgeCard

# The cut points of Landis & Koch (1977), "The measurement of observer agreement for
# categorical data", Biometrics 33(1), applied to the lower end of the interval.
_BANDS = ((0.8, "brightgreen"), (0.6, "green"), (0.4, "yellow"), (0.2, "orange"))
_LOWEST = "red"
_FAILED = "red"
_UNKNOWN = "lightgrey"
_TOLERANCE = 1e-9  # the same rounding error the gates allow
_CENT = Decimal("0.01")


def _reaches(value: float, limit: float) -> bool:
    return value >= limit - _TOLERANCE


def _number(value: float, limits: Iterable[float]) -> str:
    """Two decimals, rounded down if rounding would lift the value to a limit it is below."""
    exact = Decimal(value)
    rounded = exact.quantize(_CENT, ROUND_HALF_EVEN)
    if any(not _reaches(value, limit) and _reaches(float(rounded), limit) for limit in limits):
        rounded = exact.quantize(_CENT, ROUND_FLOOR)
    return str(rounded + 0)  # + 0 turns -0.00 into 0.00


def render_badge(card: JudgeCard) -> str:
    """Render a judge card as JSON for a shields.io endpoint badge (ends with one newline).

    The number is the kappa that ``--fail-under-kappa`` gates: weighted kappa on an ordinal
    scale, Cohen's kappa otherwise. The colour follows the lower end of its interval, with the
    cut points of Landis & Koch (1977): 0.8 bright green, 0.6 green, 0.4 yellow, 0.2 orange,
    red below. A failed gate of any kind makes the badge red. It is grey when kappa or its
    interval is undefined, and when the judge agreed on every item, because the interval then
    has no width however few items there are. The schema is described at
    https://shields.io/badges/endpoint-badge.

    Examples
    --------
    >>> from judge_checker import validate
    >>> card = validate("examples/labels.jsonl", "examples/verdicts.jsonl")
    >>> print(render_badge(card), end="")
    {
      "schemaVersion": 1,
      "label": "judge kappa",
      "message": "0.68 [0.58, 0.78]",
      "color": "yellow"
    }
    """
    a = card.agreement
    if isinstance(a, CategoricalAgreement) and a.weighted_kappa is not None:
        kappa, name, label = a.weighted_kappa, "weighted_kappa", "judge weighted kappa"
    else:
        kappa, name, label = a.cohen_kappa, "cohen_kappa", "judge kappa"
    gated = [g.threshold for g in card.gates if g.name.startswith(f"{name} ")]
    limits = [0.0, 1.0, *(cut for cut, _ in _BANDS), *gated]

    undefined = math.isnan(kappa.value)
    if undefined:
        message, color = "undefined", _UNKNOWN
    elif math.isnan(kappa.ci_low) or math.isnan(kappa.ci_high):
        message, color = f"{_number(kappa.value, limits)}, no interval", _UNKNOWN
    else:
        value, low, high = (_number(x, limits) for x in (kappa.value, kappa.ci_low, kappa.ci_high))
        message = f"{value} [{low}, {high}]"
        if kappa.ci_level != 0.95:
            message += f" {kappa.ci_level * 100:g}% CI"
        if a.percent_agreement.value == 1:
            message += f", all {kappa.n} agree"
            color = _UNKNOWN
        else:
            color = next((c for cut, c in _BANDS if _reaches(kappa.ci_low, cut)), _LOWEST)
    if not card.gates_passed:
        message, color = f"{message}, gate failed", _FAILED

    badge: dict[str, object] = {
        "schemaVersion": 1,
        "label": label,
        "message": message,
        "color": color,
    }
    if undefined or not card.gates_passed:
        badge["isError"] = True  # shields.io then ignores ?color= and ?message= in the URL
    return json.dumps(badge, indent=2) + "\n"
