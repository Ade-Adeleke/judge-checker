"""The ``--fail-over-bias`` gate over bias probe results."""

from __future__ import annotations

import math

from judge_checker.card import GateResult
from judge_checker.probes.base import ProbeResult

__all__ = ["probe_gates"]

_TOLERANCE = 1e-9


def probe_gates(results: list[ProbeResult], threshold: float) -> list[GateResult]:
    """One gate per probe that ran: it passes when ``|headline| <= threshold``.

    Skipped probes get no gate; an undefined headline fails. The comparison allows 1e-9 of
    rounding error.

    Examples
    --------
    >>> from judge_checker.models import Estimate
    >>> r = ProbeResult(name="length", metric="flip_rate", direction="-", n_items=10,
    ...                 headline=Estimate(value=0.2, ci_low=0.1, ci_high=0.3, method="wilson",
    ...                                   n=10))
    >>> probe_gates([r], 0.1)[0].passed
    False
    """
    gates = []
    for r in results:
        if r.headline is None:
            continue
        value = r.headline.value
        gates.append(
            GateResult(
                name=f"{r.name} |{r.metric}| <= {threshold!r}",
                threshold=threshold,
                value=value,
                passed=not math.isnan(value) and abs(value) <= threshold + _TOLERANCE,
            )
        )
    return gates
