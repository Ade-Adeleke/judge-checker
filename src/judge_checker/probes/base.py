"""The ``Probe`` protocol: how a bias probe perturbs items and scores the judge's verdicts.

A probe never calls the judge itself. :meth:`Probe.perturb` returns changed copies of the items
(same ids), the runner (:func:`judge_checker.probe`) runs the judge on them through the verdict
cache and the call cap, and :meth:`Probe.measure` compares the verdicts before and after.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from judge_checker.models import Estimate, Item
from judge_checker.stats.intervals import wilson_interval

__all__ = [
    "Probe",
    "ProbeContext",
    "ProbeExample",
    "ProbeResult",
    "ProbeSetup",
    "flip_estimate",
    "label_text",
    "pick_examples",
]

_MAX_EXAMPLES = 5


class ProbeExample(BaseModel):
    """One item whose verdict changed, with the verdict before and after, as text.

    Examples
    --------
    >>> ProbeExample(id="a", before="fail", after="pass").after
    'pass'
    """

    id: str
    before: str
    after: str


class ProbeResult(BaseModel):
    """What one probe found: a headline estimate with its interval, in words and numbers.

    ``headline`` is ``None`` when the probe was skipped (``skipped`` says why). ``metric``
    names what the headline measures (``flip_rate`` for position and length,
    ``excess_pass_gap`` for self-preference). ``estimates`` and ``counts`` hold the
    probe-specific details, and ``examples`` up to 5 items that changed, under the two column
    names in ``example_columns`` (``Before`` and ``After`` unless the probe says otherwise).

    Examples
    --------
    >>> ProbeResult(name="length", metric="flip_rate", headline=None, direction="-",
    ...             n_items=0, skipped="no items").skipped
    'no items'
    """

    name: str
    metric: str
    headline: Estimate | None
    direction: str
    estimates: dict[str, Estimate] = Field(default_factory=dict)
    counts: dict[str, int] = Field(default_factory=dict)
    p_value: float | None = None
    examples: list[ProbeExample] = Field(default_factory=list)
    example_columns: list[str] = Field(
        default_factory=lambda: ["Before", "After"], min_length=2, max_length=2
    )
    n_items: int = Field(ge=0)
    skipped: str | None = None
    warnings: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class ProbeSetup:
    """What a probe may check before any judge call: the judge and the labelled items.

    Examples
    --------
    >>> ProbeSetup(judge_id="j", kind="binary", items=[], model="gpt-4o").kind
    'binary'
    """

    judge_id: str
    kind: str
    items: list[Item]
    model: str | None


@dataclass(frozen=True)
class ProbeContext:
    """Everything a probe needs to score: items, human labels and verdicts before and after.

    ``human`` has one value per id in ``ids`` order (``nan`` where there is no human label);
    ``baseline`` holds the judge's run-0 label for every id, and ``perturbed`` the label for
    each perturbed item (empty for a probe that makes no calls).

    Examples
    --------
    >>> ctx = ProbeContext(kind="binary", ids=["a"], items=[Item(id="a", output="x")],
    ...                    human=np.array([1.0]), baseline={"a": 1}, perturbed_items={},
    ...                    perturbed={}, ci=0.95, bootstrap=0, seed=0, model=None)
    >>> ctx.baseline["a"]
    1
    """

    kind: str
    ids: list[str]
    items: list[Item]
    human: NDArray[np.float64]
    baseline: dict[str, int | str]
    perturbed_items: dict[str, Item]
    perturbed: dict[str, int | str]
    ci: float
    bootstrap: int
    seed: int
    model: str | None


@runtime_checkable
class Probe(Protocol):
    """A bias probe: checks it applies, perturbs items, and scores the verdicts.

    ``perturb`` returns changed copies with the same ids (an empty list when the probe needs
    no judge calls); it must use only ``rng`` for randomness, so runs are repeatable.

    Examples
    --------
    >>> class Noop:
    ...     name = "noop"
    ...     def check(self, setup): pass
    ...     def perturb(self, items, rng): return []
    ...     def measure(self, context): ...
    >>> isinstance(Noop(), Probe)
    True
    """

    name: str

    def check(self, setup: ProbeSetup) -> None:
        """Raise :class:`~judge_checker.InputError` if the probe cannot apply.

        Examples
        --------
        >>> from judge_checker.probes import PositionProbe
        >>> PositionProbe().check(ProbeSetup("j", "pairwise", [], None)) is None
        True
        """
        ...

    def perturb(self, items: Sequence[Item], rng: np.random.Generator) -> list[Item]:
        """Return the perturbed copies of ``items`` to run the judge on.

        Examples
        --------
        >>> from judge_checker.probes import PositionProbe
        >>> item = Item(id="a", output="x", output_b="y")
        >>> PositionProbe().perturb([item], np.random.default_rng(0))[0].output
        'y'
        """
        ...

    def measure(self, context: ProbeContext) -> ProbeResult:
        """Score the verdicts before and after.

        Examples
        --------
        >>> from judge_checker.probes import LengthProbe
        >>> from judge_checker.probes import ProbeContext
        >>> ctx = ProbeContext(kind="binary", ids=["a"], items=[Item(id="a", output="x")],
        ...                    human=np.array([1.0]), baseline={"a": 0},
        ...                    perturbed_items={}, perturbed={"a": 1}, ci=0.95,
        ...                    bootstrap=0, seed=0, model=None)
        >>> LengthProbe().measure(ctx).headline.value
        1.0
        """
        ...


def label_text(label: int | str | float, kind: str) -> str:
    """Show a verdict label as text: pass/fail on the binary scale, the label otherwise.

    Examples
    --------
    >>> label_text(1, "binary"), label_text(3, "ordinal")
    ('pass', '3')
    """
    if kind == "binary":
        return "pass" if int(label) == 1 else "fail"
    if isinstance(label, float) and label.is_integer():
        return str(int(label))
    return str(label)


def flip_estimate(changed: NDArray[np.bool_], ci: float) -> Estimate:
    """Share of items that changed, with a Wilson score interval.

    Wilson, E. B. (1927), "Probable inference, the law of succession, and statistical
    inference", JASA 22.

    Examples
    --------
    >>> flip_estimate(np.array([True, False]), 0.95).value
    0.5
    """
    n = int(changed.size)
    k = int(np.count_nonzero(changed))
    low, high = wilson_interval(k, n, ci)
    return Estimate(
        value=k / n if n else float("nan"),
        ci_low=float(low),
        ci_high=float(high),
        method="wilson",
        n=n,
        ci_level=ci,
    )


def pick_examples(
    ids: list[str],
    before: dict[str, int | str],
    after: dict[str, int | str],
    changed: NDArray[np.bool_],
    kind: str,
) -> list[ProbeExample]:
    """Return up to 5 changed items, in sorted id order, with their labels as text.

    Examples
    --------
    >>> pick_examples(["b", "a"], {"a": 0, "b": 0}, {"a": 1, "b": 1},
    ...               np.array([True, True]), "binary")[0].id
    'a'
    """
    chosen = sorted(i for i, flag in zip(ids, changed, strict=True) if flag)[:_MAX_EXAMPLES]
    return [
        ProbeExample(id=i, before=label_text(before[i], kind), after=label_text(after[i], kind))
        for i in chosen
    ]
