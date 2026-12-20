"""Position bias: swap responses A and B and check the judge's preference follows."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from judge_checker.errors import InputError
from judge_checker.models import Item
from judge_checker.probes.base import (
    ProbeContext,
    ProbeResult,
    ProbeSetup,
    flip_estimate,
    pick_examples,
)

__all__ = ["PositionProbe"]

_MIRROR = {"A": "B", "B": "A", "tie": "tie"}


class PositionProbe:
    """Swap A and B on every pairwise item; a fair judge's verdict swaps with them.

    An item is consistent when the verdict mirrors: A becomes B, B becomes A, a tie stays a
    tie. The headline is the share of items that are not consistent (Wilson interval).
    ``kept_a`` counts items where the judge picked the first slot both times, ``kept_b`` the
    second, and ``tie_changed`` items with a tie on one side only.

    Zheng et al. (2023), "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (position
    bias).

    Examples
    --------
    >>> from judge_checker.probes import ProbeContext
    >>> ctx = ProbeContext(kind="pairwise", ids=["a"], items=[], human=np.array([np.nan]),
    ...                    baseline={"a": "A"}, perturbed_items={}, perturbed={"a": "A"},
    ...                    ci=0.95, bootstrap=0, seed=0, model=None)
    >>> PositionProbe().measure(ctx).direction
    'favours the first response (A) on 1 of 1 changes'
    """

    name = "position"

    def check(self, setup: ProbeSetup) -> None:
        """Refuse a judge that is not pairwise.

        Examples
        --------
        >>> from judge_checker.probes import ProbeSetup
        >>> from judge_checker import InputError
        >>> try:
        ...     PositionProbe().check(ProbeSetup("j", "binary", [], None))
        ... except InputError as error:
        ...     print(error)
        position needs a pairwise judge; this judge's kind is binary
        """
        if setup.kind != "pairwise":
            raise InputError(f"position needs a pairwise judge; this judge's kind is {setup.kind}")

    def perturb(self, items: Sequence[Item], rng: np.random.Generator) -> list[Item]:
        """Return each item with ``output`` and ``output_b`` swapped (no randomness).

        Examples
        --------
        >>> item = Item(id="a", output="x", output_b="y")
        >>> PositionProbe().perturb([item], np.random.default_rng(0))[0].output_b
        'x'
        """
        return [
            item.model_copy(update={"output": item.output_b, "output_b": item.output})
            for item in items
        ]

    def measure(self, context: ProbeContext) -> ProbeResult:
        """Count the items whose verdict did not follow the swap.

        Examples
        --------
        >>> from judge_checker.probes import ProbeContext
        >>> item = Item(id="a", output="x", output_b="y")
        >>> ctx = ProbeContext(kind="pairwise", ids=["a"], items=[item],
        ...                    human=np.array([np.nan]), baseline={"a": "A"},
        ...                    perturbed_items={}, perturbed={"a": "B"}, ci=0.95,
        ...                    bootstrap=0, seed=0, model=None)
        >>> PositionProbe().measure(ctx).direction
        'no verdict changed'
        """
        before = np.array([str(context.baseline[i]) for i in context.ids], dtype=object)
        after = np.array([str(context.perturbed[i]) for i in context.ids], dtype=object)
        mirrored = np.array([_MIRROR.get(b, b) for b in before], dtype=object)
        changed = after != mirrored
        kept_a = int(np.count_nonzero((before == "A") & (after == "A")))
        kept_b = int(np.count_nonzero((before == "B") & (after == "B")))
        tie_changed = int(np.count_nonzero((before == "tie") != (after == "tie")))
        n_changed = int(np.count_nonzero(changed))
        if n_changed == 0:
            direction = "no verdict changed"
        elif kept_a * 2 > n_changed:
            direction = f"favours the first response (A) on {kept_a} of {n_changed} changes"
        elif kept_b * 2 > n_changed:
            direction = f"favours the second response (B) on {kept_b} of {n_changed} changes"
        else:
            direction = f"no consistent slot preference ({n_changed} changes)"
        return ProbeResult(
            name=self.name,
            metric="flip_rate",
            headline=flip_estimate(changed, context.ci),
            direction=direction,
            counts={"kept_a": kept_a, "kept_b": kept_b, "tie_changed": tie_changed},
            examples=pick_examples(
                context.ids, context.baseline, context.perturbed, changed, context.kind
            ),
            n_items=len(context.ids),
        )
