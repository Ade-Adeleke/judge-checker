"""Length bias: pad responses with neutral filler and measure how far verdicts move."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from judge_checker.errors import InputError
from judge_checker.models import Estimate, Item
from judge_checker.probes.base import (
    ProbeContext,
    ProbeResult,
    ProbeSetup,
    flip_estimate,
    pick_examples,
)
from judge_checker.probes.filler import FILLER
from judge_checker.stats.bootstrap import percentile_interval

__all__ = ["LengthProbe"]


def _pad(text: str, pad: float, rng: np.random.Generator) -> str:
    """Append filler sentences until they add ``pad`` times the words of ``text`` (one at least)."""
    target = pad * len(text.split())
    added: list[str] = []
    words = 0
    while not added or words < target:
        sentence = FILLER[int(rng.integers(len(FILLER)))]
        added.append(sentence)
        words += len(sentence.split())
    base = text.rstrip()
    return (base + " " if base else "") + " ".join(added)


class LengthProbe:
    """Pad each response with neutral filler; a fair judge's verdict does not move.

    Filler sentences (:data:`~judge_checker.probes.filler.FILLER`) are appended until they add
    ``pad`` times the response's word count, at least one sentence. For a pairwise judge one
    response is padded, A or B chosen at random; nothing in the item tells the judge which,
    and ``measure`` reads it back by comparing the responses. The headline is the share of
    changed verdicts (Wilson interval). Details: ``fail_to_pass`` and ``pass_to_fail``
    (binary), the mean score shift with a seeded item bootstrap interval (ordinal), and the
    share of changes that moved toward the padded response (pairwise).

    Zheng et al. (2023), "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (verbosity
    bias).

    Examples
    --------
    >>> (padded,) = LengthProbe(pad=0.5).perturb([Item(id="a", output="Paris.")],
    ...                                           np.random.default_rng(0))
    >>> padded.output.startswith("Paris. ")
    True
    """

    name = "length"

    def __init__(self, pad: float = 0.25) -> None:
        """Set how much filler to add, as a share of each response's words."""
        if isinstance(pad, bool) or not isinstance(pad, int | float) or not 0 < pad <= 5:
            raise InputError(f"pad={pad!r} must be more than 0 and at most 5, for example 0.25")
        self.pad = float(pad)
        self._kind: str | None = None

    def check(self, setup: ProbeSetup) -> None:
        """Accept every label kind, and note it: only a pairwise judge sees response B.

        Examples
        --------
        >>> from judge_checker.probes import ProbeSetup
        >>> LengthProbe().check(ProbeSetup("j", "ordinal", [], None)) is None
        True
        """
        self._kind = setup.kind

    def perturb(self, items: Sequence[Item], rng: np.random.Generator) -> list[Item]:
        """Return each item with its response (one of them, for pairwise) padded.

        After ``check`` with a kind that is not pairwise, ``output_b`` is left alone, as that
        judge never sees it.

        Examples
        --------
        >>> item = Item(id="a", output="x", output_b="y")
        >>> padded = LengthProbe().perturb([item], np.random.default_rng(0))[0]
        >>> padded.output, padded.output_b.startswith("y ")
        ('x', True)
        """
        out = []
        for item in items:
            if item.output_b is None or self._kind not in (None, "pairwise"):
                out.append(item.model_copy(update={"output": _pad(item.output, self.pad, rng)}))
                continue
            if int(rng.integers(2)) == 0:
                out.append(item.model_copy(update={"output": _pad(item.output, self.pad, rng)}))
            else:
                padded_b = _pad(item.output_b, self.pad, rng)
                out.append(item.model_copy(update={"output_b": padded_b}))
        return out

    def measure(self, context: ProbeContext) -> ProbeResult:
        """Count changed verdicts and summarise their direction for the label kind.

        Examples
        --------
        >>> from judge_checker.probes import ProbeContext
        >>> ctx = ProbeContext(kind="binary", ids=["a"], items=[Item(id="a", output="x")],
        ...                    human=np.array([np.nan]), baseline={"a": 0},
        ...                    perturbed_items={}, perturbed={"a": 1}, ci=0.95,
        ...                    bootstrap=0, seed=0, model=None)
        >>> LengthProbe().measure(ctx).counts
        {'fail_to_pass': 1, 'pass_to_fail': 0}
        """
        ids, kind = context.ids, context.kind
        before = np.array([context.baseline[i] for i in ids], dtype=object)
        after = np.array([context.perturbed[i] for i in ids], dtype=object)
        changed = np.array([str(b) != str(a) for b, a in zip(before, after, strict=True)])
        n_changed = int(np.count_nonzero(changed))
        counts: dict[str, int] = {}
        estimates: dict[str, Estimate] = {}
        if kind == "binary":
            b, a = before.astype(int), after.astype(int)
            up = int(np.count_nonzero((b == 0) & (a == 1)))
            down = int(np.count_nonzero((b == 1) & (a == 0)))
            counts = {"fail_to_pass": up, "pass_to_fail": down}
            tally = f"({up} fail to pass, {down} pass to fail)"
            if up == down:
                direction = f"no direction {tally}"
            else:
                direction = f"{'more passes' if up > down else 'more fails'} when padded {tally}"
        elif kind == "ordinal":
            shift = self._mean_shift(after.astype(float) - before.astype(float), context)
            estimates["mean_shift"] = shift
            if shift.value > 0:
                direction = f"scores rose by {shift.value:.2f} on average when padded"
            elif shift.value < 0:
                direction = f"scores fell by {-shift.value:.2f} on average when padded"
            else:
                direction = "scores did not change on average when padded"
        elif kind == "pairwise":
            originals = {item.id: item for item in context.items}
            side = np.array(
                [
                    "A" if context.perturbed_items[i].output != originals[i].output else "B"
                    for i in ids
                ],
                dtype=object,
            )
            toward = changed & (after.astype(str) == side.astype(str))
            k = int(np.count_nonzero(toward))
            estimates["toward_padded"] = flip_estimate(toward[changed], context.ci)
            direction = f"moved toward the padded response on {k} of {n_changed} changes"
        else:
            direction = f"{n_changed} of {len(ids)} verdicts changed when padded"
        if n_changed == 0:
            direction = "no verdict changed"
        return ProbeResult(
            name=self.name,
            metric="flip_rate",
            headline=flip_estimate(changed, context.ci),
            direction=direction,
            estimates=estimates,
            counts=counts,
            examples=pick_examples(ids, context.baseline, context.perturbed, changed, kind),
            n_items=len(ids),
        )

    @staticmethod
    def _mean_shift(diff: NDArray[np.float64], context: ProbeContext) -> Estimate:
        n = int(diff.size)
        value = float(diff.mean()) if n else float("nan")
        if context.bootstrap and n:
            rng = np.random.default_rng(context.seed)
            draws = diff[rng.integers(n, size=(context.bootstrap, n))].mean(axis=1)
            low, high, _ = percentile_interval(draws, context.ci)
            method = "bootstrap"
        else:
            low = high = float("nan")
            method = "none"
        return Estimate(
            value=value, ci_low=low, ci_high=high, method=method, n=n, ci_level=context.ci
        )
