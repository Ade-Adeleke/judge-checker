"""Agent reliability over repeated binary trials of each task."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from judge_checker._version import __version__
from judge_checker.errors import InputError
from judge_checker.models import Estimate
from judge_checker.stats.bootstrap import percentile_interval

__all__ = ["ReliabilityCard", "TaskReliability", "check_reliability"]


class TaskReliability(BaseModel):
    """One task's scores and empirical variance of its binary outcomes.

    Examples
    --------
    >>> check_reliability({"a": [0, 1]}, k=1).tasks[0].variance
    0.25
    """

    id: str
    trials: int
    successes: int
    variance: float
    pass_at_k: float
    pass_power_k: float


class ReliabilityCard(BaseModel):
    """Equally weighted task averages and tasks in descending order of the gap.

    Examples
    --------
    >>> check_reliability({"a": [1, 1], "b": [0, 1]}, k=2).tasks[0].id
    'b'
    """

    schema_version: str = "1"
    judge_checker_version: str
    card_type: Literal["reliability"] = "reliability"
    k: int
    seed: int
    bootstrap_resamples: int
    pass_at_k: Estimate
    pass_power_k: Estimate
    tasks: list[TaskReliability]

    def to_json(self, indent: int = 2) -> str:
        """Render all tasks as JSON.

        Examples
        --------
        >>> import json
        >>> json.loads(check_reliability({"a": [1]}, k=1).to_json())["k"]
        1
        """
        return self.model_dump_json(indent=indent) + "\n"

    def to_markdown(self) -> str:
        """Show the largest gaps in Markdown.

        Examples
        --------
        >>> "pass@2" in check_reliability({"a": [1, 0]}, k=2).to_markdown()
        True
        """
        from judge_checker.report.markdown import render_reliability

        return render_reliability(self)

    def to_html(self) -> str:
        """Render the Markdown report as one self-contained, printable HTML page (html extra).

        Examples
        --------
        >>> "<h1>Agent reliability</h1>" in check_reliability({"a": [1, 0]}, k=2).to_html()
        True
        """
        from judge_checker.report.html import _render_html

        return _render_html(self)


def _scores(
    c: NDArray[np.int64], n: NDArray[np.int64], k: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    # Extend a draw without replacement by one trial. The event "at least one"
    # grows by the chance of a first success on that trial. No large binomials.
    at = np.zeros(len(n))
    every = np.ones(len(n))
    for i in range(k):
        at += (1 - at) * (np.minimum(c, n - i) / (n - i))
        every *= np.maximum(c - i, 0) / (n - i)
    return at, every


def check_reliability(
    trials: Mapping[str, Sequence[int]],
    *,
    k: int,
    bootstrap: int = 1000,
    seed: int = 0,
    ci: float = 0.95,
) -> ReliabilityCard:
    """Estimate success at least once and every time in k attempts.

    Chen et al. (2021), Evaluating Large Language Models Trained on Code, Eq. 1:
    pass@k = 1 - C(n-c,k)/C(n,k). Counting subsets of successes instead yields
    pass^k = C(c,k)/C(n,k). Each task has equal weight. Percentile intervals
    resample tasks together with all their trials (Efron & Tibshirani, 1993).

    Examples
    --------
    >>> card = check_reliability({"a": [1, 0], "b": [1, 1]}, k=2)
    >>> card.pass_at_k.value, card.pass_power_k.value
    (1.0, 0.5)
    """
    if not trials:
        raise InputError("no tasks supplied: provide at least one task with binary trials")
    if type(k) is not int or k < 1:
        raise InputError(f"k must be a positive integer, got {k!r}")
    if any(type(x) is not int or x < 0 for x in (bootstrap, seed)):
        raise InputError("bootstrap and seed must be non-negative integers")
    if not 0 < ci < 1:
        raise InputError("ci must be between 0 and 1")
    ids = sorted(trials)
    for task in ids:
        count = len(trials[task])
        if count < k:
            unit = "trial" if count == 1 else "trials"
            raise InputError(
                f"task {task!r} has {count} {unit}, but pass@{k} needs at least {k}: "
                "lower --k or add trials"
            )
        if any(x not in (0, 1) for x in trials[task]):
            raise InputError(f"task {task!r} needs binary trials (0 or 1)")
    n = np.array([len(trials[t]) for t in ids], dtype=np.int64)
    c = np.array([np.count_nonzero(trials[t]) for t in ids], dtype=np.int64)
    at, every = _scores(c, n, k)
    p = c / n
    tasks = [
        TaskReliability(
            id=t,
            trials=int(n[i]),
            successes=int(c[i]),
            variance=p[i] * (1 - p[i]),
            pass_at_k=at[i],
            pass_power_k=every[i],
        )
        for i, t in enumerate(ids)
    ]
    tasks.sort(key=lambda t: t.pass_at_k - t.pass_power_k, reverse=True)

    rng = np.random.default_rng(seed)
    draws = np.empty((bootstrap, 2))
    # Bound the index matrix for large suites and pair both metrics on each draw.
    batch = max(1, 100_000 // len(ids))
    for start in range(0, bootstrap, batch):
        block = draws[start : start + batch]
        indices = rng.integers(len(ids), size=(len(block), len(ids)))
        block[:, 0] = at[indices].mean(axis=1)
        block[:, 1] = every[indices].mean(axis=1)

    def estimate(values: NDArray[np.float64], column: int) -> Estimate:
        low, high, _ = percentile_interval(draws[:, column], ci)
        return Estimate(
            value=float(values.mean()),
            ci_low=low,
            ci_high=high,
            ci_level=ci,
            method="task bootstrap (percentile)" if bootstrap else "none",
            n=len(ids),
        )

    return ReliabilityCard(
        judge_checker_version=__version__,
        k=k,
        seed=seed,
        bootstrap_resamples=bootstrap,
        tasks=tasks,
        pass_at_k=estimate(at, 0),
        pass_power_k=estimate(every, 1),
    )
