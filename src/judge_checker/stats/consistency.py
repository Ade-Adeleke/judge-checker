"""Consistency of a judge across repeated runs: flip rate and Fleiss' kappa."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from judge_checker.errors import InputError
from judge_checker.models import Estimate, Verdict
from judge_checker.stats.bootstrap import percentile_interval
from judge_checker.stats.humans import fleiss_kappa, rating_counts
from judge_checker.stats.intervals import wilson_interval

__all__ = ["Consistency", "consistency", "fleiss_bootstrap"]

_MAX_FLIPPED_IDS = 10


class Consistency(BaseModel):
    """How repeatable a judge is across runs.

    Holds the share of items whose verdict changed between runs and Fleiss' kappa across the
    runs, each with a confidence interval. ``rerun_flip_rate`` is the chance that one rerun
    changes a verdict; it is ``None`` on cards saved by versions without it.

    Examples
    --------
    >>> from judge_checker.models import Verdict
    >>> v = [Verdict(item_id=i, label=l, sample_index=s, judge_id="j")
    ...      for i, ls in {"a": [1, 1], "b": [1, 0]}.items() for s, l in enumerate(ls)]
    >>> consistency(v, bootstrap=0).flip_rate.value
    0.5
    """

    flip_rate: Estimate
    rerun_flip_rate: Estimate | None = None
    fleiss_kappa: Estimate
    n_items: int
    runs: int
    n_incomplete: int
    judge_id: str
    labels: list[str]
    flipped_ids: list[str]
    warnings: list[str]


def fleiss_bootstrap(
    counts: NDArray[np.int64], level: float, n_boot: int, rng: np.random.Generator
) -> tuple[float, float, int]:
    """Percentile bootstrap interval for Fleiss' kappa, resampling items (vectorised).

    Each draw gives every item a multinomial weight; per-item agreement and category shares
    are weighted sums, so no per-draw Python loop is needed. Draws in which every verdict falls
    in one category are undefined (``nan``); their number is the third value returned.

    Examples
    --------
    >>> counts = np.array([[3, 0], [2, 1], [0, 3], [1, 2]], dtype=np.int64)
    >>> low, high, dropped = fleiss_bootstrap(counts, 0.95, 100, np.random.default_rng(0))
    >>> low <= high
    True
    """
    n, k = counts.shape
    raters = float(counts[0].sum())
    c = counts.astype(np.float64)
    per_item = ((c**2).sum(axis=1) - raters) / (raters * (raters - 1))
    weights = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(np.float64)
    mean_agreement = weights @ per_item / n
    shares = (weights @ c) / (n * raters)
    p_e = (shares**2).sum(axis=1)
    undefined = p_e >= 1.0 - 1e-12
    kappa = np.full(n_boot, np.nan)
    ok = ~undefined
    kappa[ok] = (mean_agreement[ok] - p_e[ok]) / (1.0 - p_e[ok])
    return percentile_interval(kappa, level)


def _sort_key(label: object) -> tuple[bool, object]:
    return (isinstance(label, str), label)


def consistency(
    verdicts: Sequence[Verdict],
    *,
    level: float = 0.95,
    bootstrap: int = 1000,
    seed: int = 0,
    judge_id: str | None = None,
) -> Consistency:
    """Flip rate and Fleiss' kappa across repeated verdicts on the same items.

    The flip rate is the share of items with at least one disagreement between runs, with a Wilson
    interval. It grows with the number of runs, so ``rerun_flip_rate`` gives the mean share of
    items that differ between two runs, over all pairs of runs: 1 minus Fleiss's mean observed
    agreement. With two runs, or no disagreement at all, it is the flip rate itself; otherwise its
    interval is the same bootstrap as for kappa. Fleiss' kappa treats each run as a rater; its
    interval is a seeded percentile bootstrap over items (``bootstrap=0`` turns it off). Items
    with fewer runs than the most-run item are left out and counted in ``n_incomplete``.

    References
    ----------
    Fleiss, J. L. (1971). Measuring nominal scale agreement among many raters.
    Psychological Bulletin, 76(5), 378-382.
    Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference.

    Raises
    ------
    InputError
        For a ``level`` outside (0, 1), ``bootstrap`` below 0, several judges without
        ``judge_id``, an unknown ``judge_id``, a repeated ``sample_index`` for an item, fewer
        than two runs, or fewer than two complete items.

    Examples
    --------
    >>> from judge_checker.models import Verdict
    >>> data = {"a": [1, 1, 1], "b": [1, 1, 0], "c": [0, 0, 0], "d": [1, 0, 0]}
    >>> v = [Verdict(item_id=i, label=l, sample_index=s, judge_id="j")
    ...      for i, ls in data.items() for s, l in enumerate(ls)]
    >>> c = consistency(v, bootstrap=0)
    >>> c.flip_rate.value, round(c.fleiss_kappa.value, 3), c.flipped_ids
    (0.5, 0.333, ['b', 'd'])
    >>> round(c.rerun_flip_rate.value, 3)
    0.333
    """
    if not 0.0 < level < 1.0:
        raise InputError(f"level={level!r} must be between 0 and 1, for example 0.95")
    if isinstance(bootstrap, bool) or not isinstance(bootstrap, int) or bootstrap < 0:
        raise InputError(
            f"bootstrap={bootstrap!r} must be 0 (off) or a whole number of draws, for example 1000"
        )
    if not verdicts:
        raise InputError("no verdicts to check; run the judge on some items first")
    judges = sorted({v.judge_id for v in verdicts})
    if judge_id is None:
        if len(judges) > 1:
            raise InputError(
                f"the verdicts come from several judges ({', '.join(judges)}); "
                "pass judge_id= to choose one"
            )
        judge_id = judges[0] if judges else ""
    elif judge_id not in judges:
        raise InputError(
            f"no verdicts from judge {judge_id!r}; available: {', '.join(judges) or 'none'}"
        )
    by_item: dict[str, dict[int, object]] = defaultdict(dict)
    for v in verdicts:
        if v.judge_id != judge_id:
            continue
        if v.sample_index in by_item[v.item_id]:
            raise InputError(
                f"item {v.item_id!r} has two verdicts for sample_index={v.sample_index}; "
                "each run of an item needs its own sample_index"
            )
        by_item[v.item_id][v.sample_index] = v.label
    runs = max((len(r) for r in by_item.values()), default=0)
    if runs < 2:
        raise InputError(
            "consistency needs at least 2 verdicts per item, but every item has one; "
            "run the judge several times, for example run_judge(..., runs=3)"
        )
    complete = {i: r for i, r in by_item.items() if len(r) == runs}
    n_incomplete = len(by_item) - len(complete)
    if len(complete) < 2:
        raise InputError(
            f"only {len(complete)} item(s) have all {runs} runs; consistency needs at least "
            "2 complete items"
        )
    warnings: list[str] = []
    if n_incomplete:
        warnings.append(
            f"{n_incomplete} item(s) had fewer than {runs} verdicts (incomplete) and were left out"
        )
    ids = list(complete)
    levels = sorted({lab for r in complete.values() for lab in r.values()}, key=_sort_key)
    position = {lab: n for n, lab in enumerate(levels)}
    index = np.array(
        [[position[complete[i][s]] for s in sorted(complete[i])] for i in ids], dtype=np.int64
    )
    counts = rating_counts(index, len(levels))
    n = len(ids)

    flipped = (index != index[:, :1]).any(axis=1)
    n_flipped = int(flipped.sum())
    low, high = wilson_interval(n_flipped, n, level)
    flip = Estimate(
        value=n_flipped / n,
        ci_low=float(low),
        ci_high=float(high),
        method="wilson",
        n=n,
        ci_level=level,
    )
    rerun = flip
    if runs > 2 and n_flipped:
        same = (counts**2).sum(axis=1) - runs  # ordered pairs of runs that agree
        differs = 1.0 - same / (runs * (runs - 1))
        r_low = r_high = math.nan
        if bootstrap > 0:
            weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), bootstrap)
            r_low, r_high, _ = percentile_interval(weights @ differs / n, level)
        rerun = Estimate(
            value=float(differs.mean()),
            ci_low=r_low,
            ci_high=r_high,
            method="bootstrap" if bootstrap > 0 else "fleiss",
            n=n,
            ci_level=level,
        )
    kappa = fleiss_kappa(counts)
    k_low = k_high = math.nan
    method = "fleiss"
    if math.isnan(kappa):
        warnings.append(
            "every verdict is the same label, so Fleiss' kappa is undefined (the flip rate is 0)"
        )
    elif bootstrap > 0:
        k_low, k_high, dropped = fleiss_bootstrap(
            counts, level, bootstrap, np.random.default_rng(seed)
        )
        method = "bootstrap"
        if dropped:
            warnings.append(
                f"{dropped} of {bootstrap} bootstrap draws had a single label throughout and "
                "were left out of the kappa interval"
            )
    return Consistency(
        flip_rate=flip,
        rerun_flip_rate=rerun,
        fleiss_kappa=Estimate(
            value=kappa, ci_low=k_low, ci_high=k_high, method=method, n=n, ci_level=level
        ),
        n_items=n,
        runs=runs,
        n_incomplete=n_incomplete,
        judge_id=judge_id,
        labels=[str(lab) for lab in levels],
        flipped_ids=[i for i, f in zip(ids, flipped, strict=True) if f][:_MAX_FLIPPED_IDS],
        warnings=warnings,
    )
