"""Run a judge over items, several times each, through the verdict cache."""

from __future__ import annotations

import json
import os
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from judge_checker.errors import CallLimitError, InputError, JudgeError
from judge_checker.io import parse_label
from judge_checker.judges.base import Judge
from judge_checker.judges.cache import VerdictCache, make_key
from judge_checker.models import Item, Verdict

__all__ = ["RunResult", "plan_calls", "run_judge", "save_verdicts"]

_KINDS = ("binary", "ordinal", "nominal", "pairwise")


class RunResult(BaseModel):
    """The verdicts from a run, and how many calls were made or served from the cache.

    Examples
    --------
    >>> RunResult(verdicts=[], n_calls=0, n_cached=0, judge_id="j", params={}).n_calls
    0
    """

    verdicts: list[Verdict]
    n_calls: int
    n_cached: int
    judge_id: str
    params: dict[str, Any]


def _normalise(judge: Judge, item: Item, sample_index: int, result: object, kind: str) -> Verdict:
    """Turn whatever the judge returned into a verdict on this item, run and judge."""
    where = f"judge {judge.id!r}, item {item.id!r} (sample {sample_index})"
    raw = None
    label = result
    if isinstance(result, Verdict):
        label, raw = result.label, result.raw
    try:
        parsed = parse_label(kind, label, where=where)
    except InputError as error:
        raise JudgeError(str(error)) from error
    return Verdict(
        item_id=item.id, label=parsed, raw=raw, sample_index=sample_index, judge_id=judge.id
    )


def run_judge(
    judge: Judge,
    items: Sequence[Item],
    *,
    runs: int = 1,
    kind: str | None = None,
    cache: VerdictCache | None | Literal["default"] = "default",
    max_calls: int | None = None,
) -> RunResult:
    """Run ``judge`` ``runs`` times on every item and return the verdicts.

    Each call is looked up in the verdict cache first (see :class:`VerdictCache`); only misses
    call the judge. Finished verdicts are written to the cache as the run goes, so after a
    failure, running the same call again continues where it stopped. ``cache="default"`` uses
    the default cache file (a broken cache only produces a warning), a :class:`VerdictCache`
    uses that one, and ``None`` runs without any cache. A judge whose ``fingerprint`` is
    ``None`` is never cached.

    ``max_calls`` caps the judge calls this run may make (cached verdicts are free). A judge
    with an integer ``calls_made`` attribute (such as :class:`LLMJudge`, which counts its
    retries) is charged by the growth of that counter. When the cap is reached the run stops
    with a :class:`JudgeError`; finished verdicts stay in the cache, so a rerun with a higher
    cap continues.

    Raises
    ------
    InputError
        For ``runs`` below 1, no items, duplicate item ids or an unknown ``kind``.
    JudgeError
        If the judge raises or returns something that is not a label on the scale; the message
        names the item and run.

    Examples
    --------
    >>> from judge_checker import Item
    >>> from judge_checker.judges import CallableJudge
    >>> judge = CallableJudge(lambda item: "pass" if "ok" in item.output else "fail", id="demo")
    >>> result = run_judge(judge, [Item(id="a", output="ok"), Item(id="b", output="no")],
    ...                    runs=2, cache=None)
    >>> [(v.item_id, v.sample_index, v.label) for v in result.verdicts]
    [('a', 0, 1), ('a', 1, 1), ('b', 0, 0), ('b', 1, 0)]
    """
    items = list(items)
    if kind is None:
        kind = str(getattr(judge, "kind", "binary"))
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
        raise InputError(f"runs={runs!r} must be a whole number of at least 1")
    if max_calls is not None and (
        isinstance(max_calls, bool) or not isinstance(max_calls, int) or max_calls < 0
    ):
        raise InputError(f"max_calls={max_calls!r} must be a whole number of 0 or more, or None")
    if not isinstance(getattr(judge, "id", None), str) or not judge.id:
        raise InputError('the judge needs a text `id` (for example id="my-judge")')
    if cache is not None and cache != "default" and not isinstance(cache, VerdictCache):
        raise InputError(
            f'cache={cache!r} must be "default", None or a VerdictCache (a path goes in '
            "VerdictCache(path))"
        )
    if cache is not None and getattr(judge, "fingerprint", None) is None:
        warnings.warn(
            f"judge {judge.id!r} cannot be fingerprinted, so its verdicts are not cached; "
            "give CallableJudge a cache_key= to cache them",
            UserWarning,
            stacklevel=2,
        )
    if kind not in _KINDS:
        raise InputError(f"unknown label kind {kind!r}; use one of {', '.join(_KINDS)}")
    if not items:
        raise InputError("items is empty; give the run at least one item")
    seen: set[str] = set()
    for item in items:
        if item.id in seen:
            raise InputError(f"item id {item.id!r} appears more than once; item ids must be unique")
        seen.add(item.id)

    owned: VerdictCache | None = None
    store: VerdictCache | None
    if cache == "default":
        try:
            store = owned = VerdictCache()
        except InputError as error:
            warnings.warn(f"{error}; continuing without a cache", UserWarning, stacklevel=2)
            store = None
    else:
        store = cache
    verdicts: list[Verdict] = []
    n_calls = n_cached = 0
    start_counter = _counter(judge)

    def spent() -> int:
        now = _counter(judge)
        return n_calls if now is None or start_counter is None else now - start_counter

    def stopped() -> JudgeError:
        return _Stopped(spent(), max_calls, len(verdicts), cached=store is not None)

    # A judge that counts its own calls (LLMJudge) also stops a retry at the cap.
    has_ceiling = hasattr(judge, "call_ceiling") and start_counter is not None
    previous_ceiling = getattr(judge, "call_ceiling", None)
    if has_ceiling and max_calls is not None and start_counter is not None:
        judge.call_ceiling = start_counter + max_calls  # type: ignore[attr-defined]

    def cache_failed(error: InputError) -> None:
        nonlocal store
        if owned is None:
            raise error
        warnings.warn(f"{error}; continuing without a cache", UserWarning, stacklevel=3)
        store = None

    try:
        for item in items:
            for sample_index in range(runs):
                key = make_key(judge, item, sample_index) if store is not None else None
                hit = None
                if store is not None and key is not None:
                    try:
                        hit = store.get(key)
                    except InputError as error:
                        cache_failed(error)
                if hit is not None:
                    try:
                        verdicts.append(_normalise(judge, item, sample_index, hit, kind))
                    except JudgeError:
                        pass  # an entry that no longer fits the scale is a miss
                    else:
                        n_cached += 1
                        continue
                if max_calls is not None and spent() >= max_calls:
                    raise stopped()
                try:
                    result = judge(item, sample_index=sample_index)
                    verdict = _normalise(judge, item, sample_index, result, kind)
                except CallLimitError:
                    raise stopped() from None
                except JudgeError as error:
                    raise _with_resume_advice(error, store) from error.__cause__
                except Exception as error:
                    raise _with_resume_advice(
                        JudgeError(
                            f"judge {judge.id!r} failed on item {item.id!r} "
                            f"(sample {sample_index}): {error}"
                        ),
                        store,
                    ) from error
                n_calls += 1
                verdicts.append(verdict)
                if store is not None and key is not None:
                    try:
                        store.put(key, verdict)
                    except InputError as error:
                        cache_failed(error)
    finally:
        if has_ceiling:
            judge.call_ceiling = previous_ceiling  # type: ignore[attr-defined]
        if owned is not None:
            owned.close()
        elif store is not None:
            store.flush()
    return RunResult(
        verdicts=verdicts,
        n_calls=n_calls,
        n_cached=n_cached,
        judge_id=judge.id,
        params=dict(getattr(judge, "params", None) or {}),
    )


class _Stopped(JudgeError):
    """``max_calls`` was reached; keeps the numbers so a caller can restate the whole cap."""

    def __init__(self, calls: int, cap: int | None, saved: int, *, cached: bool) -> None:
        self.calls, self.cap, self.saved, self.cached = calls, cap, saved, cached
        advice = (
            f"; {saved} verdicts so far are saved in the cache, so running again with a "
            "higher max_calls continues from here"
            if cached
            else "; raise max_calls to finish the run"
        )
        super().__init__(f"stopped after {calls} judge calls (max_calls={cap}){advice}")

    def after(self, calls: int, saved: int, cap: int | None) -> _Stopped:
        """Restate this stop after an earlier run of ``calls`` calls and ``saved`` verdicts."""
        return _Stopped(self.calls + calls, cap, self.saved + saved, cached=self.cached)


def _counter(judge: Judge) -> int | None:
    value = getattr(judge, "calls_made", None)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def plan_calls(
    judge: Judge,
    items: Sequence[Item],
    *,
    runs: int = 1,
    cache: VerdictCache | None | Literal["default"] = "default",
) -> tuple[int, int]:
    """Return ``(total, cached)``: how many verdicts a run needs and how many are cached.

    Nothing is called; this only looks the keys up, exactly as :func:`run_judge` would. A
    cache that cannot be opened or read counts as empty.

    Examples
    --------
    >>> from judge_checker import Item
    >>> from judge_checker.judges import CallableJudge
    >>> judge = CallableJudge(lambda item: 1, id="demo", cache_key="v1")
    >>> plan_calls(judge, [Item(id="a", output="x")], runs=3, cache=None)
    (3, 0)
    """
    total = len(items) * runs
    owned = None
    store: VerdictCache | None
    if cache == "default":
        try:
            store = owned = VerdictCache()
        except InputError:
            return total, 0
    else:
        store = cache
    cached = 0
    try:
        if store is not None and getattr(judge, "fingerprint", None) is not None:
            for item in items:
                for sample_index in range(runs):
                    key = make_key(judge, item, sample_index)
                    try:
                        hit = store.get(key) if key is not None else None
                    except InputError:
                        return total, 0
                    cached += hit is not None
    finally:
        if owned is not None:
            owned.close()
    return total, cached


def _with_resume_advice(error: JudgeError, store: VerdictCache | None) -> JudgeError:
    if store is None:
        return error
    return JudgeError(
        f"{error}; verdicts finished so far are saved in the cache, so running again "
        "continues from here"
    )


def save_verdicts(verdicts: Sequence[Verdict], path: str | os.PathLike[str]) -> None:
    """Write verdicts as JSONL that :func:`~judge_checker.load_verdicts` reads back.

    Columns: ``id``, ``judge_label``, ``sample_index``, ``judge_id`` and, when set, ``raw``.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "verdicts.jsonl"
    >>> save_verdicts([Verdict(item_id="a", label=1, judge_id="j")], path)
    >>> path.read_text().strip()
    '{"id": "a", "judge_label": 1, "sample_index": 0, "judge_id": "j"}'
    """
    lines = []
    for v in verdicts:
        row: dict[str, Any] = {
            "id": v.item_id,
            "judge_label": v.label,
            "sample_index": v.sample_index,
            "judge_id": v.judge_id,
        }
        if v.raw is not None:
            row["raw"] = v.raw
        lines.append(json.dumps(row))
    Path(path).write_text("".join(line + "\n" for line in lines), encoding="utf-8")
