"""The ``Judge`` protocol and ``CallableJudge``, which wraps any user function."""

from __future__ import annotations

import hashlib
import inspect
import textwrap
from collections.abc import Callable, Mapping
from typing import Any, Protocol, runtime_checkable

from judge_checker.errors import InputError, JudgeError
from judge_checker.io import parse_label
from judge_checker.models import Item, Verdict

__all__ = ["CallableJudge", "Judge"]

_KINDS = ("binary", "ordinal", "nominal", "pairwise")


@runtime_checkable
class Judge(Protocol):
    """Anything that returns a :class:`~judge_checker.Verdict` for an item.

    A judge has an ``id`` and is called with an item and a ``sample_index`` (the run number).
    It may also have ``params`` (a mapping such as temperature and seed, recorded with the run
    and part of the cache key) and ``fingerprint`` (text that changes when the judge's
    behaviour changes; ``None`` means it cannot be told, so its verdicts are not cached).

    Examples
    --------
    >>> isinstance(CallableJudge(lambda item: "pass", id="j"), Judge)
    True
    """

    id: str

    def __call__(self, item: Item, *, sample_index: int = 0) -> Verdict:
        """Return the verdict for ``item`` on run ``sample_index``."""
        ...


def _code_material(code: Any) -> str:
    """Describe a code object without memory addresses, descending into nested code."""
    consts = [_code_material(c) if hasattr(c, "co_code") else repr(c) for c in code.co_consts]
    return repr((code.co_code, consts, code.co_names))


def _fingerprint(fn: Callable[..., object], cache_key: str | None) -> str | None:
    """Return what the cache should add to its key so editing ``fn`` invalidates entries."""
    if cache_key is not None:
        return cache_key
    try:
        source = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError):
        code = getattr(fn, "__code__", None)
        if code is None:
            return None
        defaults = repr(getattr(fn, "__defaults__", None))
        material = _code_material(code) + defaults
    else:
        material = source
    name = getattr(fn, "__qualname__", "")
    return hashlib.sha256(f"{name}\n{material}".encode()).hexdigest()


class CallableJudge:
    """Wrap any function as a judge.

    ``fn(item)`` returns a label (``int``, ``float``, ``str`` or ``bool``) or a
    :class:`~judge_checker.Verdict`. If ``fn`` has a ``sample_index`` parameter (or
    ``**kwargs``) it is passed the run number, so a stochastic function can seed itself per
    run. Labels are normalised for ``kind`` with the rules of ``load_verdicts``.

    The disk cache keys each call on the judge's ``id``, ``params``, the item, the run number
    and the function's *source code*, so editing the function invalidates its cached verdicts.
    It cannot see state the function reads from elsewhere (a closure variable, a file, a
    model behind an API): put what matters in ``params``, or bump ``cache_key``. A callable
    with no inspectable source (a callable object, a builtin) is not cached unless you give a
    ``cache_key``.

    Examples
    --------
    >>> judge = CallableJudge(lambda item: "pass" if "ok" in item.output else "fail", id="demo")
    >>> judge(Item(id="a", output="ok")).label
    1
    """

    def __init__(
        self,
        fn: Callable[..., object],
        id: str,
        *,
        params: Mapping[str, Any] | None = None,
        kind: str = "binary",
        cache_key: str | None = None,
    ) -> None:
        """Wrap ``fn`` as a judge named ``id``."""
        self._fn = fn
        self.id = id
        self.params: dict[str, Any] = dict(params or {})
        self.kind = kind
        self.fingerprint = _fingerprint(fn, cache_key)
        try:
            parameters = inspect.signature(fn).parameters.values()
        except (TypeError, ValueError):
            parameters = ()  # type: ignore[assignment]
        self._pass_sample_index = any(
            p.name == "sample_index" or p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters
        )
        if kind not in _KINDS:
            raise InputError(f"unknown label kind {kind!r}; use one of {', '.join(_KINDS)}")

    def __call__(self, item: Item, *, sample_index: int = 0) -> Verdict:
        """Return the verdict for ``item`` on run ``sample_index``."""
        try:
            result = (
                self._fn(item, sample_index=sample_index)
                if self._pass_sample_index
                else self._fn(item)
            )
        except JudgeError:
            raise
        except Exception as error:
            raise JudgeError(
                f"judge {self.id!r} failed on item {item.id!r} (sample {sample_index}): {error}"
            ) from error
        raw = None
        label = result
        if isinstance(result, Verdict):
            label, raw = result.label, result.raw
        try:
            parsed = parse_label(
                self.kind,
                label,
                where=f"judge {self.id!r}, item {item.id!r} (sample {sample_index})",
            )
        except InputError as error:
            raise JudgeError(str(error)) from error
        return Verdict(
            item_id=item.id, label=parsed, raw=raw, sample_index=sample_index, judge_id=self.id
        )
