"""An on-disk cache of judge verdicts (standard-library SQLite)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from types import TracebackType
from typing import Any

from pydantic import ValidationError

from judge_checker.errors import InputError
from judge_checker.judges.base import Judge
from judge_checker.models import Item, Verdict

__all__ = ["VerdictCache", "default_cache_dir", "make_key"]

_KEY_VERSION = 1


def default_cache_dir() -> Path:
    """Return the folder the verdict cache lives in.

    ``JUDGE_CHECKER_CACHE_DIR`` wins. Otherwise ``~/Library/Caches/judge-checker`` on macOS,
    ``%LOCALAPPDATA%/judge-checker/Cache`` on Windows, and ``$XDG_CACHE_HOME/judge-checker``
    (or ``~/.cache/judge-checker``) elsewhere.

    Examples
    --------
    >>> default_cache_dir().name in ("judge-checker", "Cache")
    True
    """
    override = os.environ.get("JUDGE_CHECKER_CACHE_DIR")
    if override:
        return Path(override)
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "judge-checker"
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "judge-checker" / "Cache"
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "judge-checker"


def _canonical(value: Any, what: str) -> str:
    def reject(obj: object) -> str:
        raise TypeError(f"{type(obj).__name__} is not JSON-serialisable")

    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), default=reject)
    except TypeError as error:
        raise InputError(
            f"{what} must be JSON-friendly (numbers, text, lists, dicts) to build a cache key: "
            f"{error}"
        ) from error


def make_key(judge: Judge, item: Item, sample_index: int) -> str | None:
    """Return the cache key for one judge call, or ``None`` if the judge cannot be cached.

    The key is a SHA-256 of the judge's id, fingerprint and ``params``, the whole item and the
    run number, so changing any of them is a cache miss. A judge whose ``fingerprint`` is
    ``None`` has no key.

    Raises
    ------
    InputError
        If ``params`` or the item's ``metadata`` cannot be written as JSON.

    Examples
    --------
    >>> from judge_checker.judges import CallableJudge
    >>> judge = CallableJudge(lambda item: 1, id="j", cache_key="v1")
    >>> key = make_key(judge, Item(id="a", output="x"), 0)
    >>> len(key or "")
    64
    """
    fingerprint = getattr(judge, "fingerprint", None)
    if fingerprint is None:
        return None
    params = _canonical(dict(getattr(judge, "params", None) or {}), "the judge's params")
    try:
        item_data = item.model_dump(mode="json")
    except Exception as error:
        raise InputError(
            f"item {item.id!r} cannot be written as JSON ({error}); make its metadata "
            "JSON-friendly to build a cache key"
        ) from error
    material = _canonical(
        {
            "version": _KEY_VERSION,
            "judge": judge.id,
            "kind": getattr(judge, "kind", "binary"),
            "fingerprint": fingerprint,
            "params": params,
            "item": item_data,
            "sample_index": sample_index,
        },
        "the cache key",
    )
    return hashlib.sha256(material.encode()).hexdigest()


class VerdictCache:
    """A SQLite file of judge verdicts keyed by :func:`make_key`.

    Every put is committed straight away (the file uses write-ahead logging), so a crash loses
    nothing and several processes can share one file. Any SQLite failure while reading or
    writing is raised as :class:`InputError`.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> with VerdictCache(pathlib.Path(tempfile.mkdtemp()) / "c.sqlite") as cache:
    ...     cache.put("k", Verdict(item_id="a", label=1, judge_id="j"))
    ...     cache.get("k").label
    1
    """

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        """Open (or create) the cache file; ``None`` uses the default folder."""
        self.path = Path(path) if path is not None else default_cache_dir() / "verdicts.sqlite"
        self._conn: sqlite3.Connection | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self.path, timeout=10)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            exists = self._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='verdicts'"
            ).fetchone()
            if exists is None:
                self._conn.execute(
                    "CREATE TABLE IF NOT EXISTS verdicts ("
                    "key TEXT PRIMARY KEY, verdict TEXT NOT NULL, created REAL NOT NULL)"
                )
                self._conn.commit()
        except (sqlite3.Error, OSError) as error:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
            raise InputError(
                f"cannot use the verdict cache at {self.path}: {error}; delete it, choose "
                "another folder with JUDGE_CHECKER_CACHE_DIR, or pass cache=None to run "
                "without a cache"
            ) from error

    def _failure(self, error: Exception) -> InputError:
        return InputError(
            f"the verdict cache at {self.path} failed: {error}; delete it, choose another "
            "folder with JUDGE_CHECKER_CACHE_DIR, or pass cache=None to run without a cache"
        )

    def _connection(self) -> sqlite3.Connection:
        if self._conn is None:
            raise InputError(f"the verdict cache at {self.path} is closed")
        return self._conn

    def get(self, key: str) -> Verdict | None:
        """Return the verdict stored under ``key``, or ``None``.

        Examples
        --------
        >>> import tempfile, pathlib
        >>> cache = VerdictCache(pathlib.Path(tempfile.mkdtemp()) / "c.sqlite")
        >>> cache.get("nothing here") is None
        True
        >>> cache.close()
        """
        try:
            row = (
                self._connection()
                .execute("SELECT verdict FROM verdicts WHERE key = ?", (key,))
                .fetchone()
            )
        except sqlite3.Error as error:
            raise self._failure(error) from error
        if row is None:
            return None
        try:
            return Verdict.model_validate_json(row[0])
        except ValidationError:
            return None  # an unreadable entry is a miss; the next put replaces it

    def put(self, key: str, verdict: Verdict) -> None:
        """Store ``verdict`` under ``key``, replacing any earlier entry.

        Examples
        --------
        >>> import tempfile, pathlib
        >>> cache = VerdictCache(pathlib.Path(tempfile.mkdtemp()) / "c.sqlite")
        >>> cache.put("k", Verdict(item_id="a", label=0, judge_id="j"))
        >>> cache.get("k").label
        0
        >>> cache.close()
        """
        conn = self._connection()
        try:
            conn.execute(
                "INSERT OR REPLACE INTO verdicts (key, verdict, created) VALUES (?, ?, ?)",
                (key, verdict.model_dump_json(), time.time()),
            )
            conn.commit()
        except sqlite3.Error as error:
            raise self._failure(error) from error

    def flush(self) -> None:
        """Write pending entries to disk now.

        Examples
        --------
        >>> import tempfile, pathlib
        >>> cache = VerdictCache(pathlib.Path(tempfile.mkdtemp()) / "c.sqlite")
        >>> cache.put("k", Verdict(item_id="a", label=1, judge_id="j"))
        >>> cache.flush()
        >>> cache.close()
        """
        if self._conn is not None:
            try:
                self._conn.commit()
            except sqlite3.Error as error:
                raise self._failure(error) from error

    def close(self) -> None:
        """Write pending entries and close the file (safe to call twice).

        Examples
        --------
        >>> import tempfile, pathlib
        >>> cache = VerdictCache(pathlib.Path(tempfile.mkdtemp()) / "c.sqlite")
        >>> cache.close()
        >>> cache.close()
        """
        if self._conn is not None:
            conn, self._conn = self._conn, None
            with contextlib.suppress(sqlite3.Error):
                conn.commit()  # nothing is pending: every put already committed
            conn.close()

    def __len__(self) -> int:
        """Return the number of stored verdicts."""
        try:
            row = self._connection().execute("SELECT COUNT(*) FROM verdicts").fetchone()
        except sqlite3.Error as error:
            raise self._failure(error) from error
        return int(row[0])

    def __enter__(self) -> VerdictCache:
        """Return the cache for use in a ``with`` block."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the cache."""
        self.close()
