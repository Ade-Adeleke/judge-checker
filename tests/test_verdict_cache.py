import sys
from pathlib import Path

import pytest

from judge_checker import InputError
from judge_checker.judges import CallableJudge
from judge_checker.judges.cache import VerdictCache, default_cache_dir, make_key
from judge_checker.models import Item, Verdict


def fn(item: Item) -> int:
    return 1


def make_judge(**kwargs: object) -> CallableJudge:
    options: dict[str, object] = {"id": "j", "params": {"temperature": 0}, "cache_key": "v1"}
    options.update(kwargs)
    return CallableJudge(fn, **options)  # type: ignore[arg-type]


BASE_ITEM = Item(id="a", input="q", output="o", output_b="b", reference="r", metadata={"k": 1})


def test_default_cache_dir_honours_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("JUDGE_CHECKER_CACHE_DIR", str(tmp_path / "x"))
    assert default_cache_dir() == tmp_path / "x"
    monkeypatch.delenv("JUDGE_CHECKER_CACHE_DIR")
    folder = default_cache_dir()
    assert folder.name == "judge-checker" or folder.parent.name == "judge-checker"
    if sys.platform != "win32":
        assert Path.home() in folder.parents


def test_key_depends_on_everything_that_can_change_a_verdict() -> None:
    base = make_key(make_judge(), BASE_ITEM, 0)
    assert base is not None
    assert make_key(make_judge(), BASE_ITEM.model_copy(), 0) == base
    reordered = BASE_ITEM.model_copy(update={"metadata": {"k": 1}})
    assert make_key(make_judge(), reordered, 0) == base
    changed = {
        "id": make_key(make_judge(id="other"), BASE_ITEM, 0),
        "params": make_key(make_judge(params={"temperature": 1}), BASE_ITEM, 0),
        "fingerprint": make_key(make_judge(cache_key="v2"), BASE_ITEM, 0),
        "sample": make_key(make_judge(), BASE_ITEM, 1),
    }
    for field, value in {
        "id": "b",
        "input": "q2",
        "output": "o2",
        "output_b": "b2",
        "reference": "r2",
        "metadata": {"k": 2},
    }.items():
        changed[f"item.{field}"] = make_key(
            make_judge(), BASE_ITEM.model_copy(update={field: value}), 0
        )
    assert all(key is not None and key != base for key in changed.values()), changed
    assert len(set(changed.values())) == len(changed)
    two_orders = Item(id="a", output="o", metadata={"x": 1, "y": 2})
    swapped = Item(id="a", output="o", metadata={"y": 2, "x": 1})
    assert make_key(make_judge(), two_orders, 0) == make_key(make_judge(), swapped, 0)


def test_key_is_none_for_an_unfingerprintable_judge() -> None:
    class Callish:
        def __call__(self, item: Item) -> int:
            return 1

    assert make_key(CallableJudge(Callish(), "j"), BASE_ITEM, 0) is None


def test_non_json_params_are_an_input_error() -> None:
    with pytest.raises(InputError, match="params"):
        make_key(make_judge(params={"x": object()}), BASE_ITEM, 0)


def verdict(i: int = 0, **kwargs: object) -> Verdict:
    data: dict[str, object] = {"item_id": f"i{i}", "label": 1, "judge_id": "j"}
    data.update(kwargs)
    return Verdict(**data)  # type: ignore[arg-type]


def test_put_get_round_trip_and_len(tmp_path: Path) -> None:
    with VerdictCache(tmp_path / "c.sqlite") as cache:
        stored = verdict(raw="text", sample_index=2, label="pass")
        cache.put("k1", stored)
        assert cache.get("k1") == stored
        assert cache.get("missing") is None
        assert len(cache) == 1
        cache.put("k1", verdict(label=0))
        assert len(cache) == 1 and cache.get("k1") == verdict(label=0)


def test_entries_survive_reopening(tmp_path: Path) -> None:
    path = tmp_path / "c.sqlite"
    cache = VerdictCache(path)
    cache.put("k", verdict())
    cache.close()
    cache.close()  # closing twice is harmless
    with VerdictCache(path) as again:
        assert again.get("k") == verdict()
        assert again.path == path


def test_creates_parent_folders(tmp_path: Path) -> None:
    path = tmp_path / "a" / "b" / "c.sqlite"
    VerdictCache(path).close()
    assert path.is_file()


def test_crash_loses_at_most_the_last_batch(tmp_path: Path) -> None:
    path = tmp_path / "c.sqlite"
    first = VerdictCache(path)
    for i in range(1200):
        first.put(f"k{i}", verdict(i))
    second = VerdictCache(path)
    assert len(second) >= 1000
    second.close()
    first.close()
    with VerdictCache(path) as final:
        assert len(final) == 1200


def test_flush_makes_entries_visible(tmp_path: Path) -> None:
    path = tmp_path / "c.sqlite"
    first = VerdictCache(path)
    first.put("k", verdict())
    first.flush()
    with VerdictCache(path) as other:
        assert other.get("k") == verdict()
    first.close()


def test_unusable_paths_raise_a_clear_error(tmp_path: Path) -> None:
    corrupt = tmp_path / "bad.sqlite"
    corrupt.write_bytes(b"not sqlite" * 50)
    for path in (tmp_path, corrupt):
        with pytest.raises(InputError) as caught:
            VerdictCache(path)
        message = str(caught.value)
        assert str(path) in message and "cache=None" in message
