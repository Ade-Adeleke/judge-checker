"""End-to-end timing at 100k items (file loading included).

Times are CPU seconds (``time.process_time``), so a busy machine does not fail them, and the
bound is generous: it only catches order-of-magnitude slowdowns.
"""

import json
import time
from pathlib import Path

import numpy as np

from judge_checker import validate

N = 100_000
BUDGET_SECONDS = 30.0  # normal runs take 3-4 CPU seconds


def write_files(
    tmp_path: Path, human: np.ndarray, judge: np.ndarray, names: list[str] | None = None
) -> tuple[Path, Path]:
    """Write ``human`` (items x annotators) and ``judge`` (items) as JSONL; ``names`` map codes."""
    labels, verdicts = tmp_path / "labels.jsonl", tmp_path / "verdicts.jsonl"

    def text(code: int | float) -> str | int:
        return names[int(code)] if names else int(code)

    cols = [f"human_label_a{a}" for a in range(human.shape[1])] if human.shape[1] > 1 else None
    with labels.open("w") as f:
        for i in range(human.shape[0]):
            row: dict[str, object] = {"id": f"i{i}"}
            for a in range(human.shape[1]):
                row[cols[a] if cols else "human_label"] = text(human[i, a])
            f.write(json.dumps(row) + "\n")
    with verdicts.open("w") as f:
        for i in range(judge.shape[0]):
            f.write(json.dumps({"id": f"i{i}", "judge_label": text(judge[i])}) + "\n")
    return labels, verdicts


def test_binary_100k_with_bootstrap_is_seconds(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    truth = rng.random(N) < 0.6
    judge = np.where(rng.random(N) < 0.85, truth, ~truth)
    labels, verdicts = write_files(tmp_path, truth[:, None], judge, ["fail", "pass"])
    start = time.process_time()
    card = validate(labels, verdicts, bootstrap=1000)
    assert time.process_time() - start < BUDGET_SECONDS
    assert card.agreement.cohen_kappa.value > 0.5  # type: ignore[union-attr]


def test_ordinal_100k_is_seconds(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    truth = rng.integers(1, 6, size=N)
    judge = np.clip(truth + rng.integers(-1, 2, size=N), 1, 5)
    labels, verdicts = write_files(tmp_path, truth[:, None], judge)
    start = time.process_time()
    card = validate(labels, verdicts, scale="ordinal")
    assert time.process_time() - start < BUDGET_SECONDS
    assert card.agreement.weighted_kappa.value > 0.5  # type: ignore[union-attr]


def test_multi_annotator_100k_is_seconds(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    truth = rng.random(N) < 0.6
    human = np.where(rng.random((N, 3)) < 0.9, truth[:, None], ~truth[:, None])
    judge = np.where(rng.random(N) < 0.85, truth, ~truth)
    labels, verdicts = write_files(tmp_path, human, judge, ["fail", "pass"])
    start = time.process_time()
    card = validate(labels, verdicts)
    assert time.process_time() - start < BUDGET_SECONDS
    assert card.human_agreement is not None
    assert card.human_agreement.fleiss_kappa.value > 0.5


def test_consistency_on_100k_items() -> None:
    from judge_checker import Verdict, check_consistency

    rng = np.random.default_rng(4)
    base = rng.random(N) < 0.6
    runs = np.where(rng.random((N, 5)) < 0.9, base[:, None], ~base[:, None])
    verdicts = [
        Verdict(item_id=f"i{i}", label=int(runs[i, s]), sample_index=s, judge_id="j")
        for i in range(N)
        for s in range(5)
    ]
    start = time.process_time()
    result = check_consistency(verdicts, bootstrap=1000)
    assert time.process_time() - start < BUDGET_SECONDS
    assert result.n_items == N
    assert result.fleiss_kappa.value > 0.5


def test_run_judge_warm_cache(tmp_path: Path) -> None:
    from judge_checker import CallableJudge, Item, VerdictCache, run_judge

    items = [Item(id=f"i{n}", output=str(n)) for n in range(5_000)]
    judge = CallableJudge(lambda item: int(item.output) % 2, id="parity", cache_key="v1")
    with VerdictCache(tmp_path / "cache.sqlite") as cache:
        run_judge(judge, items, runs=3, cache=cache)
        start = time.process_time()
        again = run_judge(judge, items, runs=3, cache=cache)
        assert time.process_time() - start < BUDGET_SECONDS
    assert again.n_cached == 15_000
    assert again.n_calls == 0


def test_parse_reply_on_100k_replies() -> None:
    from judge_checker.judges.parsing import parse_reply

    replies = [
        f"Reasoning about item {n}.\nVerdict: {'pass' if n % 3 else 'fail'}" for n in range(N)
    ]
    start = time.process_time()
    labels = [parse_reply(r, kind="binary") for r in replies]
    assert time.process_time() - start < BUDGET_SECONDS
    assert sum(labels) == sum(1 for n in range(N) if n % 3)
