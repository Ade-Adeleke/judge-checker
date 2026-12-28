import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np

from judge_checker import align_verdicts, load_labels, load_verdicts

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("make_example", EXAMPLES / "make_example.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generate_is_deterministic() -> None:
    gen = load_script().generate
    assert gen(n=50, seed=3) == gen(n=50, seed=3)
    assert gen(n=50, seed=3) != gen(n=50, seed=4)


def test_generate_rates_are_close() -> None:
    labels, verdicts = load_script().generate(n=20000, seed=1)
    human = np.array([r["human_label"] for r in labels], dtype=object)
    judge = np.array([v["judge_label"] for v in verdicts], dtype=object)
    labelled = human != None  # noqa: E711
    h_pass, h_fail = labelled & (human == "pass"), labelled & (human == "fail")
    assert abs((judge[h_pass] == "pass").mean() - 0.9) < 0.02
    assert abs((judge[h_fail] == "fail").mean() - 0.8) < 0.02
    assert abs(h_pass.sum() / labelled.sum() - 0.6) < 0.02


def test_committed_example_loads_end_to_end() -> None:
    labels = load_labels(EXAMPLES / "labels.jsonl")
    verdicts = load_verdicts(EXAMPLES / "verdicts.jsonl")
    judge = align_verdicts(labels, verdicts)
    assert judge.shape == (200,)
    assert set(np.unique(judge)) <= {0.0, 1.0}
    assert np.isnan(labels.matrix).any()


def test_committed_example_matches_generator() -> None:
    labels, verdicts = load_script().generate()
    for name, rows in (("labels.jsonl", labels), ("verdicts.jsonl", verdicts)):
        lines = (EXAMPLES / name).read_text().splitlines()
        assert [json.loads(line) for line in lines] == rows


def test_generate_ordinal_is_deterministic() -> None:
    gen = load_script().generate_ordinal
    assert gen(n=60, seed=3) == gen(n=60, seed=3)
    assert gen(n=60, seed=3) != gen(n=60, seed=4)


def test_generate_ordinal_scores_stay_on_scale() -> None:
    labels, verdicts = load_script().generate_ordinal(n=2000, seed=1, levels=5)
    scores = {r["human_label"] for r in labels} - {None}
    assert scores <= {1, 2, 3, 4, 5} and len(scores) == 5
    assert {v["judge_label"] for v in verdicts} <= {1, 2, 3, 4, 5}


def test_generate_ordinal_judge_is_close_to_human() -> None:
    labels, verdicts = load_script().generate_ordinal(n=20000, seed=2)
    pairs = [
        (a["human_label"], b["judge_label"])
        for a, b in zip(labels, verdicts, strict=True)
        if a["human_label"]
    ]
    assert sum(abs(h - j) for h, j in pairs) / len(pairs) < 0.6


def test_committed_ordinal_example_matches_generator() -> None:
    labels, verdicts = load_script().generate_ordinal()
    for name, rows in (("ordinal_labels.jsonl", labels), ("ordinal_verdicts.jsonl", verdicts)):
        lines = (EXAMPLES / name).read_text().splitlines()
        assert [json.loads(line) for line in lines] == rows


def test_multi_example_is_reproducible_and_messy(tmp_path: Path) -> None:
    script = load_script()
    assert script.main(["--kind", "multi", "--out", str(tmp_path)]) == 0
    for name in ("multi_labels.jsonl", "multi_verdicts.jsonl"):
        assert (tmp_path / name).read_bytes() == (EXAMPLES / name).read_bytes()
    rows = [json.loads(line) for line in (EXAMPLES / "multi_labels.jsonl").read_text().splitlines()]
    cols = ["human_label_ann1", "human_label_ann2", "human_label_ann3"]
    assert all(c in rows[0] for c in cols)
    assert any(r[c] is None for r in rows for c in cols)  # missing labels
    assert any(len({r[c] for c in cols if r[c] is not None}) > 1 for r in rows)  # disagreement


def test_multi_example_builds_a_three_annotator_card() -> None:
    from judge_checker import validate

    card = validate(EXAMPLES / "multi_labels.jsonl", EXAMPLES / "multi_verdicts.jsonl")
    assert card.human_agreement is not None
    assert card.human_agreement.annotators == ["ann1", "ann2", "ann3"]


def test_pairwise_example_reproducible(tmp_path: Path) -> None:
    script = load_script()
    assert script.main(["--kind", "pairwise", "--out", str(tmp_path)]) == 0
    for name in ("pairwise_labels.jsonl", "pairwise_verdicts.jsonl"):
        assert (tmp_path / name).read_bytes() == (EXAMPLES / name).read_bytes()
    rows = [
        json.loads(line) for line in (EXAMPLES / "pairwise_labels.jsonl").read_text().splitlines()
    ]
    assert all("output_b" in r for r in rows)
    assert any(r["human_label"] is None for r in rows)
    assert {r["human_label"] for r in rows} >= {"A", "B", "tie"}


def test_other_examples_unchanged(tmp_path: Path) -> None:
    script = load_script()
    for kind, prefix in (("binary", ""), ("ordinal", "ordinal_"), ("multi", "multi_")):
        assert script.main(["--kind", kind, "--out", str(tmp_path)]) == 0
        for stem in ("labels", "verdicts"):
            name = f"{prefix}{stem}.jsonl"
            assert (tmp_path / name).read_bytes() == (EXAMPLES / name).read_bytes()


def test_corrected_example_is_deterministic_and_close() -> None:
    gen = load_script().generate_corrected
    assert gen(n_cal=50, n_test=80, seed=3) == gen(n_cal=50, n_test=80, seed=3)
    assert gen(n_cal=50, n_test=80, seed=3) != gen(n_cal=50, n_test=80, seed=4)
    labels, verdicts, test = gen(n_cal=20000, n_test=20000, seed=1)
    human = np.array([r["human_label"] == "pass" for r in labels])
    judge = np.array([v["judge_label"] == "pass" for v in verdicts])
    assert abs(judge[human].mean() - 0.9) < 0.02
    assert abs((~judge[~human]).mean() - 0.8) < 0.02
    assert abs(np.mean([t["judge_label"] == "pass" for t in test]) - 0.48) < 0.01
    assert {t["id"] for t in test}.isdisjoint({r["id"] for r in labels})
    assert set(test[0]) == {"id", "judge_label"}


def test_generated_examples_use_lf_line_endings(tmp_path: Path) -> None:
    script = load_script()
    assert script.main(["--kind", "binary", "--out", str(tmp_path)]) == 0
    for name in ("labels.jsonl", "verdicts.jsonl"):
        assert b"\r\n" not in (tmp_path / name).read_bytes()


def test_corrected_files_match_the_generator(tmp_path: Path) -> None:
    script = load_script()
    assert script.main(["--kind", "corrected", "--out", str(tmp_path)]) == 0
    for name in ("labels", "verdicts", "test_verdicts"):
        file = f"corrected_{name}.jsonl"
        assert (tmp_path / file).read_bytes() == (EXAMPLES / file).read_bytes()
