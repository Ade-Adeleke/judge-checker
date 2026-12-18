"""load_judge: the judge.yaml format."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from judge_checker import InputError, Item, LLMJudge, load_judge

MINIMAL = "id: helpful\nmodel: gpt-x\nprompt: 'Is {{output}} right? pass or fail'\n"


def write(tmp_path: Path, text: str, name: str = "judge.yaml") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_minimal_yaml_loads(tmp_path: Path) -> None:
    judge = load_judge(write(tmp_path, MINIMAL))
    assert isinstance(judge, LLMJudge)
    assert (judge.id, judge.model, judge.kind) == ("helpful", "gpt-x", "binary")
    assert (judge.temperature, judge.max_tokens, judge.seed) == (0.0, 64, None)


def test_all_fields_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JC_KEY", "x")
    text = """
id: scorer
model: m
kind: ordinal
levels: [1, 5]
prompt: |
  Rate {{output}} from 1 to 5.
temperature: 0.5
seed: 7
max_tokens: 10
timeout: 30
num_retries: 1
api_key_env: JC_KEY
parse: 'SCORE:\\s*(\\d+)'
"""
    judge = load_judge(write(tmp_path, text))
    assert judge.levels == (1, 5)
    assert (judge.temperature, judge.seed, judge.max_tokens) == (0.5, 7, 10)
    assert (judge.timeout, judge.num_retries, judge.api_key_env) == (30.0, 1, "JC_KEY")
    assert judge.parse == r"SCORE:\s*(\d+)"


def test_nominal_labels(tmp_path: Path) -> None:
    text = "id: n\nmodel: m\nkind: nominal\nlabels: [cat, dog]\nprompt: '{{output}}'\n"
    assert load_judge(write(tmp_path, text)).labels == ["cat", "dog"]


def test_prompt_file_is_relative_to_the_yaml(tmp_path: Path) -> None:
    sub = tmp_path / "cfg"
    sub.mkdir()
    (sub / "p.txt").write_text("Judge {{output}}", encoding="utf-8")
    judge = load_judge(write(sub, "id: a\nmodel: m\nprompt_file: p.txt\n"))
    assert judge.prompt == "Judge {{output}}"


def test_prompt_and_prompt_file_together_or_neither(tmp_path: Path) -> None:
    (tmp_path / "p.txt").write_text("{{output}}", encoding="utf-8")
    with pytest.raises(InputError, match="prompt_file"):
        load_judge(write(tmp_path, MINIMAL + "prompt_file: p.txt\n"))
    with pytest.raises(InputError, match="prompt"):
        load_judge(write(tmp_path, "id: a\nmodel: m\n"))


def test_missing_prompt_file(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="nope.txt"):
        load_judge(write(tmp_path, "id: a\nmodel: m\nprompt_file: nope.txt\n"))


def test_unknown_key_lists_valid_keys(tmp_path: Path) -> None:
    with pytest.raises(InputError, match=r"temprature.*valid keys"):
        load_judge(write(tmp_path, MINIMAL + "temprature: 0\n"))


@pytest.mark.parametrize("key", ["id", "model"])
def test_missing_id_or_model_names_the_key(tmp_path: Path, key: str) -> None:
    text = "\n".join(line for line in MINIMAL.splitlines() if not line.startswith(key))
    with pytest.raises(InputError, match=key):
        load_judge(write(tmp_path, text))


@pytest.mark.parametrize(
    ("extra", "key"),
    [
        ("temperature: hot", "temperature"),
        ("max_tokens: 2.5", "max_tokens"),
        ("seed: true", "seed"),
        ("kind: weird", "kind"),
        ("id: 5", "id"),
    ],
)
def test_bad_types(tmp_path: Path, extra: str, key: str) -> None:
    lines = [line for line in MINIMAL.splitlines() if not line.startswith(key + ":")]
    with pytest.raises(InputError, match=key):
        load_judge(write(tmp_path, "\n".join([*lines, extra]) + "\n"))


@pytest.mark.parametrize("levels", ["[5, 1]", "[1]", "[1, x]", "3"])
def test_bad_levels(tmp_path: Path, levels: str) -> None:
    text = MINIMAL + f"kind: ordinal\nlevels: {levels}\n"
    with pytest.raises(InputError, match="levels"):
        load_judge(write(tmp_path, text))


def test_ordinal_requires_levels_and_nominal_requires_labels(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="levels"):
        load_judge(write(tmp_path, MINIMAL + "kind: ordinal\n"))
    with pytest.raises(InputError, match="labels"):
        load_judge(write(tmp_path, MINIMAL + "kind: nominal\n"))


def test_yaml_syntax_error_reports_line(tmp_path: Path) -> None:
    with pytest.raises(InputError, match=r"judge\.yaml.*line 2"):
        load_judge(write(tmp_path, "id: a\nmodel: m: x\nprompt: x\n"))


def test_not_a_mapping(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="mapping"):
        load_judge(write(tmp_path, "- a\n- b\n"))


def test_missing_file_message(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="missing.yaml"):
        load_judge(tmp_path / "missing.yaml")


def test_missing_pyyaml_is_clear(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = write(tmp_path, MINIMAL)
    monkeypatch.setitem(sys.modules, "yaml", None)
    with pytest.raises(InputError, match=r"judge-checker\[llm\]"):
        load_judge(path)


def test_completion_argument_is_passed_through(tmp_path: Path) -> None:
    def fake(**kwargs: Any) -> Any:
        return {"choices": [{"message": {"content": "fail"}}]}

    judge = load_judge(write(tmp_path, MINIMAL), completion=fake)
    assert judge(Item(id="a", output="x")).label == 0


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        ("max_tokens: 0", "max_tokens must be 1 or more"),
        ("temperature: -1", "temperature must be 0 or more"),
        ("timeout: 0", "timeout must be more than 0"),
        ("levels: [1, 5]", "levels only applies to ordinal"),
        ("labels: [a, b]", "labels only applies to nominal"),
        ("kind: nominal\nlabels: [Cat, cat]", "differ only in case"),
        ("kind: pairwise", r"\{\{output_b\}\}"),
    ],
)
def test_invalid_values_name_the_file(tmp_path: Path, extra: str, match: str) -> None:
    # Issue #17.
    with pytest.raises(InputError, match=r"judge\.yaml: .*" + match):
        load_judge(write(tmp_path, MINIMAL + extra + "\n"))


def test_duplicate_key_is_refused_with_its_line(tmp_path: Path) -> None:
    # Issue #17: PyYAML keeps the last of two equal keys; we refuse them.
    text = "id: a\nmodel: first\nmodel: second\nprompt: '{{output}}'\n"
    with pytest.raises(InputError, match=r"judge\.yaml line 3: duplicate key 'model'"):
        load_judge(write(tmp_path, text))


def test_example_judge_yaml_loads_and_runs() -> None:
    # Issue #20: the example in examples/ stays a working judge file.
    example = Path(__file__).resolve().parent.parent / "examples" / "judge.yaml"

    def fake(**kwargs: Any) -> Any:
        assert "{{" not in kwargs["messages"][0]["content"]
        return {"choices": [{"message": {"content": "Verdict: pass"}}]}

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
        judge = load_judge(example, completion=fake)
    assert judge.kind == "binary" and judge.api_key_env == "OPENAI_API_KEY"
    assert judge(Item(id="a", input="2+2?", output="4")).label == 1
