"""LLMJudge with a fake completion function: no network, no key."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from judge_checker import InputError, Item, JudgeError, VerdictCache, run_judge
from judge_checker.judges import llm
from judge_checker.judges.llm import LLMJudge, placeholders, render_prompt

PROMPT = "Q: {{input}}\nA: {{output}}\nReply pass or fail."


class FakeCompletion:
    """Records each call's arguments and answers from a script (the last answer repeats)."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies) or ["pass"]
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        reply = self.replies[min(len(self.calls), len(self.replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            return {"choices": [{"message": {"content": reply}}]}
        return reply


def make(fake: FakeCompletion | None = None, **kwargs: Any) -> LLMJudge:
    options: dict[str, Any] = {"id": "j", "model": "fake-model", "prompt": PROMPT}
    options.update(kwargs)
    return LLMJudge(completion=fake or FakeCompletion(), **options)


ITEM = Item(id="a", input="2+2?", output="4")


def test_prompt_rendering() -> None:
    template = 'Q: {{input}} A: {{ output }} ref {{reference}} json {"k": {"v": 1}} {single}'
    item = Item(id="a", input="q", output="o", reference="r")
    assert render_prompt(template, item) == 'Q: q A: o ref r json {"k": {"v": 1}} {single}'
    assert placeholders(template) == {"input", "output", "reference"}


def test_unknown_placeholder_fails_at_construction() -> None:
    with pytest.raises(InputError, match=r"\{\{nope\}\}"):
        make(prompt="{{nope}} {{output}}")


def test_output_b_needs_pairwise() -> None:
    with pytest.raises(InputError, match="pairwise"):
        make(prompt="{{output}} vs {{output_b}}")
    assert make(prompt="{{output}} vs {{output_b}}", kind="pairwise").kind == "pairwise"


def test_item_missing_a_field_is_a_judge_error() -> None:
    with pytest.raises(JudgeError, match="'b'.*input"):
        make()(Item(id="b", output="x"))


def test_call_passes_parameters() -> None:
    fake = FakeCompletion()
    judge = make(fake, temperature=0.7, seed=7, max_tokens=10, timeout=5.0, num_retries=1)
    judge(ITEM, sample_index=2)
    call = fake.calls[0]
    assert call["model"] == "fake-model"
    assert (call["temperature"], call["seed"], call["max_tokens"]) == (0.7, 9, 10)
    assert (call["timeout"], call["num_retries"]) == (5.0, 1)
    assert call["messages"] == [{"role": "user", "content": "Q: 2+2?\nA: 4\nReply pass or fail."}]
    fake2 = FakeCompletion()
    make(fake2)(ITEM)
    assert "seed" not in fake2.calls[0]


def test_verdict_has_raw_and_label() -> None:
    v = make(FakeCompletion("Looks right.\npass"))(ITEM)
    assert (v.label, v.raw, v.judge_id, v.item_id) == (1, "Looks right.\npass", "j", "a")


def test_unparsable_reply_is_retried_once_then_fails() -> None:
    fake = FakeCompletion("hmm", "hmm")
    with pytest.raises(JudgeError, match="'a'.*hmm"):
        make(fake)(ITEM)
    assert len(fake.calls) == 2
    fake = FakeCompletion("hmm", "fail")
    assert make(fake)(ITEM).label == 0
    assert len(fake.calls) == 2


class _Obj:
    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)


@pytest.mark.parametrize(
    "response",
    [
        {"choices": [{"message": {"content": None}}]},
        {"choices": []},
        {"choices": [{"message": {"content": ""}}]},
        _Obj(choices=[_Obj(message=_Obj(content=None))]),
    ],
)
def test_empty_responses_are_judge_errors(response: Any) -> None:
    fake = FakeCompletion(response)
    with pytest.raises(JudgeError, match=r"'a' \(sample 0\)"):
        make(fake)(ITEM)
    assert len(fake.calls) == 2


def test_object_shaped_response() -> None:
    response = _Obj(choices=[_Obj(message=_Obj(content="fail"))])
    assert make(FakeCompletion(response))(ITEM).label == 0


def test_provider_error_is_wrapped_and_key_is_scrubbed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JC_TEST_KEY", "sk-secret-123")
    fake = FakeCompletion(RuntimeError("bad key sk-secret-123"))
    with pytest.raises(JudgeError) as info:
        make(fake, api_key_env="JC_TEST_KEY")(ITEM)
    assert "bad key" in str(info.value)
    assert "sk-secret-123" not in str(info.value)
    assert "sk-secret-123" not in repr(info.value.__cause__)


def test_unset_api_key_env_is_an_input_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JC_MISSING_KEY", raising=False)
    with pytest.raises(InputError, match="JC_MISSING_KEY"):
        make(api_key_env="JC_MISSING_KEY")


def test_fingerprint_changes_with_what_changes_the_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("K1", "x")
    base = make().fingerprint
    assert make(prompt=PROMPT + "!").fingerprint != base
    assert make(model="other").fingerprint != base
    assert make(parse=r"(\w+)$").fingerprint != base
    assert make(kind="ordinal", levels=(1, 5)).fingerprint != base
    assert make(timeout=1.0).fingerprint == base
    assert make(api_key_env="K1").fingerprint == base


def test_params_carry_temperature_seed_max_tokens() -> None:
    judge = make(temperature=0.3, seed=4, max_tokens=12)
    assert judge.params == {"model": "fake-model", "temperature": 0.3, "seed": 4, "max_tokens": 12}


def test_missing_litellm_is_a_clear_input_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "litellm", None)
    judge = LLMJudge(id="j", model="m", prompt=PROMPT)
    with pytest.raises(InputError, match=r"judge-checker\[llm\]"):
        judge(ITEM)


def test_default_completion_is_looked_up_at_call_time(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeCompletion("fail")
    monkeypatch.setattr(llm, "_default_completion", lambda: fake)
    assert LLMJudge(id="j", model="m", prompt=PROMPT)(ITEM).label == 0


def test_works_with_run_judge_and_cache(tmp_path: Path) -> None:
    fake = FakeCompletion("pass")
    judge = make(fake)
    items = [Item(id=str(n), input="q", output=str(n)) for n in range(4)]
    with VerdictCache(tmp_path / "c.sqlite") as cache:
        run_judge(judge, items, runs=2, cache=cache)
        assert len(fake.calls) == 8
        again = run_judge(judge, items, runs=2, cache=cache)
    assert len(fake.calls) == 8 and again.n_cached == 8


def _finished(content: str | None, reason: str | None) -> dict[str, Any]:
    return {"choices": [{"finish_reason": reason, "message": {"content": content}}]}


def _finished_obj(content: str | None, reason: str | None) -> _Obj:
    return _Obj(choices=[_Obj(finish_reason=reason, message=_Obj(content=content))])


CUT_OFF = "Let me check. A weak answer would fail"


@pytest.mark.parametrize(
    "response",
    [
        _finished(CUT_OFF, "length"),
        _finished("Verdict: pass. Because", "length"),
        _finished(None, "length"),
        _finished_obj(CUT_OFF, "length"),
        _finished_obj(None, "length"),
    ],
)
def test_cut_off_reply_is_retried_once_then_fails(response: Any) -> None:
    fake = FakeCompletion(response)
    with pytest.raises(JudgeError, match=r"'a'.*cut off at max_tokens=64; raise.*asked again"):
        make(fake)(ITEM)
    assert len(fake.calls) == 2


@pytest.mark.parametrize("finished", [_finished, _finished_obj])
def test_cut_off_reply_then_a_full_one_is_read(finished: Any) -> None:
    judge = make(FakeCompletion(finished(CUT_OFF, "length"), finished("pass", "stop")))
    assert judge(ITEM).label == 1
    assert judge.calls_made == 2


@pytest.mark.parametrize("finished", [_finished, _finished_obj])
@pytest.mark.parametrize("reason", ["stop", None])
def test_other_finish_reasons_are_read_as_before(finished: Any, reason: str | None) -> None:
    fake = FakeCompletion(finished("fail", reason))
    assert make(fake)(ITEM).label == 0
    assert len(fake.calls) == 1


def test_calls_made_counts_every_provider_call() -> None:
    judge = make(FakeCompletion("hmm", "pass"))
    judge(ITEM)
    assert judge.calls_made == 2


def test_key_like_environment_values_are_scrubbed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTHER_PROVIDER_API_KEY", "zz-provider-secret-9")
    fake = FakeCompletion(RuntimeError("denied zz-provider-secret-9"))
    with pytest.raises(JudgeError) as info:
        make(fake)(ITEM)
    assert "zz-provider-secret-9" not in str(info.value) and "denied" in str(info.value)


@pytest.mark.parametrize(
    ("response", "shape"),
    [
        (None, "None"),
        (b"oops", "bytes"),  # FakeCompletion wraps a str into a reply
        ({}, "no choices"),
        ({"error": "x", "id": "1"}, "keys: error, id"),
        ({"choices": "x"}, "choices is str"),
        ({"choices": [1]}, "no message"),
        ({"choices": [{"message": None}]}, "no message"),
        ({"choices": [{"message": {"content": ["a"]}}]}, "content is list"),
        (_Obj(choices=None), "no choices"),
    ],
)
def test_malformed_response_fails_at_once(response: Any, shape: str) -> None:
    # Issue #18: a response with the wrong shape is not an empty reply, and is not retried.
    fake = FakeCompletion(response)
    with pytest.raises(JudgeError) as caught:
        make(fake)(ITEM)
    message = str(caught.value)
    assert "choices[0].message.content" in message and shape in message
    assert "empty reply" not in message
    assert len(fake.calls) == 1


def test_malformed_response_message_never_shows_values() -> None:
    fake = FakeCompletion({"error": "secret-value-in-body"})
    with pytest.raises(JudgeError) as caught:
        make(fake)(ITEM)
    assert "secret-value-in-body" not in str(caught.value)


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"max_tokens": 0}, "max_tokens must be 1 or more"),
        ({"temperature": -1}, "temperature must be 0 or more"),
        ({"timeout": 0}, "timeout must be more than 0"),
        ({"timeout": -5}, "timeout must be more than 0"),
        ({"levels": (1, 5)}, "levels only applies to ordinal"),
        ({"labels": ["a", "b"]}, "labels only applies to nominal"),
        ({"kind": "nominal", "labels": ["Cat", "cat"]}, "differ only in case"),
        ({"kind": "nominal", "labels": ["cat", "cat"]}, "differ only in case"),
        ({"kind": "nominal", "labels": ["non-toxic", "non toxic"]}, "spaces or hyphens"),
        (
            {"kind": "nominal", "labels": ["partially correct", "partially  correct"]},
            "spaces or hyphens",
        ),
        ({"kind": "nominal", "labels": ["off-topic", "off\u2011topic"]}, "spaces or hyphens"),
        ({"kind": "pairwise"}, r"\{\{output_b\}\}"),
        ({"kind": "pairwise", "prompt": "B: {{output_b}}"}, r"\{\{output\}\}"),
    ],
)
def test_invalid_settings_are_refused(options: dict[str, Any], match: str) -> None:
    # Issue #17: values that used to be accepted or silently changed.
    with pytest.raises(InputError, match=match):
        make(**options)


def test_nominal_labels_with_leading_or_trailing_hyphens_are_accepted() -> None:
    judge = make(
        prompt="Grade {{output}}",
        kind="nominal",
        labels=["A", "A-", "B+", "B"],
    )
    assert judge.labels == ["A", "A-", "B+", "B"]
    signed = make(prompt="Score {{output}}", kind="nominal", labels=["-1", "0", "1"])
    assert signed.labels == ["-1", "0", "1"]


@pytest.mark.parametrize(
    ("options", "match"),
    [
        # A bare string used to become one label per character: 'c', 'a', 't'.
        ({"kind": "nominal", "labels": "cat"}, "labels must be a list of text labels"),
        ({"kind": "nominal", "labels": ["cat", 1]}, "labels must be a list of text labels"),
        ({"kind": "ordinal", "levels": (5, 1)}, "levels must be \\(min, max\\) whole numbers"),
        ({"kind": "ordinal", "levels": (1.5, 5)}, "levels must be \\(min, max\\) whole numbers"),
        ({"seed": "x"}, "seed must be a whole number of 0 or more"),
        ({"seed": -1}, "seed must be a whole number of 0 or more"),
        ({"max_tokens": 64.5}, "max_tokens must be a whole number"),
        ({"num_retries": -1}, "num_retries must be a whole number of 0 or more"),
        ({"temperature": float("inf")}, "temperature must be 0 or more"),
        ({"timeout": float("inf")}, "timeout must be more than 0 seconds"),
    ],
)
def test_settings_the_yaml_loader_refuses_are_refused_here(
    options: dict[str, Any], match: str
) -> None:
    # Building a judge in Python skipped checks load_judge() makes, so these
    # were accepted and only failed (or silently misbehaved) on the first call.
    with pytest.raises(InputError, match=match):
        make(**options)


def test_labels_and_levels_as_lists_still_work() -> None:
    judge = make(kind="nominal", labels=["cat", "dog"])
    assert judge.labels == ["cat", "dog"]
    ordinal = make(kind="ordinal", levels=[1, 5])
    assert ordinal.levels == (1, 5)
