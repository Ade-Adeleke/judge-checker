"""``LLMJudge``: a prompt template and a model called through LiteLLM.

LiteLLM is an optional dependency (``pip install "judge-checker[llm]"``) imported only when a
judge first calls a model. Tests pass their own ``completion`` function instead, so no test
needs a network connection or an API key.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Callable, Sequence
from typing import Any

from judge_checker.errors import CallLimitError, InputError, JudgeError
from judge_checker.judges.parsing import ReplyError, _check_nominal_labels, parse_reply
from judge_checker.models import Item, Verdict

__all__ = ["Completion", "LLMJudge", "placeholders", "render_prompt"]

Completion = Callable[..., Any]

_KINDS = ("binary", "ordinal", "nominal", "pairwise")
_PLACEHOLDER = re.compile(r"\{\{\s*(\w+)\s*\}\}")
_FIELDS = ("input", "output", "output_b", "reference")
_ATTEMPTS = 2  # one retry for an empty, cut-off or unreadable reply
_SECRET_NAME = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD)$", re.IGNORECASE)
_MIN_SECRET = 8


def placeholders(template: str) -> set[str]:
    """Return the names of the ``{{name}}`` placeholders in a prompt template.

    Examples
    --------
    >>> sorted(placeholders("Q: {{input}} A: {{ output }} {not_this}"))
    ['input', 'output']
    """
    return set(_PLACEHOLDER.findall(template))


def render_prompt(template: str, item: Item) -> str:
    """Fill the ``{{name}}`` placeholders from ``item``; single braces are left alone.

    Raises
    ------
    JudgeError
        If the item has no value for a placeholder the template uses.

    Examples
    --------
    >>> render_prompt('Answer: {{output}} as JSON {"ok": true}', Item(id="a", output="4"))
    'Answer: 4 as JSON {"ok": true}'
    """

    def fill(match: re.Match[str]) -> str:
        name = match.group(1)
        value = getattr(item, name, None) if name in _FIELDS else None
        if value is None:
            raise JudgeError(
                f"item {item.id!r} has no {name!r}, but the prompt uses {{{{{name}}}}}; "
                f"add a {name!r} column or remove the placeholder"
            )
        return str(value)

    return _PLACEHOLDER.sub(fill, template)


def _default_completion() -> Completion:
    """Return ``litellm.completion``, or explain how to install it."""
    try:
        import litellm
    except ImportError as error:
        raise InputError(
            'calling a model needs LiteLLM: pip install "judge-checker[llm]"'
        ) from error
    return litellm.completion  # type: ignore[no-any-return]


def _describe(value: Any) -> str:
    """Name the shape of ``value`` (its type, and a dict's keys) without showing any values."""
    if isinstance(value, dict):
        keys = sorted(str(k) for k in value)
        shown = ", ".join(keys[:8]) + (", ..." if len(keys) > 8 else "")
        return f"dict with keys: {shown}" if keys else "an empty dict"
    return "None" if value is None else type(value).__name__


def _get(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _cut_off(response: Any) -> bool:
    """Say whether the provider stopped the reply at the token limit."""
    choices = _get(response, "choices")
    return bool(choices) and _get(choices[0], "finish_reason") == "length"


def _content(response: Any) -> str | None:
    """Return ``choices[0].message.content`` of a dict- or object-shaped response.

    ``None`` means a well-formed response with no text (an empty reply, worth asking again).
    A response of the wrong shape raises ``ValueError`` naming the shape, never its values.
    """

    def wrong(problem: str) -> ValueError:
        return ValueError(
            f"the model response is not a chat completion with choices[0].message.content: "
            f"{problem}"
        )

    if response is None or isinstance(response, str | bytes | int | float | list):
        raise wrong(f"got {_describe(response)}")
    choices = _get(response, "choices")
    if choices is None:
        raise wrong(f"it has no choices (got {_describe(response)})")
    if not isinstance(choices, list | tuple):
        raise wrong(f"choices is {type(choices).__name__}, not a list")
    if not choices:
        return None
    message = _get(choices[0], "message")
    if message is None or isinstance(message, str | bytes | int | float | list):
        raise wrong(f"choices[0] has no message (got {_describe(choices[0])})")
    content = _get(message, "content")
    if content is None or isinstance(content, str):
        return content
    raise wrong(f"choices[0].message.content is {type(content).__name__}, not text")


class LLMJudge:
    """A judge that asks a model through LiteLLM and reads the verdict from its reply.

    ``prompt`` uses ``{{input}}``, ``{{output}}``, ``{{reference}}`` and (pairwise only, where
    both responses must appear) ``{{output_b}}``. The provider seed for run ``n`` is
    ``seed + n``, so repeated runs are not forced to be identical. An empty, cut-off or
    unreadable reply is asked again once, then raises :class:`JudgeError`; a response that is
    not a chat completion raises at once.

    The API key is read by LiteLLM from the environment under the provider's standard name
    (``OPENAI_API_KEY``, ``ANTHROPIC_API_KEY`` and so on), so ``api_key_env`` must be that
    name: it only makes a missing key fail early, and is not passed to the provider. Its
    value, and the value of any environment variable whose name ends in KEY, TOKEN, SECRET or
    PASSWORD, is scrubbed from error messages. The key is never stored on the judge, in the
    cache or in a card.

    ``calls_made`` counts every call to the model, retries included; ``run_judge``'s
    ``max_calls`` charges by it.

    The cache fingerprint covers the model, prompt, kind, levels, labels and ``parse``;
    ``params`` (also in the cache key) holds the model, temperature, seed and max_tokens.

    Raises
    ------
    InputError
        For settings that cannot work: an unknown kind or placeholder, ``levels`` or
        ``labels`` on a kind that does not use them, ``levels`` that are not a (min, max)
        pair of whole numbers, ``labels`` that are not a list of text labels, labels that
        differ only in case, spaces or hyphens, a ``temperature`` below 0 or not finite, a
        ``timeout`` of 0 or less or not finite, ``max_tokens`` not a whole number of 1 or
        more, a ``seed`` or ``num_retries`` that is not a whole number of 0 or more, or an
        unset ``api_key_env``.

    Examples
    --------
    >>> fake = lambda **kw: {"choices": [{"message": {"content": "Verdict: pass"}}]}
    >>> judge = LLMJudge(id="demo", model="any", prompt="Is {{output}} right?", completion=fake)
    >>> judge(Item(id="a", output="4")).label
    1
    """

    def __init__(
        self,
        *,
        id: str,
        model: str,
        prompt: str,
        kind: str = "binary",
        levels: tuple[int, int] | None = None,
        labels: Sequence[str] | None = None,
        parse: str | None = None,
        temperature: float = 0.0,
        seed: int | None = None,
        max_tokens: int = 64,
        timeout: float = 60.0,
        num_retries: int = 2,
        api_key_env: str | None = None,
        completion: Completion | None = None,
    ) -> None:
        """Check the configuration; no model is called here."""
        if kind not in _KINDS:
            raise InputError(f"unknown label kind {kind!r}; use one of {', '.join(_KINDS)}")
        if kind == "ordinal" and levels is None:
            raise InputError("an ordinal judge needs levels, for example levels: [1, 5]")
        if kind == "nominal" and not labels:
            raise InputError("a nominal judge needs labels, for example labels: [cat, dog]")
        used = placeholders(prompt)
        unknown = sorted(used - set(_FIELDS))
        if unknown:
            shown = ", ".join("{{" + name + "}}" for name in unknown)
            raise InputError(
                f"the prompt uses {shown}; the placeholders are {{{{input}}}}, "
                "{{output}}, {{reference}} and, for pairwise judges, {{output_b}}"
            )
        if "output_b" in used and kind != "pairwise":
            raise InputError("{{output_b}} is only available to pairwise judges (kind: pairwise)")
        if kind == "pairwise" and not {"output", "output_b"} <= used:
            raise InputError(
                "a pairwise judge's prompt must show both responses: {{output}} (A) and "
                "{{output_b}} (B)"
            )
        if "output" not in used:
            raise InputError("the prompt must show the response being judged with {{output}}")
        if levels is not None and kind != "ordinal":
            raise InputError(f"levels only applies to ordinal judges, not {kind}; remove it")
        if labels and kind != "nominal":
            raise InputError(f"labels only applies to nominal judges, not {kind}; remove it")
        # The same checks the YAML loader makes, so a judge built in Python is
        # refused here rather than misbehaving on the first call: labels="cat"
        # used to become the three labels 'c', 'a' and 't'.
        if levels is not None and not (
            isinstance(levels, tuple | list)
            and len(levels) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) for v in levels)
            and levels[0] < levels[1]
        ):
            raise InputError(
                f"levels must be (min, max) whole numbers such as (1, 5), got {levels!r}"
            )
        if labels is not None and (
            isinstance(labels, str | bytes)
            or not isinstance(labels, Sequence)
            or not labels
            or not all(isinstance(v, str) for v in labels)
        ):
            raise InputError(
                f"labels must be a list of text labels such as ['cat', 'dog'], got {labels!r}"
            )
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
            raise InputError(f"seed must be a whole number of 0 or more, got {seed!r}")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
            raise InputError(f"max_tokens must be a whole number, got {max_tokens!r}")
        if isinstance(num_retries, bool) or not isinstance(num_retries, int) or num_retries < 0:
            raise InputError(
                f"num_retries must be a whole number of 0 or more, got {num_retries!r}"
            )
        if labels:
            _check_nominal_labels(labels)
        _check_range(temperature, "temperature", "must be 0 or more", lambda v: v >= 0)
        _check_range(timeout, "timeout", "must be more than 0 seconds", lambda v: v > 0)
        _check_range(max_tokens, "max_tokens", "must be 1 or more", lambda v: v >= 1)
        if api_key_env is not None and not os.environ.get(api_key_env):
            raise InputError(
                f"the environment variable {api_key_env} (api_key_env) is not set; "
                "export your API key there"
            )
        if parse is not None:
            _check_pattern(parse)
        self.id = id
        self.model = model
        self.prompt = prompt
        self.kind = kind
        self.levels: tuple[int, int] | None = (levels[0], levels[1]) if levels is not None else None
        self.labels = list(labels) if labels else None
        self.parse = parse
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.num_retries = num_retries
        self.api_key_env = api_key_env
        self._completion = completion
        self.calls_made = 0
        self.call_ceiling: int | None = None
        self.params: dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "seed": seed,
            "max_tokens": max_tokens,
        }
        material = json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "kind": kind,
                "levels": list(levels) if levels else None,
                "labels": self.labels,
                "parse": parse,
            },
            sort_keys=True,
        )
        self.fingerprint: str | None = hashlib.sha256(material.encode()).hexdigest()

    def _scrub(self, text: str) -> str:
        """Remove the API key, and any key-like environment value, from ``text``."""
        secrets = {
            value
            for name, value in os.environ.items()
            if len(value) >= _MIN_SECRET and _SECRET_NAME.search(name)
        }
        if self.api_key_env and os.environ.get(self.api_key_env):
            secrets.add(os.environ[self.api_key_env])
        for secret in sorted(secrets, key=len, reverse=True):
            text = text.replace(secret, "[redacted]")
        return text

    def __call__(self, item: Item, *, sample_index: int = 0) -> Verdict:
        """Ask the model about ``item`` (run ``sample_index``) and return the verdict."""
        where = f"judge {self.id!r} on item {item.id!r} (sample {sample_index})"
        prompt = render_prompt(self.prompt, item)
        completion = self._completion or _default_completion()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout,
            "num_retries": self.num_retries,
        }
        if self.seed is not None:
            kwargs["seed"] = self.seed + sample_index
        problem = ""
        for _ in range(_ATTEMPTS):
            if self.call_ceiling is not None and self.calls_made >= self.call_ceiling:
                raise CallLimitError(f"{where}: the call budget is used up")
            self.calls_made += 1
            failure = None
            try:
                response = completion(**kwargs)
            except Exception as error:
                failure = self._scrub(f"{type(error).__name__}: {error}")
            if failure is not None:  # raised outside the handler so no unscrubbed context is kept
                raise JudgeError(f"{where}: the model call failed: {failure}")
            try:
                text = _content(response)
            except ValueError as error:
                failure = self._scrub(str(error))
            if failure is not None:  # the wrong shape will not change on a retry
                raise JudgeError(f"{where}: {failure}")
            if _cut_off(response):
                problem = (
                    f"the reply was cut off at max_tokens={self.max_tokens}; raise max_tokens "
                    "(every item will be asked again)"
                )
                continue
            if not text or not text.strip():
                problem = "the model returned an empty reply"
                continue
            try:
                label = parse_reply(
                    text, kind=self.kind, levels=self.levels, labels=self.labels, pattern=self.parse
                )
            except ReplyError as error:
                problem = self._scrub(str(error))
                continue
            return Verdict(
                item_id=item.id, label=label, raw=text, sample_index=sample_index, judge_id=self.id
            )
        raise JudgeError(f"{where}: {problem} (asked {_ATTEMPTS} times)")


def _check_range(value: Any, name: str, rule: str, ok: Callable[[float], bool]) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or not ok(value)
    ):
        raise InputError(f"{name} {rule}, got {value!r}")


def _check_pattern(pattern: str) -> None:
    try:
        compiled = re.compile(pattern)
    except re.error as error:
        raise InputError(f"parse pattern {pattern!r} is not a valid regex: {error}") from error
    if compiled.groups < 1:
        raise InputError(
            f"parse pattern {pattern!r} needs one capture group around the verdict, "
            r"for example 'VERDICT:\s*(\w+)'"
        )
