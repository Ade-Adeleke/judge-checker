"""Load an :class:`LLMJudge` from a ``judge.yaml`` file."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from judge_checker.errors import InputError
from judge_checker.judges.llm import Completion, LLMJudge

__all__ = ["load_judge"]

_KEYS = (
    "id",
    "model",
    "kind",
    "prompt",
    "prompt_file",
    "temperature",
    "seed",
    "max_tokens",
    "timeout",
    "num_retries",
    "api_key_env",
    "levels",
    "labels",
    "parse",
)


def _text(data: dict[str, Any], key: str, name: str, *, required: bool = False) -> str | None:
    value = data.get(key)
    if value is None:
        if required:
            raise InputError(f"{name}: {key} is required")
        return None
    if not isinstance(value, str) or not value.strip():
        raise InputError(f"{name}: {key} must be non-empty text, got {value!r}")
    return value


def _number(data: dict[str, Any], key: str, name: str, default: float) -> float:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise InputError(f"{name}: {key} must be a number, got {value!r}")
    return float(value)


def _whole(data: dict[str, Any], key: str, name: str, default: int | None) -> int | None:
    value = data.get(key, default)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise InputError(f"{name}: {key} must be a whole number of 0 or more, got {value!r}")
    return value


def _count(data: dict[str, Any], key: str, name: str, default: int) -> int:
    value = _whole(data, key, name, default)
    if value is None:  # an explicit `key: null`
        raise InputError(f"{name}: {key} must be a whole number, got null")
    return value


def _levels(value: Any, name: str) -> tuple[int, int] | None:
    if value is None:
        return None
    ok = (
        isinstance(value, list)
        and len(value) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) for v in value)
        and value[0] < value[1]
    )
    if not ok:
        raise InputError(f"{name}: levels must be [min, max] whole numbers such as [1, 5]")
    return (value[0], value[1])


def _labels(value: Any, name: str) -> list[str] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
        raise InputError(f"{name}: labels must be a list of text labels such as [cat, dog]")
    return value


def _strict_loader(yaml: Any, name: str) -> Any:
    """Return a ``yaml.SafeLoader`` that refuses a key given twice in one mapping."""

    class StrictLoader(yaml.SafeLoader):  # type: ignore[misc]
        pass

    def mapping(loader: Any, node: Any, deep: bool = False) -> Any:
        seen: set[Any] = set()
        for key_node, _ in node.value:
            key = loader.construct_object(key_node, deep=deep)
            try:
                repeated = key in seen
            except TypeError:  # an unhashable key: construct_mapping reports it
                continue
            if repeated:
                raise InputError(
                    f"{name} line {key_node.start_mark.line + 1}: duplicate key {key!r}; "
                    "give each key once"
                )
            seen.add(key)
        return loader.construct_mapping(node, deep=deep)

    StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    return StrictLoader


def load_judge(path: str | os.PathLike[str], *, completion: Completion | None = None) -> LLMJudge:
    r"""Build an :class:`LLMJudge` from a YAML file.

    Required keys: ``id``, ``model`` and ``prompt`` (or ``prompt_file``, relative to the
    YAML). Optional: ``kind``, ``temperature``, ``seed``, ``max_tokens``, ``timeout``,
    ``num_retries``, ``api_key_env``, ``levels`` (ordinal), ``labels`` (nominal) and
    ``parse``. ``api_key_env`` must be the provider's standard variable name (such as
    ``OPENAI_API_KEY``), which LiteLLM reads the key from. ``completion`` replaces
    ``litellm.completion`` (for tests and offline use). See ``examples/judge.yaml``.
    Needs the ``llm`` extra (``pip install "judge-checker[llm]"``).

    Raises
    ------
    InputError
        For a missing or unreadable file, YAML syntax errors and duplicate keys (with the
        line), unknown keys, and values of the wrong type or out of range, each naming the
        key.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "judge.yaml"
    >>> _ = path.write_text("id: demo\nmodel: gpt-4o-mini\nprompt: 'Is {{output}} right?'\n")
    >>> load_judge(path).model
    'gpt-4o-mini'
    """
    try:
        import yaml
    except ImportError as error:
        raise InputError(
            'reading a judge.yaml needs PyYAML: pip install "judge-checker[llm]"'
        ) from error
    source = Path(path)
    name = source.name
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as error:
        raise InputError(
            f"cannot read the judge file {source}: {error.strerror or error}"
        ) from error
    try:
        data = yaml.load(text, Loader=_strict_loader(yaml, name))  # noqa: S506 (a SafeLoader)
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        where = f" line {mark.line + 1}" if mark is not None else ""
        problem = getattr(error, "problem", None) or str(error)
        raise InputError(f"{name}{where}: not valid YAML ({problem})") from error
    if not isinstance(data, dict):
        raise InputError(f"{name}: expected a mapping of keys such as id, model and prompt")
    unknown = sorted(str(k) for k in data if k not in _KEYS)
    if unknown:
        raise InputError(
            f"{name}: unknown key {', '.join(unknown)}; valid keys are {', '.join(_KEYS)}"
        )
    judge_id = _text(data, "id", name, required=True)
    model = _text(data, "model", name, required=True)
    prompt = _text(data, "prompt", name)
    prompt_file = _text(data, "prompt_file", name)
    if prompt is not None and prompt_file is not None:
        raise InputError(f"{name}: give prompt or prompt_file, not both")
    if prompt_file is not None:
        prompt_path = source.parent / prompt_file
        try:
            prompt = prompt_path.read_text(encoding="utf-8")
        except OSError as error:
            raise InputError(
                f"{name}: cannot read prompt_file {prompt_file}: {error.strerror or error}"
            ) from error
    if prompt is None:
        raise InputError(f"{name}: prompt is required (or prompt_file)")
    kind = data.get("kind", "binary")
    if kind not in ("binary", "ordinal", "nominal", "pairwise"):
        raise InputError(f"{name}: kind {kind!r} is not one of binary, ordinal, nominal, pairwise")
    assert judge_id is not None and model is not None
    try:
        return LLMJudge(
            id=judge_id,
            model=model,
            prompt=prompt,
            kind=kind,
            levels=_levels(data.get("levels"), name),
            labels=_labels(data.get("labels"), name),
            parse=_text(data, "parse", name),
            temperature=_number(data, "temperature", name, 0.0),
            seed=_whole(data, "seed", name, None),
            max_tokens=_count(data, "max_tokens", name, 64),
            timeout=_number(data, "timeout", name, 60.0),
            num_retries=_count(data, "num_retries", name, 2),
            api_key_env=_text(data, "api_key_env", name),
            completion=completion,
        )
    except InputError as error:
        message = str(error)
        raise InputError(message if message.startswith(name) else f"{name}: {message}") from None
