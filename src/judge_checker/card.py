"""The judge card: the versioned result of validating a judge."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import (
    BaseModel,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
)

from judge_checker.probes.base import ProbeResult
from judge_checker.stats.agreement import BinaryAgreement
from judge_checker.stats.categorical import CategoricalAgreement
from judge_checker.stats.consistency import Consistency
from judge_checker.stats.correction import CorrectedPassRate, LabelBudget
from judge_checker.stats.humans import HumanAgreement

_OPTIONAL = (
    "human_agreement",
    "corrected_pass_rate",
    "label_budget",
    "consistency",
    "judge_settings",
    "probes",
)


class GateResult(BaseModel):
    """The outcome of one CI gate, such as ``cohen_kappa >= 0.6``.

    ``value`` is ``nan`` (``null`` in JSON) when the gated statistic is undefined, in which
    case the gate fails.

    Examples
    --------
    >>> GateResult(name="cohen_kappa >= 0.6", threshold=0.6, value=0.7, passed=True).passed
    True
    """

    name: str
    threshold: float
    value: float
    passed: bool

    @field_validator("value", mode="before")
    @classmethod
    def _null_is_nan(cls, v: object) -> object:
        return float("nan") if v is None else v


class JudgeCard(BaseModel):
    """Everything known about how far a judge can be trusted, as one JSON-able object.

    The card holds no timestamps and no absolute paths, so the same inputs and seed always
    give the same card. ``schema_version`` changes whenever a field is removed or its meaning
    changes. Undefined numbers are ``null`` in JSON (strict JSON has no ``NaN``).
    ``interval_method`` is ``mixed`` when kappa intervals are analytic and alpha's is a
    bootstrap (ordinal and nominal scales, and binary when ``human_agreement`` is present).
    ``human_agreement`` is present only when the labels file has several annotators, and is
    left out of the JSON otherwise. ``corrected_pass_rate`` and ``label_budget`` (from
    ``estimate`` with a test set), ``consistency`` (several runs) and ``judge_settings`` (the
    model, temperature and seed of an LLM judge) and ``probes`` (bias probe results from
    :func:`~judge_checker.probe`) are likewise left out when absent, so cards without them are
    unchanged.

    Examples
    --------
    >>> from judge_checker import validate
    >>> card = validate("examples/labels.jsonl", "examples/verdicts.jsonl")
    >>> card.schema_version
    '1'
    """

    schema_version: str = "1"
    judge_checker_version: str
    judge_id: str
    label_kind: Literal["binary", "ordinal", "nominal", "pairwise"] = "binary"
    labels_file: str
    verdicts_file: str
    annotator: str
    n_items_labelled: int = Field(ge=0)
    ci_level: float
    interval_method: Literal["analytic", "bootstrap", "mixed"]
    bootstrap_resamples: int = Field(ge=0)
    seed: int
    agreement: BinaryAgreement | CategoricalAgreement
    human_agreement: HumanAgreement | None = None
    gates: list[GateResult] = Field(default_factory=list)
    corrected_pass_rate: CorrectedPassRate | None = None
    label_budget: LabelBudget | None = None
    consistency: Consistency | None = None
    judge_settings: dict[str, Any] | None = None
    probes: list[ProbeResult] | None = None

    @model_serializer(mode="wrap")
    def _omit_absent_sections(self, handler: SerializerFunctionWrapHandler) -> Any:
        data = handler(self)
        for key in _OPTIONAL:
            if getattr(self, key) is None:
                data.pop(key, None)
        return data

    @property
    def gates_passed(self) -> bool:
        """True when there are no gates or every gate passed.

        Examples
        --------
        >>> from judge_checker import validate
        >>> validate("examples/labels.jsonl", "examples/verdicts.jsonl").gates_passed
        True
        """
        return all(g.passed for g in self.gates)

    def to_json(self, indent: int | None = 2) -> str:
        """Render the card as strict JSON (undefined numbers become ``null``).

        Examples
        --------
        >>> from judge_checker import validate
        >>> card = validate("examples/labels.jsonl", "examples/verdicts.jsonl")
        >>> card.to_json().splitlines()[1]
        '  "schema_version": "1",'
        """
        return self.model_dump_json(indent=indent) + "\n"

    def to_markdown(self) -> str:
        """Render the card as a Markdown report.

        Examples
        --------
        >>> from judge_checker import validate
        >>> card = validate("examples/labels.jsonl", "examples/verdicts.jsonl")
        >>> card.to_markdown().splitlines()[0]
        '# Judge card: judge'
        """
        from judge_checker.report.markdown import render_markdown

        return render_markdown(self)

    def to_html(self) -> str:
        """Render the card as one self-contained, printable HTML page (needs the html extra).

        Examples
        --------
        >>> from judge_checker import validate
        >>> card = validate("examples/labels.jsonl", "examples/verdicts.jsonl")
        >>> card.to_html().splitlines()[0]
        '<!doctype html>'
        """
        from judge_checker.report.html import _render_html

        return _render_html(self)

    def to_badge(self) -> str:
        """Render the card as the JSON for a shields.io endpoint badge.

        Examples
        --------
        >>> import json
        >>> from judge_checker import validate
        >>> card = validate("examples/labels.jsonl", "examples/verdicts.jsonl")
        >>> json.loads(card.to_badge())["message"]
        '0.68 [0.58, 0.78]'
        """
        from judge_checker.report.badge import render_badge

        return render_badge(self)
