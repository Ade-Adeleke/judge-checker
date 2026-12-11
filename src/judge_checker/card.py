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

from judge_checker.stats.agreement import BinaryAgreement
from judge_checker.stats.categorical import CategoricalAgreement
from judge_checker.stats.humans import HumanAgreement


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
    left out of the JSON otherwise.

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

    @model_serializer(mode="wrap")
    def _omit_absent_human_agreement(self, handler: SerializerFunctionWrapHandler) -> Any:
        data = handler(self)
        if self.human_agreement is None:
            data.pop("human_agreement", None)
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
