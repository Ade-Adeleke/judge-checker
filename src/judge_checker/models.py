"""Data types shared across judge-checker."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field, field_validator, model_validator


class Item(BaseModel):
    """One thing a judge evaluates.

    Examples
    --------
    >>> Item(id="q1", output="Paris").metadata
    {}
    """

    id: str
    input: str | None = None
    output: str
    output_b: str | None = None
    reference: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Verdict(BaseModel):
    """What a judge returned for one item (one sample).

    Examples
    --------
    >>> Verdict(item_id="q1", label=1, judge_id="my-judge").sample_index
    0
    """

    item_id: str
    label: int | str | float
    raw: str | None = None
    sample_index: int = Field(default=0, ge=0)
    judge_id: str


class Estimate(BaseModel):
    """A point estimate with its confidence interval, method name and sample size.

    An undefined statistic is stored as ``nan``. In JSON it is written as ``null`` (strict JSON
    has no ``NaN``) and ``null`` is read back as ``nan``.

    Examples
    --------
    >>> Estimate(value=0.8, ci_low=0.7, ci_high=0.9, method="wilson", n=100).ci_level
    0.95
    """

    value: float
    ci_low: float
    ci_high: float
    method: str
    n: int = Field(ge=0)
    ci_level: float = Field(default=0.95, gt=0.0, lt=1.0)

    @field_validator("value", "ci_low", "ci_high", mode="before")
    @classmethod
    def _null_is_nan(cls, v: object) -> object:
        return float("nan") if v is None else v

    @model_validator(mode="after")
    def _interval_is_ordered(self) -> Estimate:
        if self.ci_low > self.ci_high:
            raise ValueError(f"ci_low ({self.ci_low}) must not exceed ci_high ({self.ci_high})")
        return self


@dataclass(frozen=True)
class LabelSet:
    """Human labels for a set of items, possibly from several annotators.

    ``matrix`` has shape ``(n_items, n_annotators)`` and a missing label is ``nan``. Binary
    labels are ``1.0`` (pass) or ``0.0`` (fail); ordinal labels are the whole numbers
    themselves; nominal and pairwise labels are codes (as floats) indexing ``categories``.

    Examples
    --------
    >>> ls = LabelSet(ids=["a"], annotators=["human"], matrix=np.array([[1.0]]), items=[])
    >>> ls.n_items
    1
    """

    ids: list[str]
    annotators: list[str]
    matrix: NDArray[np.float64]
    items: list[Item]
    kind: Literal["binary", "ordinal", "nominal", "pairwise"] = "binary"
    categories: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Check that the matrix shape agrees with the ids and annotators."""
        expected = (len(self.ids), len(self.annotators))
        if self.matrix.shape != expected:
            raise ValueError(f"matrix shape {self.matrix.shape} does not match {expected}")

    @property
    def n_items(self) -> int:
        """Number of labelled items.

        Examples
        --------
        >>> LabelSet(ids=["a"], annotators=["h"], matrix=np.array([[1.0]]), items=[]).n_items
        1
        """
        return len(self.ids)
