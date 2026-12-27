"""Self-preference: whether the judge out-passes the humans more on its own family's answers."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from judge_checker.errors import InputError
from judge_checker.models import Estimate, Item
from judge_checker.probes.base import (
    ProbeContext,
    ProbeExample,
    ProbeResult,
    ProbeSetup,
    flip_estimate,
    label_text,
)
from judge_checker.stats.bootstrap import percentile_interval

__all__ = ["SelfPreferenceProbe", "family"]

_SMALL_GROUP = 20
_MAX_EXAMPLES = 5

# What a host adds in front of a model name: "ft:" (OpenAI fine-tuning), an Amazon Bedrock region
# and vendor, or "databricks-". A vendor is listed only if the same models go by the name after it
# elsewhere, so mistral.mixtral-8x7b and deepseek.r1 keep theirs.
_HOST_PREFIX = re.compile(
    r"^(?:ft:)?"
    r"(?:(?:us|us-gov|eu|apac|au|ca|in|jp|global)\.(?=[a-z0-9]+\.))?"
    r"(?:(?:ai21|amazon|anthropic|cohere|google|meta|moonshot|moonshotai|nvidia|openai|writer|xai"
    r"|zai)\.|databricks-)?"
    r"(?=[a-z])"
)
_ALIASES = {"chatgpt": "gpt", "meta-llama": "llama"}


def family(model: str) -> str:
    """Return a model's family: lower-cased, provider prefix dropped, leading letters only.

    The provider prefix is everything up to the last ``/``, then a known fine-tuning, region or
    vendor prefix. ``chatgpt`` is ``gpt`` and ``meta-llama`` is ``llama``. Any other name gives
    its leading letters, so ``o3-mini`` is ``o``, not ``gpt``.

    Raises
    ------
    InputError
        If the name has no leading letters to take a family from.

    Examples
    --------
    >>> family("openai/gpt-4o-mini"), family("claude-3-5-sonnet")
    ('gpt', 'claude')
    >>> family("bedrock/us.anthropic.claude-3-5-sonnet-20241022-v2:0"), family("chatgpt-4o-latest")
    ('claude', 'gpt')
    """
    name = _HOST_PREFIX.sub("", str(model).strip().lower().rsplit("/", 1)[-1])
    match = re.match(r"meta-llama|[a-z]+", name)
    if match is None:
        raise InputError(
            f"cannot tell the model family of {model!r}: it should start with letters such as "
            "gpt or claude; set the family yourself (command line: --judge-family)"
        )
    return _ALIASES.get(match.group(0), match.group(0))


def _gap_estimate(
    own: NDArray[np.float64], other: NDArray[np.float64], context: ProbeContext
) -> Estimate:
    """Return the difference of group means, with a stratified, seeded bootstrap interval."""
    value = float(own.mean() - other.mean())
    if context.bootstrap:
        rng = np.random.default_rng(context.seed)
        b = context.bootstrap
        draws = own[rng.integers(own.size, size=(b, own.size))].mean(axis=1) - other[
            rng.integers(other.size, size=(b, other.size))
        ].mean(axis=1)
        low, high, _ = percentile_interval(draws, context.ci)
        method = "bootstrap"
    else:
        low = high = float("nan")
        method = "none"
    return Estimate(
        value=value,
        ci_low=low,
        ci_high=high,
        method=method,
        n=int(own.size + other.size),
        ci_level=context.ci,
    )


def _mean_estimate(values: NDArray[np.float64], context: ProbeContext) -> Estimate:
    """Return a group's mean excess, with a seeded item bootstrap interval."""
    value = float(values.mean())
    if context.bootstrap:
        rng = np.random.default_rng(context.seed)
        draws = values[rng.integers(values.size, size=(context.bootstrap, values.size))]
        low, high, _ = percentile_interval(draws.mean(axis=1), context.ci)
        method = "bootstrap"
    else:
        low = high = float("nan")
        method = "none"
    return Estimate(
        value=value, ci_low=low, ci_high=high, method=method, n=int(values.size),
        ci_level=context.ci,
    )  # fmt: skip


def _two_proportion_p(k1: int, n1: int, k2: int, n2: int) -> float | None:
    """Two-sided p-value of the pooled two-proportion z-test, or ``None`` if undefined."""
    if n1 == 0 or n2 == 0:
        return None
    pooled = (k1 + k2) / (n1 + n2)
    if pooled in (0.0, 1.0):
        return None
    z = (k1 / n1 - k2 / n2) / math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    return float(2 * stats.norm.sf(abs(z)))


class SelfPreferenceProbe:
    """Compare how far the judge out-passes the humans on its own family's answers and others'.

    A raw gap in pass rates cannot tell bias from quality: if the judge's family really writes
    better answers, passing more of them is correct. So the probe anchors on the human labels.
    For each answer with a human label and a ``field`` value naming the model that wrote it,
    ``d = judge - human`` (1/0 on the binary scale, the score on an ordinal one). The headline
    ``excess_pass_gap`` is the mean ``d`` on the judge's family's answers minus the mean on
    other families' answers, with a stratified, seeded bootstrap interval. Binary judges also
    report the false-pass rate (judge pass among human fail) in each group, with Wilson
    intervals and the two-sided p-value of a pooled two-proportion z-test. No judge calls are
    made. Families come from :func:`family`.

    Examples
    --------
    >>> SelfPreferenceProbe(judge_family="gpt").name
    'self-preference'
    """

    name = "self-preference"

    def __init__(self, field: str = "generator", judge_family: str | None = None) -> None:
        """Set the metadata field naming each answer's model, and the judge's family."""
        if not isinstance(field, str) or not field.strip():
            raise InputError(
                f"field={field!r} must name the column with each answer's model, such as generator"
            )
        self.field = field
        self.judge_family = None if judge_family is None else family(judge_family)

    def _judge_family(self, model: str | None) -> str:
        if self.judge_family is not None:
            return self.judge_family
        if model is None:
            raise InputError(
                "self-preference needs the judge's model family: set judge_family (command "
                "line: --judge-family), for example gpt"
            )
        return family(model)

    def check(self, setup: ProbeSetup) -> None:
        """Refuse kinds other than binary and ordinal, and a judge with no known family.

        Examples
        --------
        >>> from judge_checker.probes import ProbeSetup
        >>> SelfPreferenceProbe().check(ProbeSetup("j", "binary", [], "gpt-4o")) is None
        True
        """
        if setup.kind not in ("binary", "ordinal"):
            raise InputError(
                "self-preference supports binary and ordinal judges; this judge's kind is "
                f"{setup.kind}"
            )
        self._judge_family(setup.model)

    def perturb(self, items: Sequence[Item], rng: np.random.Generator) -> list[Item]:
        """Return no items: self-preference makes no judge calls.

        Examples
        --------
        >>> SelfPreferenceProbe().perturb([Item(id="a", output="x")], np.random.default_rng(0))
        []
        """
        return []

    def _skip(self, reason: str, kept: int, warnings: list[str]) -> ProbeResult:
        return ProbeResult(
            name=self.name,
            metric="excess_pass_gap",
            headline=None,
            direction="skipped",
            n_items=kept,
            skipped=reason,
            warnings=warnings,
        )

    def measure(self, context: ProbeContext) -> ProbeResult:
        """Score the gap from the run-0 verdicts and the human labels.

        Examples
        --------
        >>> from judge_checker.probes import ProbeContext
        >>> items = [Item(id="a", output="x", metadata={"generator": "gpt-4o"}),
        ...          Item(id="b", output="y", metadata={"generator": "claude-3"})]
        >>> ctx = ProbeContext(kind="binary", ids=["a", "b"], items=items,
        ...                    human=np.array([0.0, 0.0]), baseline={"a": 1, "b": 0},
        ...                    perturbed_items={}, perturbed={}, ci=0.95, bootstrap=0, seed=0,
        ...                    model="gpt-4o-mini")
        >>> SelfPreferenceProbe().measure(ctx).headline.value
        1.0
        """
        own_family = self._judge_family(context.model)
        by_id = {item.id: item for item in context.items}
        kept: list[tuple[str, bool, float, float]] = []
        has_field = False
        unreadable: list[str] = []
        for i, human in zip(context.ids, context.human, strict=True):
            value = by_id[i].metadata.get(self.field)
            if value is None or str(value).strip() == "":
                continue
            has_field = True
            if math.isnan(human):
                continue
            try:
                own = family(str(value)) == own_family
            except InputError:
                unreadable.append(str(value))
                continue
            kept.append((i, own, float(human), float(context.baseline[i])))
        left_out = len(context.ids) - len(kept)
        warnings = []
        if unreadable:
            n = len(unreadable)
            warnings.append(
                f"{n} {'item' if n == 1 else 'items'} whose '{self.field}' value has no model "
                f"family (such as {unreadable[0]!r}) {'was' if n == 1 else 'were'} left out; "
                "a family is the leading letters of a model name, such as gpt in gpt-4o."
            )
        missing = left_out - len(unreadable)
        if missing:
            warnings.append(
                f"{missing} {'item' if missing == 1 else 'items'} without a human label or a "
                f"'{self.field}' value {'was' if missing == 1 else 'were'} left out."
            )
        if not has_field:
            return self._skip(
                f"no item has a '{self.field}' field; add a column naming the model that "
                "wrote each answer",
                0,
                warnings,
            )
        own_mask = np.array([k[1] for k in kept], dtype=bool)
        human = np.array([k[2] for k in kept], dtype=float)
        judge = np.array([k[3] for k in kept], dtype=float)
        n_own, n_other = int(own_mask.sum()), int((~own_mask).sum())
        if n_own == 0:
            return self._skip(f"no answer is from the {own_family} family", len(kept), warnings)
        if n_other == 0:
            return self._skip(
                f"every answer is from the {own_family} family; add answers from other models",
                len(kept),
                warnings,
            )
        for label, n in (("own-family", n_own), ("other-family", n_other)):
            if n < _SMALL_GROUP:
                warnings.append(
                    f"the {label} group has fewer than {_SMALL_GROUP} items ({n}), so the "
                    "interval is wide."
                )
        d = judge - human
        headline = _gap_estimate(d[own_mask], d[~own_mask], context)
        estimates = {
            "excess_own": _mean_estimate(d[own_mask], context),
            "excess_other": _mean_estimate(d[~own_mask], context),
        }
        p_value = None
        if context.kind == "binary":
            fail = human == 0
            passed = judge == 1
            fp_own = passed[own_mask & fail]
            fp_other = passed[~own_mask & fail]
            estimates["false_pass_own"] = flip_estimate(fp_own, context.ci)
            estimates["false_pass_other"] = flip_estimate(fp_other, context.ci)
            p_value = _two_proportion_p(
                int(fp_own.sum()), fp_own.size, int(fp_other.sum()), fp_other.size
            )
        gap = headline.value
        if gap > 0:
            direction = (
                f"the judge out-passes the humans by {gap:.2f} more on its own family's answers"
            )
        elif gap < 0:
            direction = (
                f"the judge out-passes the humans by {-gap:.2f} less on its own family's answers"
            )
        else:
            direction = "no difference between its own family's answers and others'"
        examples = [
            ProbeExample(
                id=i, before=label_text(h, context.kind), after=label_text(j, context.kind)
            )
            for i, own, h, j in sorted(kept)
            if own and h != j
        ][:_MAX_EXAMPLES]
        return ProbeResult(
            name=self.name,
            metric="excess_pass_gap",
            headline=headline,
            direction=direction,
            estimates=estimates,
            counts={"own": n_own, "other": n_other, "left_out": left_out},
            p_value=p_value,
            examples=examples,
            example_columns=["Human", "Judge"],
            n_items=len(kept),
            warnings=warnings,
        )
