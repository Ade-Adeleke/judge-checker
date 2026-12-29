"""judge-checker: check whether your LLM judge can be trusted.

Validate an LLM judge's existing verdicts against human labels and get a judge card.
"""

from judge_checker._version import __version__
from judge_checker.api import (
    check_consistency,
    compare_judges,
    correct_pass_rate,
    estimate,
    probe,
    validate,
)
from judge_checker.card import GateResult, JudgeCard
from judge_checker.errors import InputError, JudgeError
from judge_checker.io import align_verdicts, load_labels, load_trials, load_verdicts
from judge_checker.judges import (
    CallableJudge,
    Judge,
    LLMJudge,
    RunResult,
    VerdictCache,
    load_judge,
    run_judge,
    save_verdicts,
)
from judge_checker.models import Estimate, Item, LabelSet, Verdict
from judge_checker.probes import (
    LengthProbe,
    PositionProbe,
    Probe,
    ProbeResult,
    SelfPreferenceProbe,
)
from judge_checker.stats.agreement import (
    BinaryAgreement,
    ConfusionMatrix,
    binary_agreement,
    confusion_matrix,
)
from judge_checker.stats.categorical import CategoricalAgreement, categorical_agreement
from judge_checker.stats.compare import (
    ComparisonCard,
    InterJudgeAgreement,
    PairedBinaryComparison,
    PairedCategoricalComparison,
    PairedCorrectness,
    PairedMetricDiff,
    PairedProportionDiff,
    compare_binary,
    compare_categorical,
    mcnemar_exact,
    newcombe_paired_interval,
)
from judge_checker.stats.consistency import Consistency
from judge_checker.stats.correction import CorrectedPassRate, LabelBudget
from judge_checker.stats.reliability import ReliabilityCard, check_reliability

__all__ = [
    "CallableJudge",
    "Consistency",
    "Judge",
    "LLMJudge",
    "load_judge",
    "JudgeError",
    "ReliabilityCard",
    "ComparisonCard",
    "InterJudgeAgreement",
    "PairedBinaryComparison",
    "PairedCategoricalComparison",
    "PairedCorrectness",
    "PairedMetricDiff",
    "PairedProportionDiff",
    "compare_binary",
    "compare_categorical",
    "compare_judges",
    "mcnemar_exact",
    "newcombe_paired_interval",
    "RunResult",
    "VerdictCache",
    "check_consistency",
    "check_reliability",
    "LengthProbe",
    "PositionProbe",
    "Probe",
    "ProbeResult",
    "SelfPreferenceProbe",
    "probe",
    "estimate",
    "run_judge",
    "save_verdicts",
    "CategoricalAgreement",
    "CorrectedPassRate",
    "LabelBudget",
    "correct_pass_rate",
    "categorical_agreement",
    "GateResult",
    "JudgeCard",
    "validate",
    "BinaryAgreement",
    "ConfusionMatrix",
    "binary_agreement",
    "confusion_matrix",
    "Estimate",
    "InputError",
    "Item",
    "LabelSet",
    "Verdict",
    "__version__",
    "align_verdicts",
    "load_labels",
    "load_trials",
    "load_verdicts",
]
