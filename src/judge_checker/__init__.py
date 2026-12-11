"""judge-checker: check whether your LLM judge can be trusted.

Placeholder release. The project is in early development.
"""

from judge_checker.errors import InputError
from judge_checker.io import align_verdicts, load_labels, load_verdicts
from judge_checker.models import Estimate, Item, LabelSet, Verdict

__version__ = "0.0.1"

__all__ = [
    "Estimate",
    "InputError",
    "Item",
    "LabelSet",
    "Verdict",
    "__version__",
    "align_verdicts",
    "load_labels",
    "load_verdicts",
]
