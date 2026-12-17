"""Exceptions raised by judge-checker."""


class InputError(ValueError):
    """The user's input file or arguments are wrong; the message says how to fix it.

    Examples
    --------
    >>> str(InputError("labels.jsonl line 3: bad label"))
    'labels.jsonl line 3: bad label'
    """


class JudgeError(RuntimeError):
    """A judge could not return a valid verdict; the message names the judge, item and sample.

    Examples
    --------
    >>> str(JudgeError("judge 'j' failed on item 'a' (sample 0): boom"))
    "judge 'j' failed on item 'a' (sample 0): boom"
    """


class CallLimitError(JudgeError):
    """A judge stopped because the run's ``max_calls`` budget was used up.

    Examples
    --------
    >>> isinstance(CallLimitError("call budget used up"), JudgeError)
    True
    """
