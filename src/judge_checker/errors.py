"""Exceptions raised by judge-checker."""


class InputError(ValueError):
    """The user's input file or arguments are wrong; the message says how to fix it.

    Examples
    --------
    >>> str(InputError("labels.jsonl line 3: bad label"))
    'labels.jsonl line 3: bad label'
    """
