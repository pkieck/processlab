"""Validation shared by the public case formats."""

from math import isfinite
from typing import Any


def case_object(data: Any) -> dict[str, Any]:
    """Read the fields of a JSON case into a new dictionary.

    Parameters
    ----------
    data : object
        Decoded JSON.

    Returns
    -------
    dict of str to Any
        Case fields, ready for model-specific validation.

    Raises
    ------
    ValueError
        If the input is not a dictionary with string keys.
    """
    if not isinstance(data, dict) or not all(isinstance(key, str) for key in data):
        raise ValueError("Expected a case object")
    return dict(data)


def number(name: str, value: Any, lo: float, hi: float) -> None:
    """Require a finite number within limits.

    Parameters
    ----------
    name : str
        Name used in the error message.
    value : object
        Value to check. Only int and float pass.
    lo : float
        Lower limit, inclusive.
    hi : float
        Upper limit, inclusive.

    Raises
    ------
    ValueError
        If the value is not a finite number between lo and hi.
    """
    if type(value) not in (int, float) or not lo <= value <= hi or not isfinite(value):
        raise ValueError(f"{name} must be between {lo} and {hi}")
