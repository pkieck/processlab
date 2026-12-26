"""Fixed-point adjoints and sensitivity results shared by the dryer solvers."""

from collections.abc import Callable
from typing import NotRequired, TypedDict


class Sensitivities(TypedDict):
    """Derivatives of scalar outputs at the supplied input values.

    Attributes
    ----------
    inputs : dict of str to float
        Input values by name, in the case's public units.
    gradients : dict of str to dict of str to float
        Derivative by output and input, in output units per input unit.
    method : str, optional
        Display name of the method used to compute the derivatives.
    """

    inputs: dict[str, float]
    gradients: dict[str, dict[str, float]]
    method: NotRequired[str]


def fixed_point_adjoint[Weights, Result](
    initial: Weights,
    sweep: Callable[[Weights], tuple[Weights, Result, float]],
    converged: Callable[[list[float]], bool],
    *,
    limit: int,
    failure: str,
    log: Callable[[str], None] | None = None,
) -> tuple[Result, float, int]:
    """Iterate a discrete adjoint with a model-supplied backward sweep.

    Parameters
    ----------
    initial : Weights
        Initial adjoint weights.
    sweep : callable
        Takes the current weights and returns updated weights, the result of
        that sweep, and a dimensionless measure of its change.
    converged : callable
        Decides convergence from the history of changes.
    limit : int
        Maximum number of backward sweeps.
    failure : str
        Error message if the sweeps do not converge.
    log : callable, optional
        Receives a line every hundred sweeps.

    Returns
    -------
    result : Result
        Result of the converged sweep.
    change : float
        Dimensionless change of the final sweep.
    count : int
        Number of backward sweeps.

    Raises
    ------
    ArithmeticError
        If the sweep limit is reached without convergence.
    """
    weights = initial
    changes: list[float] = []
    for count in range(1, limit + 1):
        weights, result, change = sweep(weights)
        changes.append(change)
        if log is not None and count % 100 == 0:
            log(f"{count:6d}  change {change:.3e}")
        if converged(changes):
            return result, change, count
        # A sweep can return fields over the whole mesh.
        del result
    raise ArithmeticError(failure)
