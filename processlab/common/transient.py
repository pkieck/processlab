"""Checkpoint replay and transposed backward Euler solves for transient adjoints."""

from collections.abc import Callable, Iterator, Sequence

import numpy as np
from numpy.typing import NDArray

type Vector = NDArray[np.float64]
type Rates = Callable[[float, Vector], Vector]
type Step = tuple[float, float, Vector]


def reverse_segments[State, Event](
    checkpoints: Sequence[State], replay: Callable[[State, State], list[Event]]
) -> Iterator[tuple[int, Event]]:
    """Reconstruct and reverse one segment at a time.

    Parameters
    ----------
    checkpoints : sequence
        States in time order, including both endpoints.
    replay : callable
        Record accepted operations from one checkpoint to the next.

    Yields
    ------
    index : int
        Index of the end checkpoint.
    event : object
        Operation to differentiate, in reverse execution order.
    """
    for index in range(len(checkpoints) - 1, 0, -1):
        for event in reversed(replay(checkpoints[index - 1], checkpoints[index])):
            yield index, event


def backward_euler_adjoint(
    steps: Sequence[Step], rates: Rates, scale: Vector, seed: Vector
) -> tuple[Vector, list[tuple[float, Vector, Vector]]]:
    """Reverse accepted backward Euler steps using their converged residuals.

    Parameters
    ----------
    steps : sequence
        End time (s), step length (s) and converged state of each accepted step.
    rates : callable
        Rate per second at a time and a matrix of state columns.
    scale : ndarray
        Minimum perturbation scales in state units.
    seed : ndarray
        Objective derivative with respect to the final state.

    Returns
    -------
    weights : ndarray
        Objective derivative with respect to the initial state.
    terms : list
        Time (s), rate weights and state for each local parameter pullback.
    """
    weights = seed
    terms = []
    for t, dt, y in reversed(steps):
        h = 1e-6 * np.maximum(np.abs(y), scale)
        delta = np.diag(h)
        slopes = rates(t, np.column_stack((y[:, None] + delta, y[:, None] - delta)))
        plus, minus = np.split(slopes, 2, axis=1)
        jac = np.eye(y.size) - dt * (plus - minus) / (2 * h)
        weights = np.linalg.solve(jac.T, weights)
        terms.append((t, dt * weights, y))
    return weights, terms


def window_weights(times: Sequence[float], fraction: float, *, increments: bool) -> list[float]:
    """Weight snapshots or interval totals over the end of a transient.

    Parameters
    ----------
    times : sequence
        Strictly increasing checkpoint times (s), including the start.
    fraction : float
        Part of the duration to include, from zero (terminal state) to one.
    increments : bool
        Sum interval totals, prorating the first partial interval. Otherwise
        average the linear interpolant of the snapshot values.

    Returns
    -------
    list of float
        Weight per snapshot or per interval ending at that snapshot.
    """
    weights = [0.0] * len(times)
    if not fraction:
        weights[-1] = 1.0
        return weights
    duration = (times[-1] - times[0]) * fraction
    for i in range(1, len(times)):
        dt = times[i] - times[i - 1]
        span = min(dt, max(0.0, duration - (times[-1] - times[i])))
        if increments:
            weights[i] = span / dt
        else:
            left = 0.5 * (span / dt) * (span / duration)
            weights[i - 1] += left
            weights[i] += span / duration - left
    return weights
