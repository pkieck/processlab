"""Finite-time derivatives checked against independent forward integrations."""

from dataclasses import replace

import numpy as np
import pytest

from processlab.common.transient import backward_euler_adjoint, window_weights
from processlab.granulator.adjoint import sensitivities
from processlab.granulator.case import Case
from processlab.granulator.designs import designs
from processlab.granulator.train import build


@pytest.mark.parametrize("design", ["batch", "classifier", "chambers"])
def test_checkpoint_replay(design):
    """Recording steps preserves the trajectory and leaves the checkpoint unchanged."""
    case = replace(designs()[design][2], classes=80, compartments=3)
    start = build(case)
    forward, replay = start.snapshot(), start.snapshot()
    events = []
    forward.advance(60)
    replay.advance(60, events.append)
    assert events
    assert replay.report() == forward.report()
    assert start.report() == build(case).report()


def test_window_weights():
    """Integrate a linear ramp and prorate a partial interval on a nonuniform grid."""
    times = [0, 2, 6, 7]
    average = window_weights(times, 3 / 7, increments=False)
    assert np.dot(average, times) == pytest.approx(5.5)
    assert sum(average) == pytest.approx(1)
    assert window_weights(times, 3 / 7, increments=True) == [0, 0, 0.5, 1]
    assert window_weights(times, 0, increments=False) == [0, 0, 0, 1]


def test_transpose():
    """Reverse a coupled linear system with two unequal accepted steps."""
    matrix = np.array([[-1.0, 2.0], [1.0, -3.0]])
    steps = [(1.0, 1.0, np.ones(2)), (1.5, 0.5, np.ones(2))]
    seed = np.array([2.0, 1.0])
    grad, terms = backward_euler_adjoint(steps, lambda t, y: matrix @ y, np.ones(2), seed)
    expected = (
        seed @ np.linalg.inv(np.eye(2) - 0.5 * matrix) @ np.linalg.inv(np.eye(2) - matrix)
    )
    assert grad == pytest.approx(expected)
    assert [t for t, _, _ in terms] == [1.5, 1.0]


def objective(case, output, window):
    """Measure an endpoint or a window starting on a reporting boundary."""
    run = build(case)
    frames = list(run.frames())
    if not window:
        return frames[-1][output]
    if output == "product_d50":
        return run.quantile(run.product_count, 0.5)
    if output == "recycle_rate":
        return (frames[-1]["recycle_rate"] + frames[-2]["recycle_rate"]) / 2
    if output == "d50_std":
        sizes = np.array([f["d50"] for f in frames[2:]])
        return np.sqrt(np.trapezoid((sizes - np.trapezoid(sizes, dx=0.5)) ** 2, dx=0.5))
    if output == "product_rate":
        return (frames[-1]["product"] - frames[2]["product"]) / (case.duration / 2)
    return np.trapezoid([f[output] for f in frames[2:]], dx=0.5)


@pytest.mark.parametrize(
    ("design", "output", "window", "key"),
    [
        ("batch", "d50", 0, "seed_diameter"),
        ("bottom", "moisture", 0, "air_temp"),
        ("wet", "bed_temp", 0.5, "spray"),
        ("classifier", "product_rate", 0.5, "cut_diameter"),
        ("oscillating", "product_d50", 1, "screen_lower"),
        ("cycle", "recycle_rate", 0.5, "screen_lower"),
        ("gaps", "recycle_rate", 0.5, "1.spray"),
        ("oscillating", "d50_std", 0.5, "spray"),
        ("cycle", "d50", 0.5, "mill_diameter"),
        ("gaps", "bed_mass", 0, "weir_coefficient"),
        ("gaps", "product_rate", 0.5, "1.spray"),
        ("chambers", "d50", 0, "2.velocity"),
    ],
)
def test_adjoint(design, output, window, key):
    """Check a discrete adjoint against a central difference of the original solver."""
    case = replace(
        designs()[design][2], duration=0.2, interval=0.05, classes=80, compartments=3
    )
    result = list(sensitivities(case, output, window))[-1]
    assert result["value"] == pytest.approx(objective(case, output, window))
    data = result["sensitivities"]
    x = data["inputs"][key]
    h = x * 1e-5

    def perturbed(delta):
        """Change one global or chamber input."""
        prefix, _, field = key.rpartition(".")
        if prefix:
            chambers = case.chambers.copy()
            k = int(prefix) - 1
            chambers[k] = replace(chambers[k], **{field: x + delta})
            trial = replace(case, chambers=chambers)
        else:
            trial = replace(case, **{key: x + delta})
        return objective(trial, output, window)

    slope = (perturbed(h) - perturbed(-h)) / (2 * h)
    assert data["gradients"][output][key] == pytest.approx(slope, rel=3e-4, abs=1e-7)


def test_empty_product():
    """Refuse a median if the outlet is above the bed."""
    case = Case(mode="continuous", duration=0.01, outlet_height=1.3)
    with pytest.raises(ValueError, match="No product"):
        list(sensitivities(case, "product_d50"))
