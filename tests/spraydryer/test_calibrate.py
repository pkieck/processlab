"""Single-drop drying curves and the fit of the critical water loading."""

from itertools import pairwise

import pytest
import torch

from processlab.spraydryer.calibrate import fit_critical_moisture, single_drop
from processlab.spraydryer.case import Atomizer
from processlab.spraydryer.physics import equilibrium_moisture


def test_falling_rate_scales_the_wet_bulb_rate():
    """Below the critical water loading the drying rate falls with the free water."""
    nozzle = Atomizer(diameter=100)
    t, x, temp, d = single_drop(nozzle, 165, duration=1.5, steps=3000)
    assert x[0] == pytest.approx(0.68 / 0.32) and temp[0] == 25 and d[0] == 100
    rate = [(a - b) / (t[1] - t[0]) for a, b in pairwise(x)]
    bound = equilibrium_moisture(torch.tensor(165.0), torch.tensor(0.008), nozzle.sorption)
    # The drop holds the wet-bulb temperature until it reaches critical moisture.
    last = next(i for i, m in enumerate(x) if m < 1.02)
    assert temp[last] == pytest.approx(41, abs=1)
    for level in (0.75, 0.5, 0.25):
        i = next(i for i, m in enumerate(x) if m < level)
        fraction = (x[i] - bound.item()) / (1 - bound.item())
        # The diameter stays locked, so only the moisture slows the drying.
        assert d[i] == d[-1] and temp[i] > temp[last] + 10
        # The warmer film conducts a little better than at the wet-bulb temperature.
        assert rate[i] / rate[last] == pytest.approx(fraction, rel=0.15)
        assert rate[i] / rate[last] > fraction
    assert bound.item() < x[-1] < bound.item() + 5e-3
    assert temp[-1] == pytest.approx(165, abs=0.5)


def test_fit_recovers_critical_moisture():
    """Fitting a synthetic drying curve returns the critical water loading behind it."""
    # A 1.5 mm drop on a filament in slow warm air.
    truth = Atomizer(diameter=1500, solids=0.3, critical_moisture=1.3)
    t, x, _, _ = single_drop(truth, 70, 0.01, 1.0, 400, 200)
    start = Atomizer(diameter=1500, solids=0.3)
    critical, error = fit_critical_moisture(t[::20], x[::20], start, 70, 0.01, 1.0)
    assert critical == pytest.approx(1.3, abs=0.01)
    assert error < 1e-3
    with pytest.raises(ValueError):
        fit_critical_moisture([0], [1], start, 70)
