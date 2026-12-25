"""Independent forward perturbations of the discrete steady balances."""

from dataclasses import replace

import numpy as np
import pytest

from processlab.beltdryer import adjoint
from processlab.beltdryer.adjoint import ENERGY, OUTPUTS, Adjoint
from processlab.beltdryer.case import Case, Zone
from processlab.beltdryer.designs import designs
from processlab.beltdryer.model import FINE, Belt


def forward(run):
    """Return the outputs of a forward solve, without gradients."""
    # The base reporter calls run.solve(), without requesting any gradients.
    result = list(Belt.records(run))[-1]["summary"]
    result |= {k: v for k, v in result["economics"].items() if k not in result}
    return np.array([result[k] for k in OUTPUTS])


@pytest.mark.parametrize("name", ["default", "turned", "coarse", "recovery", "shrinking"])
def test_directional_derivatives(name):
    """Adjoint derivatives match central differences of forward runs."""
    case = replace(designs()[name][2], layers=3, classes=3, stations=12)
    model = Adjoint(case)
    sensitivities = model.sensitivities()
    assert sensitivities["residual"] < 1e-8
    marches = model.marches
    # Change multiple independent controls at once. For recovery this includes
    # the backward exhaust link. Keep the integer allocation of stations fixed.
    zone = case.zones[0]
    changes = {
        "feed": 50,
        "speed": 0.002,
        "moisture": -0.01,
        "heat_capacity": 20,
        "spread": 0.02,
        "ambient_humidity": 0.0001,
    }
    controls = {"air_temp": 1.0, "velocity": 0.015, "length": 0.02, "recirculation": -0.01}
    direction = changes | {f"{zone.name}.{k}": v for k, v in controls.items()}
    if zone.supply:
        direction[f"{zone.name}.supply.Cooler"] = 0.01
    # Prices only act on the cost.
    prices = {
        "energy_price": 0.004,
        "heater_efficiency": -0.01,
        "fan_pressure": 40,
        "other_cost": 3,
    }
    direction |= prices
    if case.diffusivity:
        changes["diffusivity"] = direction["diffusivity"] = case.diffusivity * 0.02

    def perturbed(h):
        supply = {k: v + h * 0.01 for k, v in zone.supply.items()}
        first = replace(
            zone, supply=supply, **{k: getattr(zone, k) + h * v for k, v in controls.items()}
        )
        changed = replace(
            case,
            zones=[first, *case.zones[1:]],
            economics=replace(
                case.economics,
                **{k: getattr(case.economics, k) + h * v for k, v in prices.items()},
            ),
            **{k: getattr(case, k) + h * v for k, v in changes.items()},
        )
        run = Adjoint(changed)
        run.stations = model.stations
        return forward(run)

    h = 0.0002
    fd = (perturbed(h) - perturbed(-h)) / (2 * h)
    expected = [
        sum(model.gradient(key)[k] * v for k, v in direction.items()) for key in OUTPUTS
    ]
    assert model.marches == marches
    np.testing.assert_allclose(expected, fd, rtol=5e-5, atol=2e-7)


def test_heat_influence(monkeypatch):
    """The heat influence map matches forward runs with added heat."""
    # A uniform heat input into the bed. The independent forward run adds
    # power to the solids balance and to the zone exhaust energy budget.
    case = Case(
        layers=2,
        classes=2,
        stations=6,
        zones=[Zone(length=6, direction="down", recirculation=0.4)],
    )
    model = Adjoint(case)
    estimated = np.array([np.mean(model.influence(key)[1:]) for key in OUTPUTS])
    step = adjoint.step

    def heated(power):
        def add_heat(bed, start, air, g, dt):
            source = start.copy()
            source[:, case.classes :] += (
                power * 1000 / (case.dry_feed * ENERGY * case.stations * FINE)
            )
            return step(bed, source, air, g, dt)

        monkeypatch.setattr(adjoint, "step", add_heat)

        class Heated(Adjoint):
            def march(self, *args: object):
                run = super().march(*args)
                run["enthalpy"] += power * 1000 / (run["air"] * case.width)
                return run

        return forward(Heated(case))

    actual = (heated(0.01) - heated(-0.01)) / 0.02
    np.testing.assert_allclose(estimated, actual, rtol=3e-5, atol=1e-8)
