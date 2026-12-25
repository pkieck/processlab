"""Energy balance, heat losses and cost against hand calculations and the inventories."""

import pytest
import torch

from processlab.spraydryer.adjoint import Adjoint
from processlab.spraydryer.case import Case, Economics
from processlab.spraydryer.economics import SENSITIVE, economics
from processlab.spraydryer.mesh import FP, build_mesh
from processlab.spraydryer.model import Dryer
from processlab.spraydryer.physics import CA, CL, CS, CV, LATENT, saturation_humidity
from processlab.spraydryer.steady import Steady

SMALL = {"nr": 6, "nz": 18, "turbulence": "k-epsilon", "dt": 0.02}


def heated_walls():
    """Small case with heat transfer through all walls."""
    case = Case(**SMALL)
    for wall in case.walls:
        wall.heat_transfer = 3
    return case


def parts(out):
    """Sum of the recoverable sensible and latent heat."""
    return out["recoverable_sensible"] + out["recoverable_latent"]


def test_streams_by_hand():
    """Heat, fan and cost figures agree with a hand calculation."""
    prices = Economics(other_cost=2)

    def t(*values: float):
        """Tensor of the given values."""
        return torch.tensor(values, dtype=FP)

    # 1 kg/s of dry air at 120 °C with 8 g/kg. It takes up 20 g/s and leaves at 70 °C.
    inlet = t(1.0), t(0.008), t((CA + CV * 0.008) * 120)
    feed = t(0.01), t(0.02), t((CS * 0.01 + CL * 0.02) * 20)
    air, vapour = t(1.0)[0], t(0.028)[0]
    exhaust = air, vapour, (CA + CV * 0.028) * 70 * air
    powder = t(0.01)[0], t(0.0)[0], t(CS * 0.01 * 60)[0]
    out = economics(prices, inlet, feed, exhaust, powder, t(-500.0)[0])
    heat = (CA + CV * 0.008) * 100
    assert out["heat_input"].item() == pytest.approx(heat)
    assert out["fuel_power"].item() == pytest.approx(heat / 0.9)
    assert out["wall_loss"].item() == 500
    assert out["powder_heat"].item() == pytest.approx(CS * 0.01 * 40)
    # Saturation at 20 °C is 14.7 g/kg.
    condensed = 0.028 - saturation_humidity(t(20.0)).item()
    assert condensed == pytest.approx(0.0133, abs=1e-4)
    assert out["condensate"].item() == pytest.approx(0.7 * condensed)
    sensible = 0.7 * (CA + CV * 0.028) * 50
    assert out["recoverable_sensible"].item() == pytest.approx(sensible)
    at_cold = LATENT + (CV - CL) * 20
    assert out["recoverable_latent"].item() == pytest.approx(0.7 * condensed * at_cold)
    fan = 1.008 / 1.198 * 3000 / 0.65
    assert out["fan_power"].item() == pytest.approx(fan, rel=2e-3)
    cost = (out["fuel_power"].item() * 0.08 + out["fan_power"].item() * 0.2) / 1000 + 2
    assert out["cost_rate"].item() == pytest.approx(cost)
    assert out["specific_cost"].item() == pytest.approx(cost / (3600 * 0.01))
    assert out["specific_cost_dry"].item() == out["specific_cost"].item()
    assert out["heat_per_water"].item() == pytest.approx(heat / 0.02)

    idle = economics(prices, inlet, feed, exhaust, (t(0.0)[0],) * 3, t(0.0)[0])
    assert "specific_cost" not in idle and "heat_per_water" not in idle


def test_steady_balance_closes_without_storage():
    """At steady state the heat input equals the losses."""
    case = heated_walls()
    steady = Steady(build_mesh(case), case).solve()
    out = steady.report()
    nozzle = case.atomizer
    bought = sum(p.air * (CA + CV * p.humidity) * (p.air_temp - 20) for p in case.inlets)
    feed_capacity = nozzle.feed * (CS * nozzle.solids + CL * (1 - nozzle.solids))
    bought += feed_capacity * (nozzle.feed_temp - 20)
    assert out["heat_input"] == pytest.approx(bought, rel=1e-8)
    assert out["wall_loss"] == pytest.approx(-out["wall_heat"])
    assert out["wall_loss"] > 0 and out["recoverable_latent"] > 0
    assert out["recoverable_heat"] == pytest.approx(parts(out))
    losses = out["recoverable_heat"] + out["unrecoverable_heat"]
    assert losses == pytest.approx(out["heat_input"], rel=1e-7)
    assert abs(out["heat_storage"]) < 1e-7 * out["heat_input"]


def test_transient_storage_is_the_change_of_the_inventory():
    """Reported heat storage is the rate of change of the held heat."""
    case = heated_walls()
    dryer = Dryer(build_mesh(case), case)

    def held():
        """Heat in the chamber above ambient (J), from the inventories."""
        air, water, solids, _, enthalpy = dryer.inventory.tolist()
        return enthalpy - 20 * (CA * air + CS * solids + CL * water)

    for step in range(60):
        before = held()
        dryer.step(case.dt)
        out = dryer.report()
        change = (held() - before) / case.dt
        assert out["heat_storage"] == pytest.approx(change, abs=1e-6 * out["heat_input"]), step


def test_cost_gradient_matches_finite_differences():
    """Steady gradients of the economic outputs agree with central differences."""
    case = heated_walls()
    steady = Steady(build_mesh(case), case).solve()
    name = "Hot air.air_temp"
    gradients = {key: steady.gradient(key, wrt=[name])[name] for key in SENSITIVE}
    values = []
    for sign in (1, -1):
        steady.inputs[name] = torch.tensor(165 + sign * 0.05, dtype=FP)
        values.append(steady.solve(start=None).report())
    high, low = values
    for key in SENSITIVE:
        assert gradients[key] == pytest.approx((high[key] - low[key]) / 0.1, rel=1e-4), key


def test_transient_adjoint_differentiates_losses_and_cost():
    """Adjoint gradients of wall loss and cost agree with central differences."""

    def settle(conductance):
        """Settle the case with one heat transfer coefficient on all walls."""
        case = Case(nr=3, nz=6, turbulence="k-epsilon", dt=0.1)
        for wall in case.walls:
            wall.heat_transfer = conductance
        return Adjoint(case).solve(tolerance=1e-11, limit=4000)

    steady = settle(3.0)
    name = "Barrel.heat_transfer"
    for key in ("wall_loss", "specific_cost"):
        gradient = steady.gradient(key, wrt=[name])[name]
        # All walls share one value here. Shift only the barrel.
        values = []
        for sign in (1, -1):
            case = Case(nr=3, nz=6, turbulence="k-epsilon", dt=0.1)
            for wall in case.walls:
                wall.heat_transfer = 3 + sign * 0.01 * (wall.name == "Barrel")
            values.append(Adjoint(case).solve(tolerance=1e-11, limit=4000).report()[key])
        assert gradient == pytest.approx((values[0] - values[1]) / 0.02, rel=1e-3), key


def test_prices_are_checked_and_optional():
    """Prices default, round-trip and reject bad values."""
    case = Case.read({"economics": {"energy_price": 0.1}})
    assert case.economics == Economics(energy_price=0.1)
    assert Case.read(case.json()).json() == case.json()
    for bad in (
        {"price": 1},
        {"heater_efficiency": 0},
        {"condenser_temperature": 10},
        {"other_cost": "1"},
    ):
        with pytest.raises(ValueError):
            Case.read({"economics": bad})
