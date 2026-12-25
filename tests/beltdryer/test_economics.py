"""Energy balance and cost against hand calculations."""

import numpy as np
import pytest

from processlab.beltdryer.adjoint import Adjoint
from processlab.beltdryer.case import Case
from processlab.beltdryer.designs import designs
from processlab.beltdryer.economics import economics
from processlab.beltdryer.model import Belt
from processlab.gas import CA, CL, CV, LATENT, density, saturation_humidity

COARSE = {"layers": 3, "classes": 2, "stations": 9}


def test_streams_by_hand():
    """Energy flows and costs match a hand calculation."""
    # 1 kg/s of fresh air at 20 °C takes up 20 g/s in one zone and leaves at 70 °C.
    case = Case.read(
        {"feed": 144, "moisture": 1, "speed": 0.01, "economics": {"other_cost": 2}}
    )
    out = economics(
        case,
        heaters=np.array([110e3, -5e3]),
        bed_fans=400.0,
        fresh=1.0,
        vents=(np.array([1.0]), np.array([0.028]), np.array([70.0])),
        product=(0.0, 60.0),
    )
    # The feed enters at ambient. A zone that needs cooling is not credited.
    assert out["heat_input"] == pytest.approx(105e3)
    assert out["fuel_power"] == pytest.approx(110e3 / 0.9)
    assert out["powder_heat"] == pytest.approx(0.02 * 1500 * 40)
    condensed = 0.028 - saturation_humidity(20.0)
    assert out["condensate"] == pytest.approx(0.7 * condensed)
    assert out["recoverable_sensible"] == pytest.approx(0.7 * (CA + CV * 0.028) * 50)
    at_cold = LATENT + (CV - CL) * 20
    assert out["recoverable_latent"] == pytest.approx(0.7 * condensed * at_cold)
    volume = 1.008 / density(20.0, 0.008)
    assert out["fan_power"] == pytest.approx((400 + volume * 1000) / 0.65)
    cost = (out["fuel_power"] * 0.08 + out["fan_power"] * 0.2) / 1000 + 2
    assert out["cost_rate"] == pytest.approx(cost)
    assert out["specific_cost"] == pytest.approx(cost / 72)
    assert out["heat_per_water"] == pytest.approx(110e3 / 0.02)


@pytest.mark.parametrize("name", designs())
def test_balance_closes(name):
    """The heat balance of each design closes."""
    case = designs()[name][2].json() | COARSE | {"feed_temp": 35}
    summary = list(Belt(Case.read(case)).records())[-1]["summary"]
    out = summary["economics"]
    # As far as the recirculation loop has converged. The adjoint solves it tightly.
    assert abs(summary["errors"]["energy"]) < 1e-5
    tight = list(Belt.records(Adjoint(Case.read(case))))[-1]["summary"]
    assert abs(tight["errors"]["energy"]) < 1e-9
    parts = out["exhaust_loss"] + out["powder_heat"]
    assert out["unrecoverable_heat"] == pytest.approx(parts)
    assert 0 < out["recoverable_heat"] < out["heat_input"]
    assert out["condensate"] * 3600 <= 0.7 * summary["evaporation"] * (1 + 1e-9)


def test_condenser_stays_above_the_fresh_air():
    """The condenser is never colder than the fresh air."""

    def recoverable(outlet):
        case = Case.read(
            COARSE | {"ambient_temp": 30, "economics": {"condenser_temperature": outlet}}
        )
        return list(Belt(case).records())[-1]["summary"]["economics"]["recoverable_heat"]

    assert recoverable(10) == recoverable(30) > recoverable(45)


def test_equilibrium_loading_ends_drying():
    """Drying stops at the equilibrium loading."""
    case = Case.read(COARSE | {"equilibrium_moisture": 0.05, "speed": 0.05, "feed": 1000})
    summary = list(Belt(case).records())[-1]["summary"]
    assert summary["moisture_min"] == pytest.approx(0.05, abs=1e-3)
    assert summary["moisture_min"] >= 0.05 - 1e-6
