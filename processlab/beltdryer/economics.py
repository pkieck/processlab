"""Energy, heat losses and process cost of a solved dryer.

The keys, prices and definitions follow the spray dryer sister project, so that
both can share them. Everything is in SI units, with costs in € per hour and per
kg. Dry air, liquid water and solids at the fresh air temperature carry no heat:

    heat_input = recoverable_heat + unrecoverable_heat

standalone/economics.mjs is the same in JavaScript.
"""

from typing import Any

import numpy as np

from ..gas import CA, CL, CV, LATENT, density, saturation_humidity
from .case import Case
from .physics import FloatArray


def latent(temperature: float) -> float:
    """Latent heat (J/kg) at a temperature (°C), consistent with the model's enthalpies.

    Parameters
    ----------
    temperature : float
        Temperature, °C.

    Returns
    -------
    float
        Latent heat of evaporation, J/kg.
    """
    return LATENT + (CV - CL) * temperature


def preheat(c: Case) -> float:
    """Heat (W) that brought the wet feed from the fresh air temperature to feed_temp.

    Parameters
    ----------
    c : Case
        Dryer case.

    Returns
    -------
    float
        Heat flow, W. Negative if the feed is colder than the fresh air.
    """
    return c.dry_feed * (c.heat_capacity + CL * c.moisture) * (c.feed_temp - c.ambient_temp)


def purchases(
    c: Case, heaters: FloatArray, bed_fans: float, fresh: float
) -> tuple[float, float, float, float, float]:
    """Heat bought (W), purchased heater energy (W), fan power (W), energy and total cost (€/h).

    heaters holds the duty of each zone (W), bed_fans the ideal power that moves the
    air through the bed and belt (W) and fresh the dry fresh air (kg/s). Ducts and
    filters add fan_pressure to the fresh air. Zones that would need cooling are not billed.

    Parameters
    ----------
    c : Case
        Dryer case.
    heaters : numpy.ndarray
        Heater duty of each zone, W.
    bed_fans : float
        Ideal power that moves the air through the bed and belt, W.
    fresh : float
        Dry fresh air, kg/s.

    Returns
    -------
    bought : float
        Heat bought, W.
    fuel : float
        Purchased heater energy, W.
    fan : float
        Fan power, W.
    energy : float
        Energy cost, €/h.
    cost : float
        Total cost, €/h.
    """
    p = c.economics
    bought = np.maximum(heaters, 0).sum() + max(preheat(c), 0)
    fuel = bought / p.heater_efficiency
    volume = fresh * (1 + c.ambient_humidity) / density(c.ambient_temp, c.ambient_humidity)
    fan = (bed_fans + volume * p.fan_pressure) / p.fan_efficiency
    energy = (fuel * p.energy_price + fan * p.electricity_price) / 1000
    return bought, fuel, fan, energy, energy + p.other_cost


def economics(
    c: Case,
    heaters: FloatArray,
    bed_fans: float,
    fresh: float,
    vents: tuple[FloatArray, FloatArray, FloatArray],
    product: tuple[float, float],
) -> dict[str, Any]:
    """KPIs of one solved case.

    vents holds dry air (kg/s), humidity and temperature of the air each zone
    vents, product the water loading and temperature of the solids leaving.

    Parameters
    ----------
    c : Case
        Dryer case.
    heaters : numpy.ndarray
        Heater duty of each zone, W.
    bed_fans : float
        Ideal power that moves the air through the bed and belt, W.
    fresh : float
        Dry fresh air, kg/s.
    vents : tuple of numpy.ndarray
        Dry air (kg/s), humidity (kg/kg) and temperature (°C) of the air each zone vents.
    product : tuple of float
        Water loading (kg/kg dry) and temperature (°C) of the solids leaving.

    Returns
    -------
    dict
        Costs, energy flows (W) and condensate (kg/s). ``heat_per_water`` is None
        if the dryer adds no water to the air.
    """
    p, ambient = c.economics, c.ambient_temp
    bought, fuel, fan, energy, cost = purchases(c, heaters, bed_fans, fresh)
    heat_input = heaters.sum() + preheat(c)

    # The vented streams meet in one duct.
    air: Any  # by zone, then the total
    temperature: Any  # of the vented air, then of the product
    air, humidity, temperature = vents
    vapour: float = (air * humidity).sum()
    sensible_heat: float = (air * (CA + CV * humidity) * temperature).sum()
    air = air.sum()
    capacity = CA * air + CV * vapour
    added = vapour - fresh * c.ambient_humidity  # water the dryer put into the air
    exhaust = sensible_heat - capacity * ambient + added * latent(ambient)

    # Cool it to the condenser outlet, at best to the fresh air temperature. Water
    # condenses down to saturation there, at most the amount the dryer added.
    cold = max(p.condenser_temperature, ambient)
    condensate = min(max(vapour - air * saturation_humidity(cold), 0), max(added, 0))
    sensible = p.recovery_efficiency * max(sensible_heat - capacity * cold, 0)
    condensing = p.recovery_efficiency * condensate * latent(cold)
    recoverable = sensible + condensing

    loading, temperature = product
    solids = c.dry_feed
    powder_heat = solids * (c.heat_capacity + CL * loading) * (temperature - ambient)
    mass = solids * (1 + loading)
    result = {
        "specific_cost": cost / (3600 * mass),
        "specific_cost_dry": cost / (3600 * solids),
        "specific_energy": (fuel + fan) / mass,
        "heat_per_water": bought / added if added > 0 else None,
        "heat_input": heat_input,
        "fuel_power": fuel,
        "fan_power": fan,
        "recoverable_sensible": sensible,
        "recoverable_latent": condensing,
        "recoverable_heat": recoverable,
        "condensate": p.recovery_efficiency * condensate,
        "exhaust_loss": exhaust - recoverable,
        "powder_heat": powder_heat,
        "unrecoverable_heat": exhaust - recoverable + powder_heat,
        "energy_cost": energy,
        "cost_rate": cost,
        "recoverable_value": recoverable / p.heater_efficiency * p.energy_price / 1000,
    }
    return {key: None if value is None else float(value) for key, value in result.items()}
