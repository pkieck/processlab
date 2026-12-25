"""Energy, heat losses and process cost from the streams of a solver.

The balance is referred to an ambient state: dry air, liquid water and solids at
ambient_temperature carry no enthalpy. The inlet air holds its humidity as
ambient vapour, so its latent heat is not bought. With that,

    heat_input = recoverable_heat + unrecoverable_heat + heat_storage

where heat_storage is the heat building up in the chamber, zero at steady state.
standalone/economics.mjs is the same in JavaScript.
"""

from collections.abc import Sequence

import torch

from .case import Economics
from .physics import CA, CL, CS, CV, LATENT, density, saturation_humidity

# Per-product figures need this share of the fed solids to be leaving as powder.
PRODUCING = 0.1
# Headline figures the steady solvers also differentiate.
SENSITIVE = ("specific_cost", "specific_energy", "recoverable_heat")
# Figures that are blank until there is a product.
PER_PRODUCT = ("specific_cost", "specific_cost_dry", "specific_energy", "heat_per_water")


def latent[T: (float, torch.Tensor)](temperature: T) -> T:
    """Latent heat (J/kg) at a temperature (°C), consistent with the model's enthalpies.

    Parameters
    ----------
    temperature : float or torch.Tensor
        Temperature, °C.

    Returns
    -------
    float or torch.Tensor
        Latent heat, J/kg, of the same type as the input.
    """
    return LATENT + (CV - CL) * temperature


def economics(
    prices: Economics,
    inlet: Sequence[torch.Tensor],
    feed: Sequence[torch.Tensor],
    out: Sequence[torch.Tensor],
    powder: Sequence[torch.Tensor],
    wall: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """KPIs as tensors in SI units, costs in € per hour and per kg.

    inlet holds dry air, vapour (kg/s) and sensible enthalpy (W) of the inlet
    gas per ring, feed the solids, water and heat of the wet feed per ring. out
    and powder hold the same three for the net exhaust and the powder. wall is
    the heat flowing into the gas through the walls (W). Entries for the product
    are left out while there is none.

    Parameters
    ----------
    prices : Economics
        Prices and recovery assumptions.
    inlet : sequence of torch.Tensor
        Dry air, vapour and sensible enthalpy of the inlet gas.
    feed : sequence of torch.Tensor
        Solids, water and heat of the wet feed.
    out : sequence of torch.Tensor
        Dry air, vapour and sensible enthalpy of the exhaust.
    powder : sequence of torch.Tensor
        Solids, water and heat of the powder.
    wall : torch.Tensor
        Heat into the gas through the walls, W.

    Returns
    -------
    dict of str to torch.Tensor
        Figures by name.
    """
    p = prices
    ambient = p.ambient_temperature
    air_in, vapour_in, heat_in = inlet
    solids_in, water_in, feed_heat_in = feed
    air, vapour, heat = out
    solids, water, powder_heat_out = powder

    # Heat above ambient handed to each stream before it enters.
    warming = heat_in - (CA * air_in + CV * vapour_in) * ambient
    preheat = feed_heat_in - (CS * solids_in + CL * water_in) * ambient
    heat_input = warming.sum() + preheat.sum()
    # Streams colder than ambient are not billed.
    bought = warming.clamp_min(0).sum() + preheat.clamp_min(0).sum()

    # Exhaust and powder above ambient.
    capacity = CA * air + CV * vapour
    added = vapour - vapour_in.sum()  # water the dryer put into the air
    exhaust = heat - capacity * ambient + added * latent(ambient)
    powder_heat = powder_heat_out - (CS * solids + CL * water) * ambient

    # Cool the exhaust to the condenser outlet. Water condenses down to
    # saturation there, at most the amount the dryer added.
    cold = torch.as_tensor(p.condenser_temperature, dtype=air.dtype)
    condensate = torch.minimum(
        (vapour - air * saturation_humidity(cold)).clamp_min(0), added.clamp_min(0)
    )
    sensible = p.recovery_efficiency * (heat - capacity * cold).clamp_min(0)
    condensing = p.recovery_efficiency * condensate * latent(cold)
    recoverable = sensible + condensing
    wall_loss = -wall
    unrecoverable = exhaust - recoverable + wall_loss + powder_heat

    # Fan power for the whole plant, at the volume of the inlet air at ambient.
    fed = air_in.sum() + vapour_in.sum()
    humidity = vapour_in.sum() / air_in.sum()
    fan = fed / density(ambient, humidity) * p.fan_pressure / p.fan_efficiency

    fuel = bought / p.heater_efficiency
    energy_cost = (fuel * p.energy_price + fan * p.electricity_price) / 1000
    cost = energy_cost + p.other_cost
    result = {
        "heat_input": heat_input,
        "fuel_power": fuel,
        "fan_power": fan,
        "recoverable_sensible": sensible,
        "recoverable_latent": condensing,
        "recoverable_heat": recoverable,
        "condensate": p.recovery_efficiency * condensate,
        "exhaust_loss": exhaust - recoverable,
        "wall_loss": wall_loss,
        "powder_heat": powder_heat,
        "unrecoverable_heat": unrecoverable,
        "heat_storage": heat_input - recoverable - unrecoverable,
        "energy_cost": energy_cost,
        "cost_rate": cost,
        "recoverable_value": recoverable / p.heater_efficiency * p.energy_price / 1000,
    }
    total = solids_in.sum()
    if total > 0 and solids > PRODUCING * total:
        product = solids + water
        result.update(
            specific_cost=cost / (3600 * product),
            specific_cost_dry=cost / (3600 * solids),
            specific_energy=(fuel + fan) / product,
        )
        if added > PRODUCING * water_in.sum() > 0:
            result["heat_per_water"] = bought / added
    return result
