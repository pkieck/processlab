"""Energy and heat-recovery accounting shared by the dryers."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Self

from .thermodynamics import latent_heat

if TYPE_CHECKING:
    from torch import Tensor

COST_LIMITS = {
    "energy_price": (0, 10),
    "electricity_price": (0, 10),
    "heater_efficiency": (0.1, 1),
    "fan_pressure": (0, 100000),
    "fan_efficiency": (0.1, 1),
    "other_cost": (0, 100000),
}
RECOVERY_LIMITS = {
    "condenser_temperature": (0, 100),
    "recovery_efficiency": (0, 1),
}


@dataclass
class EnergyPrices:
    """Illustrative prices and efficiencies for purchasing heat and fan power.

    Attributes
    ----------
    energy_price : float
        Price of heater fuel or steam, €/kWh.
    electricity_price : float
        Price of electricity, €/kWh.
    heater_efficiency : float
        Heat into the air per unit of purchased energy.
    fan_pressure : float
        Pressure rise accounted for by the plant's fan, Pa.
    fan_efficiency : float
        Fan efficiency.
    other_cost : float
        Labour, maintenance and capital, €/h.
    """

    energy_price: float = 0.08
    electricity_price: float = 0.2
    heater_efficiency: float = 0.9
    fan_pressure: float = 1000
    fan_efficiency: float = 0.65
    other_cost: float = 0

    @classmethod
    def read(cls, data: Any) -> Self:
        """Read a dryer's economics fields from decoded JSON.

        Parameters
        ----------
        data : object
            Economics fields by name. Missing fields take their defaults.

        Returns
        -------
        EnergyPrices
            The economics object for the calling dryer.

        Raises
        ------
        ValueError
            If the data are not an object or contain an unknown field.
        """
        if not isinstance(data, dict) or set(data) - {field.name for field in fields(cls)}:
            raise ValueError("Unknown economics input")
        return cls(**data)


def purchase_energy[T: (float, Tensor)](
    prices: EnergyPrices, heat: T, air_power: T
) -> tuple[T, T, T, T]:
    """Convert heater duty and ideal fan power into purchased energy and cost.

    Parameters
    ----------
    prices : EnergyPrices
        Utility prices and equipment efficiencies.
    heat : float or torch.Tensor
        Heat delivered by the heater, W.
    air_power : float or torch.Tensor
        Ideal power required to move air, W.

    Returns
    -------
    fuel : float or torch.Tensor
        Purchased heater power, W.
    fan : float or torch.Tensor
        Purchased fan power, W.
    energy : float or torch.Tensor
        Energy cost, €/h.
    cost : float or torch.Tensor
        Total cost, €/h.
    """
    fuel = heat / prices.heater_efficiency
    fan = air_power / prices.fan_efficiency
    energy = (fuel * prices.energy_price + fan * prices.electricity_price) / 1000
    return fuel, fan, energy, energy + prices.other_cost


def recover_heat[T: (float, Tensor)](
    efficiency: float, cooling: T, condensate: T, temperature: T
) -> tuple[T, T, T]:
    """Allocate recovered heat between sensible cooling and condensation.

    Parameters
    ----------
    efficiency : float
        Share of ideal heat recovery.
    cooling : float or torch.Tensor
        Sensible heat available, W.
    condensate : float or torch.Tensor
        Water available to condense, kg/s.
    temperature : float or torch.Tensor
        Condenser outlet temperature, °C.

    Returns
    -------
    sensible : float or torch.Tensor
        Sensible heat recovered, W.
    condensing : float or torch.Tensor
        Latent heat recovered, W.
    total : float or torch.Tensor
        Total heat recovered, W.
    """
    sensible = efficiency * cooling
    condensing = efficiency * condensate * latent_heat(temperature)
    return sensible, condensing, sensible + condensing
