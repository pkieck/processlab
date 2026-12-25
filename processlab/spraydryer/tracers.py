"""One-way thermal histories for the three diagnostic launch trajectories."""

from collections.abc import Iterator
from math import cos, sin

import torch

from .case import Atomizer
from .physics import (
    CL,
    CS,
    CV,
    LATENT,
    PRESSURE,
    bound,
    diameter,
    dry,
    equilibrium_moisture,
    gas_temperature,
    transfer,
    vapour_pressure,
)


class DropHistory:
    """Drying state of the diagnostic drops, one per launch ray.

    Parameters
    ----------
    x : torch.Tensor
        Fractional launch radii. Only their number and dtype are used.
    nozzle : Atomizer
        Feed properties.
    mass : float or torch.Tensor
        Initial mass of one drop, kg.
    """

    def __init__(self, x: torch.Tensor, nozzle: Atomizer, mass: float | torch.Tensor) -> None:
        self.solid = torch.zeros_like(x) + mass * nozzle.solids
        self.water = torch.zeros_like(x) + mass * (1 - nozzle.solids)
        self.heat = self.capacity * nozzle.feed_temp
        self.diameter = torch.zeros_like(x) + nozzle.diameter * 1e-6
        self.age = torch.zeros_like(x)
        self.critical, self.sorption = nozzle.critical_moisture, nozzle.sorption
        self.shell = nozzle.shell

    @property
    def capacity(self) -> torch.Tensor:
        """Heat capacity of each drop, J/K.

        Returns
        -------
        torch.Tensor
            One value per ray.
        """
        return CS * self.solid + CL * self.water

    def advance(
        self, gas: torch.Tensor, dt: torch.Tensor, speed: torch.Tensor, rho: torch.Tensor
    ) -> None:
        """Passive limit of the drop heat and water balance in a fixed gas.

        Parameters
        ----------
        gas : torch.Tensor
            Gas cell around each drop: dry air, vapour and sensible enthalpy.
        dt : torch.Tensor
            Time step of each drop, s.
        speed : torch.Tensor
            Slip speed of each drop, m/s.
        rho : torch.Tensor
            Gas density around each drop, kg/m³.
        """
        cp = self.capacity
        gas_temp = gas_temperature(gas)
        heat, vapour = transfer(self.diameter, 1, speed, rho, gas_temp, self.heat / cp)
        humidity = gas[:, 1] / gas[:, 0]
        wet, span = bound(
            gas_temp, humidity, self.solid, self.water, self.critical, self.sorption
        )
        none = torch.zeros_like(cp)
        q, evaporated, t = dry(
            gas_temp, humidity, none, none, self.heat, cp, wet, span, dt * heat, dt * vapour
        )
        self.heat += q - evaporated * (LATENT + CV * t)
        self.water -= evaporated
        self.diameter = diameter(self.solid, self.water, torch.ones_like(cp), self.shell)
        self.age += dt

    def sample(
        self,
        radius: torch.Tensor,
        azimuth: torch.Tensor,
        depth: torch.Tensor,
        velocity: torch.Tensor,
        previous: list[dict[str, float] | None],
        gas: torch.Tensor,
    ) -> Iterator[tuple[int, dict[str, float]]]:
        """Return one sample per ray. Rates are averaged between saved samples.

        gas is the gas cell around each drop. Its temperature, the water activity
        and the equilibrium moisture of the GAB isotherm go with the sample.

        Parameters
        ----------
        radius : torch.Tensor
            Radial position of each drop, m.
        azimuth : torch.Tensor
            Azimuth of each drop, rad.
        depth : torch.Tensor
            Depth of each drop, m.
        velocity : torch.Tensor
            Axial, radial and tangential velocity of each drop, m/s.
        previous : list of dict or None
            Last sample of each ray. Updated in place.
        gas : torch.Tensor
            Gas cell around each drop.

        Yields
        ------
        tuple of int and dict
            Ray index and its new sample. Rays whose age did not change are skipped.
        """
        gas_temp, humidity = gas_temperature(gas), gas[:, 1] / gas[:, 0]
        activity = PRESSURE * humidity / (0.622 + humidity) / vapour_pressure(gas_temp)
        equilibrium = equilibrium_moisture(gas_temp, humidity, self.sorption)
        speed = velocity.square().sum(-1).sqrt()
        states = torch.stack(
            (
                self.age,
                radius,
                azimuth,
                depth,
                velocity[:, 2],
                speed,
                self.heat / self.capacity,
                self.diameter * 1e6,
                self.water,
                self.solid,
                gas_temp,
                activity.clamp_max(1),
                equilibrium.clamp_max(self.critical),
            ),
            -1,
        )
        for k, state in enumerate(states.tolist()):
            age, r, theta, z, vt, v, temp, d, water, solid, gas_temp, activity, xeq = state
            old = previous[k]
            if old and old["age"] == age:
                continue
            rate = (old["water"] - water) / (age - old["age"]) if old else 0
            previous[k] = sample = {
                "age": age,
                "radius": r,
                "azimuth": theta,
                "x": r * cos(theta),
                "y": r * sin(theta),
                "tangential_speed": vt,
                "z": z,
                "speed": v,
                "temperature": temp,
                "gas_temperature": gas_temp,
                "activity": activity,
                "equilibrium": xeq,
                "diameter": d,
                "water": water,
                "moisture": water / solid,
                "evaporation": rate,
                "drying_rate": rate / solid,
            }
            yield k, sample
