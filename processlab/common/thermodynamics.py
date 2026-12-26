"""Humid-air constants and enthalpy reference shared by the process models."""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray
    from torch import Tensor

CA, CV, CL = 1005.0, 1860.0, 4180.0  # dry air, vapour, liquid water, J/(kg K)
LATENT = 2.5e6  # J/kg at 0 °C
PRESSURE = 101325.0  # Pa
GAS_CONSTANT = 287.05  # dry air, J/(kg K)
GRAVITY = 9.81  # m/s²
PRANDTL, SCHMIDT = 0.7, 0.6


@overload
def density(temperature: float, humidity: float) -> float: ...
@overload
def density[T: (NDArray[np.float64], Tensor)](temperature: T, humidity: T | float) -> T: ...
@overload
def density[T: (NDArray[np.float64], Tensor)](temperature: float, humidity: T) -> T: ...
def density[T: (NDArray[np.float64], Tensor)](
    temperature: T | float, humidity: T | float
) -> T | float:
    """Compute ideal humid-air density at 1 atm.

    Parameters
    ----------
    temperature : float or numpy.ndarray or torch.Tensor
        Gas temperature, °C.
    humidity : float or numpy.ndarray or torch.Tensor
        Vapour per dry air, kg/kg.

    Returns
    -------
    float or numpy.ndarray or torch.Tensor
        Mass of air and vapour per volume, kg/m³.
    """
    kelvin = temperature + 273.15
    return PRESSURE * (1 + humidity) / (GAS_CONSTANT * kelvin * (1 + humidity / 0.622))


def vapour_pressure[T: (float, NDArray[np.float64], Tensor)](temperature: T) -> T:
    """Compute saturation pressure of water with the Antoine equation.

    Parameters
    ----------
    temperature : float or numpy.ndarray or torch.Tensor
        Water surface temperature, °C.

    Returns
    -------
    float or numpy.ndarray or torch.Tensor
        Saturation pressure, Pa.
    """
    return 133.322 * 10 ** (8.07131 - 1730.63 / (233.426 + temperature))


def latent_heat[T: (float, Tensor)](temperature: T) -> T:
    """Latent heat consistent with the models' enthalpy reference.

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
