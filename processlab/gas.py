"""Humid air at 1 atm for the NumPy models. SI units, temperatures in °C.

Enthalpies use liquid water at 0 °C as reference. The spray dryer has the same
properties as tensor operations in spraydryer/physics.py.
"""

import numpy as np
from numpy.typing import NDArray

# A number, or an array that is returned with the same shape.
type Array = NDArray[np.float64]

CA, CV, CL = 1005.0, 1860.0, 4180.0  # dry air, vapour, liquid water, J/(kg K)
LATENT = 2.5e6
PRESSURE = 101325.0
GAS_CONSTANT = 287.05  # dry air, J/(kg K)
GRAVITY = 9.81
PRANDTL, SCHMIDT = 0.7, 0.6


def viscosity[Value: (float, Array)](temperature: Value) -> Value:
    """Air dynamic viscosity by Sutherland's law.

    Parameters
    ----------
    temperature : float or ndarray
        Gas temperature (°C).

    Returns
    -------
    float or ndarray
        Dynamic viscosity (Pa s).
    """
    kelvin = temperature + 273.15
    t = kelvin / 273.0
    return 1.716e-5 * t**1.5 * (273.0 + 111.0) / (kelvin + 111.0)


def density[Value: (float, Array)](temperature: Value, humidity: Value | float) -> Value:
    """Humid air density at 1 atm.

    Parameters
    ----------
    temperature : float or ndarray
        Gas temperature (°C).
    humidity : float or ndarray
        Vapour per dry air (kg/kg).

    Returns
    -------
    float or ndarray
        Mass of air and vapour per volume (kg/m³).
    """
    kelvin = temperature + 273.15
    return PRESSURE * (1 + humidity) / (GAS_CONSTANT * kelvin * (1 + humidity / 0.622))


def vapour_pressure[Value: (float, Array)](temperature: Value) -> Value:
    """Saturation pressure of water by the Antoine equation.

    Parameters
    ----------
    temperature : float or ndarray
        Temperature of the water surface (°C).

    Returns
    -------
    float or ndarray
        Saturation pressure (Pa).
    """
    return 133.322 * 10 ** (8.07131 - 1730.63 / (233.426 + temperature))


def saturation_humidity[Value: (float, Array)](temperature: Value) -> Value:
    """Vapour per dry air over water at 1 atm, capped just below boiling.

    Parameters
    ----------
    temperature : float or ndarray
        Temperature of the water surface (°C).

    Returns
    -------
    float or ndarray
        Humidity of saturated air (kg vapour/kg dry air).
    """
    vapour = np.minimum(vapour_pressure(temperature), 0.999 * PRESSURE)
    return 0.622 * vapour / (PRESSURE - vapour)


def relative_humidity[Value: (float, Array)](
    temperature: Value, humidity: Value | float
) -> Value:
    """Vapour pressure of humid air over the saturation pressure.

    Parameters
    ----------
    temperature : float or ndarray
        Gas temperature (°C).
    humidity : float or ndarray
        Vapour per dry air (kg/kg).

    Returns
    -------
    float or ndarray
        Relative humidity as a fraction. Above 1 the air is supersaturated.
    """
    return PRESSURE * humidity / (0.622 + humidity) / vapour_pressure(temperature)


def gas_enthalpy[Value: (float, Array)](temperature: Value, humidity: Value | float) -> Value:
    """Enthalpy of humid air, with dry air and liquid water at 0 °C as zero.

    Parameters
    ----------
    temperature : float or ndarray
        Gas temperature (°C).
    humidity : float or ndarray
        Vapour per dry air (kg/kg).

    Returns
    -------
    float or ndarray
        Enthalpy per dry air (J/kg).
    """
    return (CA + CV * humidity) * temperature + LATENT * humidity
