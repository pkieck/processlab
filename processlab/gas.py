"""Humid air at 1 atm for the NumPy models. SI units, temperatures in °C.

Enthalpies use liquid water at 0 °C as reference. The spray dryer has the same
properties as tensor operations in spraydryer/physics.py.
"""

import numpy as np
from numpy.typing import NDArray

from .common.thermodynamics import CA as CA
from .common.thermodynamics import CL as CL
from .common.thermodynamics import CV as CV
from .common.thermodynamics import GAS_CONSTANT as GAS_CONSTANT
from .common.thermodynamics import GRAVITY as GRAVITY
from .common.thermodynamics import LATENT as LATENT
from .common.thermodynamics import PRANDTL as PRANDTL
from .common.thermodynamics import PRESSURE as PRESSURE
from .common.thermodynamics import SCHMIDT as SCHMIDT
from .common.thermodynamics import density as density
from .common.thermodynamics import vapour_pressure as vapour_pressure

# A number, or an array that is returned with the same shape.
type Array = NDArray[np.float64]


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
