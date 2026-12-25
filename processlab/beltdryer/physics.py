"""Closures in SI units, temperatures in °C. The gas properties are in processlab.gas."""

import numpy as np
from numpy.typing import NDArray

type FloatArray = NDArray[np.float64]


def packed_transfer(
    reynolds: float | FloatArray, voidage: float, number: float
) -> np.float64 | FloatArray:
    """Nusselt or Sherwood number of a particle in a packed bed, Gnielinski (1980).

    reynolds uses the superficial velocity and the particle diameter. number is Pr or Sc.

    Parameters
    ----------
    reynolds : float or numpy.ndarray
        Reynolds number from the superficial velocity and the particle diameter.
    voidage : float
        Void share of the bed.
    number : float
        Prandtl number for heat, Schmidt number for mass.

    Returns
    -------
    numpy.float64 or numpy.ndarray
        Nusselt or Sherwood number, shaped like `reynolds`.
    """
    re = np.maximum(reynolds / voidage, 1e-12)
    laminar = 0.664 * np.sqrt(re) * number ** (1 / 3)
    turbulent = 0.037 * re**0.8 * number / (1 + 2.443 * re**-0.1 * (number ** (2 / 3) - 1))
    return (1 + 1.5 * (1 - voidage)) * (2 + np.hypot(laminar, turbulent))


def ergun(
    speed: float | FloatArray,
    d: float | FloatArray,
    voidage: float,
    rho: float | FloatArray,
    mu: float | FloatArray,
) -> float | FloatArray:
    """Pressure gradient (Pa/m) through a packed bed at a superficial speed, Ergun (1952).

    Parameters
    ----------
    speed : float or numpy.ndarray
        Superficial gas speed, m/s.
    d : float or numpy.ndarray
        Particle diameter, m.
    voidage : float
        Void share of the bed.
    rho : float or numpy.ndarray
        Gas density, kg/m³.
    mu : float or numpy.ndarray
        Gas dynamic viscosity, Pa s.

    Returns
    -------
    float or numpy.ndarray
        Pressure gradient, Pa/m.
    """
    solid = 1 - voidage
    return 150 * mu * solid**2 * speed / (voidage**3 * d**2) + 1.75 * rho * solid * speed**2 / (
        voidage**3 * d
    )
