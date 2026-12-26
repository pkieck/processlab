"""Closures in SI units, temperatures in °C. The gas properties are in processlab.gas."""

import numpy as np
from numpy.typing import NDArray

from ..common.bed import bed_transfer as packed_transfer

__all__ = ["FloatArray", "ergun", "packed_transfer"]

type FloatArray = NDArray[np.float64]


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
