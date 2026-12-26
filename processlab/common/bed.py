"""Transfer correlations for particle beds in SI units."""

from typing import overload

import numpy as np
from numpy.typing import NDArray

type FloatArray = NDArray[np.float64]


@overload
def bed_transfer(reynolds: float, voidage: float, number: float) -> np.float64: ...
@overload
def bed_transfer(reynolds: FloatArray, voidage: float, number: float) -> FloatArray: ...
def bed_transfer(
    reynolds: float | FloatArray, voidage: float, number: float
) -> np.float64 | FloatArray:
    """Nusselt or Sherwood number of a particle in a packed or expanded bed.

    Uses the correlation of Gnielinski (1980) with superficial velocity and
    particle diameter for the Reynolds number.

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
