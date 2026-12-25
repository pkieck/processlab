"""Closures in SI units, temperatures in °C. The gas properties are in processlab.gas."""

import numpy as np
from numpy.typing import NDArray

from ..gas import GRAVITY

Array = NDArray[np.float64]

RHO_WATER = 1000.0
PACKED_VOIDAGE = 0.4
DILUTE_VOIDAGE = 0.95  # the expansion law is cut here so that the bed height stays finite


def archimedes[Value: (float, Array)](
    d: Value, rho_particle: float, rho_gas: float, mu: float
) -> Value:
    """Archimedes number of a sphere in a gas.

    Parameters
    ----------
    d : float or ndarray
        Particle diameter (m).
    rho_particle : float
        Particle density (kg/m³).
    rho_gas : float
        Gas density (kg/m³).
    mu : float
        Gas dynamic viscosity (Pa s).

    Returns
    -------
    float or ndarray
        Archimedes number.
    """
    return GRAVITY * d**3 * rho_gas * (rho_particle - rho_gas) / mu**2


def minimum_fluidization[Value: (float, Array)](ar: Value) -> Value:
    """Reynolds number at minimum fluidization, Wen and Yu (1966).

    Parameters
    ----------
    ar : float or ndarray
        Archimedes number.

    Returns
    -------
    float or ndarray
        Reynolds number with the superficial velocity and the particle diameter.
    """
    return np.sqrt(33.7**2 + 0.0408 * ar) - 33.7


def terminal[Value: (float, Array)](ar: Value) -> Value:
    """Reynolds number of a sphere at its terminal velocity, Haider and Levenspiel (1989).

    Parameters
    ----------
    ar : float or ndarray
        Archimedes number.

    Returns
    -------
    float or ndarray
        Reynolds number at the terminal velocity.
    """
    size = np.cbrt(ar)
    return size / (18 / size**2 + 0.591 / np.sqrt(size))


def expansion(reynolds: float, ar: float) -> float:
    """Voidage of a homogeneously expanded bed (Goroshko, Rozenbaum and Todes).

    Between the packed bed and a dilute bed close to entrainment, as used by Heinrich
    and Mörl (1999).

    Parameters
    ----------
    reynolds : float
        Reynolds number with the superficial velocity and the particle diameter.
    ar : float
        Archimedes number.

    Returns
    -------
    float
        Voidage, limited to PACKED_VOIDAGE and DILUTE_VOIDAGE.
    """
    voidage = ((18 * reynolds + 0.36 * reynolds**2) / ar) ** 0.21
    return float(np.clip(voidage, PACKED_VOIDAGE, DILUTE_VOIDAGE))


def bed_transfer(reynolds: float, voidage: float, number: float) -> float:
    """Nusselt or Sherwood number of a particle in a bed, Gnielinski (1980).

    reynolds uses the superficial velocity. number is Pr or Sc.

    Parameters
    ----------
    reynolds : float
        Reynolds number with the superficial velocity and the particle diameter.
    voidage : float
        Bed voidage.
    number : float
        Prandtl or Schmidt number.

    Returns
    -------
    float
        Nusselt number for Pr, Sherwood number for Sc.
    """
    re = np.maximum(reynolds / voidage, 1e-12)
    laminar = 0.664 * np.sqrt(re) * number ** (1 / 3)
    turbulent = 0.037 * re**0.8 * number / (1 + 2.443 * re**-0.1 * (number ** (2 / 3) - 1))
    return (1 + 1.5 * (1 - voidage)) * (2 + np.hypot(laminar, turbulent))


# Reynolds number limit of each range, then a and b. Table of Löffler (1988) for spheres.
IMPACT = (
    (1, 0.65, 3.7),
    (30, 1.24, 1.95),
    (50, 1.03, 2.07),
    (90, 0.506, 1.84),
    (np.inf, 0.25, 2.0),
)


def impingement(stokes: float, reynolds: float) -> float:
    """Share of the drops heading for a particle that hit it, (St / (St + a))^b.

    Inertial deposition of the wet scrubber model (Löffler 1988), as used for
    spray drops on bed particles by Grünewald, Dinkova and Kind (2007).
    stokes = ρ_drop u d_drop² / (18 μ d_particle). reynolds uses the particle diameter.

    Parameters
    ----------
    stokes : float
        Stokes number of the drops.
    reynolds : float
        Reynolds number of the particle.

    Returns
    -------
    float
        Impingement efficiency between 0 and 1.
    """
    a, b = next((a, b) for limit, a, b in IMPACT if reynolds < limit)
    return (stokes / (stokes + a)) ** b
