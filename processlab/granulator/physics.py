"""Closures in SI units, temperatures in °C. The gas properties are in processlab.gas."""

from math import sqrt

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


# Ranges of the Reynolds number with a and b. Table of Löffler (1988) for spheres.
IMPACT = (
    (0, 1, 0.65, 3.7),
    (1, 30, 1.24, 1.95),
    (30, 50, 1.03, 2.07),
    (50, 90, 0.506, 1.84),
    (90, np.inf, 0.25, 2.0),
)
# a and b hold at the geometric middle of a range, and up to 1 and from 90 in the open ranges.
IMPACT_AT = np.log([1, *(sqrt(low * high) for low, high, *_ in IMPACT[1:-1]), 90])
IMPACT_A = np.array([a for *_, a, _ in IMPACT])
IMPACT_B = np.array([b for *_, b in IMPACT])


def impingement(stokes: float, reynolds: float) -> float:
    """Share of the drops heading for a particle that hit it, (St / (St + a))^b.

    Inertial deposition of the wet scrubber model (Löffler 1988), as used for
    spray drops on bed particles by Grünewald, Dinkova and Kind (2007).
    stokes = ρ_drop u d_drop² / (18 μ d_particle). reynolds uses the particle diameter.
    The table gives a and b by ranges of the Reynolds number. They are
    interpolated in log Re between the middles of the ranges, so the
    efficiency has no jumps.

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
    at = np.log(max(reynolds, 1e-300))
    a, b = np.interp(at, IMPACT_AT, IMPACT_A), np.interp(at, IMPACT_AT, IMPACT_B)
    return float((stokes / (stokes + a)) ** b)
