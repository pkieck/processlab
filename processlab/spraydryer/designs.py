"""Editable starting cases sharing the reference barrel, cone and outlet."""

from itertools import pairwise
from math import ceil, pi

from .case import Atomizer, Axis, Case, GasInlet, Outlet, Wall
from .physics import density


def residence_time(case: Case) -> float:
    """Mean gas residence time in seconds: chamber volume over inlet gas volume flow.

    Parameters
    ----------
    case : Case
        The case.

    Returns
    -------
    float
        Residence time, s.
    """
    volume = sum(
        pi * (z1 - z0) * (r0 * r0 + r0 * r1 + r1 * r1) / 3
        for (r0, z0), (r1, z1) in pairwise(case.profile)
    )
    return volume / sum(
        p.air * (1 + p.humidity) / density(p.air_temp, p.humidity) for p in case.inlets
    )


def launch_developed(case: Case) -> Case:
    """Launch the diagnostic drops after two mean residence times.

    Parameters
    ----------
    case : Case
        Case to change in place.

    Returns
    -------
    Case
        The same case.
    """
    case.trajectory_step = ceil(2 * residence_time(case) / case.dt)
    return case


def starting_case() -> Case:
    """Build the dashboard's default: the pipe-exit design with swirling drying air.

    Omitted case fields still use Case().

    Returns
    -------
    Case
        The starting case.
    """
    case = centered(0.30, pipe=True)
    case.inlets[0].swirl_angle = 30
    return launch_developed(case)


def centered(depth: float, *, pipe: bool = False) -> Case:
    """Keep the physical spray diameter fixed as the local inlet radius changes.

    Parameters
    ----------
    depth : float
        Nozzle depth below the top, m.
    pipe : bool, optional
        Add an air duct and a diffuser upstream of the barrel.

    Returns
    -------
    Case
        Case with a central nozzle.
    """
    case = Case(turbulence="k-epsilon", fit_nozzle=False, nr=32, nz=96, dt=0.002, duration=8)
    case.inlets[0].swirl_angle = 0
    if pipe:
        # A straight air duct and a conical expansion upstream of the barrel.
        case.profile = [[0.125, 0], [0.125, 0.30]] + [
            [r, round(z + 0.65, 6)] for r, z in case.profile
        ]
        case.patches = [
            GasInlet("Pipe inlet", swirl_angle=0, length_scale=0.018),
            Atomizer(),
            Axis(),
            Outlet(),
            Wall("Inlet pipe", 0),
            Wall("Diffuser", 1),
            Wall("Barrel", 2),
            Wall("Cone", 3),
            Wall("Neck", 4),
        ]
        case.nz, case.dt = 128, 0.0008
    nozzle = case.atomizer
    nozzle.depth = depth
    nozzle.spray = 0.01 / case.radius_at(depth)
    nozzle.speed, nozzle.angle, nozzle.diameter = 8, 24, 100
    return case


def designs() -> dict[str, tuple[str, str, Case]]:
    """Build the preset designs.

    Returns
    -------
    dict
        Name, description and case by design key.
    """
    jet = centered(0.06)
    core = jet.inlets[0]
    core.name, core.outer, core.air = "Core jet", 0.25, 0.34
    jet.patches.append(GasInlet("Shroud", inner=0.25, air=0.11, swirl_angle=0))

    annular = centered(0.25)
    core = annular.inlets[0]
    core.name, core.outer, core.air = "Purge", 0.75, 0.05
    annular.patches.append(GasInlet("Swirling annulus", inner=0.75, air=0.40, swirl_angle=40))

    hollow = centered(0.25)
    hollow.fit_nozzle = True
    nozzle = hollow.atomizer
    nozzle.spray, nozzle.inner_diameter, nozzle.inner_angle = 0.16, 0.08, 16

    cases: dict[str, tuple[str, str, Case]] = {
        "flush": (
            "Center · flush",
            "20 mm full-cone nozzle at the lid with axial air inflow.",
            centered(0),
        ),
        "inserted": (
            "Center · inserted",
            "20 mm full-cone nozzle, 250 mm below the lid.",
            centered(0.25),
        ),
        "pipe": (
            "Co-flow · pipe exit",
            "250 mm ID air pipe. Spray starts at the pipe exit, before the diffuser.",
            centered(0.30, pipe=True),
        ),
        "lance": (
            "Co-flow · long lance",
            "250 mm ID pipe and diffuser. The nozzle extends 250 mm into the barrel.",
            centered(0.90, pipe=True),
        ),
        "jet": (
            "Core jet + shroud",
            "Fast central air jet with a slow outer stream. Nozzle 60 mm below the lid.",
            jet,
        ),
        "annular": (
            "Swirling air ring",
            "40° outer air swirl around a low-flow core. Nozzle 250 mm below the lid.",
            annular,
        ),
        "hollow": (
            "Hollow cone",
            "80–160 mm spray annulus with 16–24° half-angles, 250 mm below the lid.",
            hollow,
        ),
    }
    for _, _, case in cases.values():
        launch_developed(case)
    return cases
