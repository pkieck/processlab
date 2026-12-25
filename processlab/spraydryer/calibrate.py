"""Single-drop drying, and fitting the critical moisture to a measured drying curve.

    python -m processlab.spraydryer.calibrate curve.csv --air-temp 70 --speed 1 --diameter 1500

The CSV holds time (s) and moisture (kg water/kg dry solids) of one suspended drop.
"""

import argparse
import csv
from collections.abc import Sequence
from dataclasses import replace
from math import pi, sqrt
from pathlib import Path
from typing import cast

import torch

from .case import Atomizer
from .mesh import FP
from .physics import CA, CV, RHO_SOLID, RHO_WATER, density
from .tracers import DropHistory


def single_drop(
    nozzle: Atomizer,
    air_temp: float,
    humidity: float = 0.008,
    speed: float = 0.0,
    duration: float = 10.0,
    steps: int = 1000,
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Dry one drop of the feed in a steady air stream.

    nozzle supplies the feed: solids, temperature, drop diameter and drying
    properties. speed (m/s) is the air speed past the drop. Returns the times
    (s), water loadings (kg/kg dry solids), temperatures (°C) and diameters (µm).

    Parameters
    ----------
    nozzle : Atomizer
        Feed properties.
    air_temp : float
        Air temperature, °C.
    humidity : float, optional
        Vapour per dry air, kg/kg.
    speed : float, optional
        Air speed past the drop, m/s.
    duration : float, optional
        Drying time, s.
    steps : int, optional
        Number of time steps.

    Returns
    -------
    times : list of float
        Times, s.
    moistures : list of float
        Water loadings, kg/kg dry solids.
    temperatures : list of float
        Drop temperatures, °C.
    diameters : list of float
        Drop diameters, µm.
    """
    s = nozzle.solids
    mass = pi / 6 * (nozzle.diameter * 1e-6) ** 3 / (s / RHO_SOLID + (1 - s) / RHO_WATER)
    drop = DropHistory(torch.zeros(1, dtype=FP), nozzle, mass)
    gas = torch.tensor([[1.0, humidity, (CA + CV * humidity) * air_temp]], dtype=FP)
    dt = torch.tensor([duration / steps], dtype=FP)
    slip = torch.tensor([speed], dtype=FP)
    rho = torch.tensor([density(air_temp, humidity)], dtype=FP)
    rows = [(0.0, (1 - s) / s, nozzle.feed_temp, nozzle.diameter)]
    for i in range(steps):
        drop.advance(gas, dt, slip, rho)
        rows.append(
            (
                (i + 1) * dt.item(),
                (drop.water / drop.solid).item(),
                (drop.heat / drop.capacity).item(),
                drop.diameter.item() * 1e6,
            )
        )
    columns = tuple(list(column) for column in zip(*rows, strict=True))
    return cast(tuple[list[float], list[float], list[float], list[float]], columns)


def interpolate(x: float, xs: Sequence[float], ys: Sequence[float]) -> float:
    """Linear interpolation on an even grid that starts at zero.

    Parameters
    ----------
    x : float
        Where to evaluate. Clamped to the grid.
    xs : sequence of float
        Even grid starting at zero.
    ys : sequence of float
        Values on the grid.

    Returns
    -------
    float
        Interpolated value.
    """
    position = min(max(x / xs[1], 0), len(xs) - 1.000001)
    i = int(position)
    return ys[i] + (position - i) * (ys[i + 1] - ys[i])


def fit_critical_moisture(
    times: Sequence[float],
    moistures: Sequence[float],
    nozzle: Atomizer,
    air_temp: float,
    humidity: float = 0.008,
    speed: float = 0.0,
    steps: int = 200,
) -> tuple[float, float]:
    """Least-squares critical water loading for a measured single-drop drying curve.

    The sorption isotherm of the nozzle is kept. Measure it separately. Returns
    the critical water loading and the root-mean-square loading error (kg/kg).

    Parameters
    ----------
    times : sequence of float
        Sample times, s.
    moistures : sequence of float
        Measured water loadings, kg/kg dry solids.
    nozzle : Atomizer
        Feed properties.
    air_temp : float
        Air temperature, °C.
    humidity : float, optional
        Vapour per dry air, kg/kg.
    speed : float, optional
        Air speed past the drop, m/s.
    steps : int, optional
        Time steps of each trial.

    Returns
    -------
    critical : float
        Fitted critical water loading, kg/kg dry solids.
    rms : float
        Root-mean-square error, kg/kg.

    Raises
    ------
    ValueError
        If there are fewer than two valid samples.
    """
    if len(times) != len(moistures) or len(times) < 2 or min(times) < 0:
        raise ValueError("Expected at least two samples of time and moisture")
    feed = (1 - nozzle.solids) / nozzle.solids

    def error(critical: float) -> float:
        trial = replace(nozzle, critical_moisture=critical)
        t, x, _, _ = single_drop(trial, air_temp, humidity, speed, max(times), steps)
        return sqrt(
            sum((interpolate(a, t, x) - b) ** 2 for a, b in zip(times, moistures, strict=True))
            / len(times)
        )

    # Scan first: the error is flat where the curve never reaches critical moisture.
    grid = [feed * i / 16 for i in range(17)]
    errors = [error(c) for c in grid]
    best = min(range(17), key=errors.__getitem__)
    lo, hi = grid[max(best - 1, 0)], grid[min(best + 1, 16)]
    # Golden-section refinement inside the bracketing interval.
    golden = (sqrt(5) - 1) / 2
    a, b = hi - golden * (hi - lo), lo + golden * (hi - lo)
    fa, fb = error(a), error(b)
    for _ in range(12):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - golden * (hi - lo)
            fa = error(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + golden * (hi - lo)
            fb = error(b)
    return (a, fa) if fa < fb else (b, fb)


def main() -> None:
    """Fit the critical water loading to a CSV file and print it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("curve", help="CSV of time (s), moisture (kg/kg dry solids)")
    parser.add_argument("--air-temp", type=float, required=True, help="°C")
    parser.add_argument("--humidity", type=float, default=0.008, help="kg vapour/kg dry air")
    parser.add_argument("--speed", type=float, default=0.0, help="air speed past the drop, m/s")
    parser.add_argument("--diameter", type=float, required=True, help="initial diameter, µm")
    parser.add_argument("--solids", type=float, help="solids mass fraction of the feed")
    parser.add_argument("--feed-temp", type=float, default=25.0, help="°C")
    args = parser.parse_args()
    with Path(args.curve).open(newline="") as file:
        rows = [row for row in csv.reader(file) if row]
    try:
        float(rows[0][0])
    except ValueError:
        rows = rows[1:]  # header
    times, moistures = ([float(row[k]) for row in rows] for k in (0, 1))
    solids = args.solids if args.solids is not None else 1 / (1 + moistures[0])
    nozzle = Atomizer(diameter=args.diameter, solids=solids, feed_temp=args.feed_temp)
    critical, rms = fit_critical_moisture(
        times, moistures, nozzle, args.air_temp, args.humidity, args.speed
    )
    print(f"critical_moisture {critical:.4g} kg/kg dry solids (rms error {rms:.3g})")


if __name__ == "__main__":
    main()
