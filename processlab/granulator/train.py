"""Horizontal granulator: fluidized chambers in a row, joined by overflow or underflow weirs.

Every chamber is a bed of its own with its size distribution, air and spray.
Solids pass from chamber to chamber over or under the weirs. The stream over
the last weir is the product, or goes to the screens and the mill.
"""

from collections.abc import Iterator
from dataclasses import replace
from math import ceil, pi, sqrt
from typing import Any

import numpy as np

from ..gas import GRAVITY, density
from .case import Case
from .model import HOUR, Granulator
from .physics import PACKED_VOIDAGE

STEP = 60.0  # longest time between exchanges over the weirs, s


class Train:
    """A horizontal granulator: one Granulator per chamber, coupled by the weirs.

    Parameters
    ----------
    case : Case
        A checked case with at least one chamber.
    """

    def __init__(self, case: Case) -> None:
        c = self.case = case
        length = sum(chamber.length for chamber in c.chambers)
        self.cells = []
        for k, chamber in enumerate(c.chambers):
            area = chamber.length * c.width
            flux = chamber.velocity * density(chamber.air_temp, c.humidity) / (1 + c.humidity)
            cell = Granulator(
                replace(
                    c,
                    chambers=[],
                    discharge="screen-mill",
                    diameter=sqrt(4 * area / pi),
                    air=flux * area * HOUR,
                    air_temp=chamber.air_temp,
                    spray=chamber.spray,
                    bed_mass=c.bed_mass * chamber.length / length,
                    seed_feed=c.seed_feed if k == 0 else 0,
                )
            )
            cell.discharging = False  # the weirs move the solids
            self.cells.append(cell)
        first = self.cells[0]
        self.product_count = np.zeros_like(first.count)
        self.totals = dict.fromkeys(("product", "recycled", "milled"), 0.0)
        self.passed = np.zeros(len(self.cells))  # kg over each weir since the last report
        self.last = dict(self.totals), 0.0, self.product_count.copy()
        self.time = 0.0

    def weir(self, k: int) -> tuple[float, float]:
        """Solids flow (kg/s) from chamber k to the next, and the most a step may move (kg).

        Fluidized solids are treated as a liquid. An overflow weir passes
        2/3 C ρ b √(2g) h^1.5 with the bed level h above its crest. A gap under a
        weir passes C b s √(2 ρ0 Δp) with the difference in bed weight per area
        Δp between the two chambers, in either direction. A step moves at most
        what brings the level to the crest or the two bed weights level.

        Parameters
        ----------
        k : int
            Index of the chamber upstream of the weir.

        Returns
        -------
        rate : float
            Solids flow (kg/s). Negative if solids go back through a gap.
        most : float
            Largest mass one step may move (kg).
        """
        c = self.case
        chamber, cell = c.chambers[k], self.cells[k]
        solids = cell.solids
        if chamber.weir == "overflow":
            gas = cell.flow(cell.temperature)
            head = gas["height"] - chamber.weir_height
            if head <= 0:
                return 0.0, 0.0
            bulk = c.particle_density * (1 - gas["voidage"])
            rate = 2 / 3 * c.weir_coefficient * bulk * c.width * sqrt(2 * GRAVITY) * head**1.5
            return rate, solids * head / gas["height"]
        here, there = cell.section, self.cells[k + 1].section
        beyond = self.cells[k + 1].solids
        gap = GRAVITY * (solids / here - beyond / there)
        bulk = c.particle_density * (1 - PACKED_VOIDAGE)
        rate = c.weir_coefficient * c.width * chamber.weir_height * sqrt(2 * bulk * abs(gap))
        return np.sign(gap) * rate, abs(solids * there - beyond * here) / (here + there)

    def exchange(self, dt: float) -> None:
        """Move solids over the weirs for one step.

        Parameters
        ----------
        dt : float
            Step length (s).
        """
        c = self.case
        final = len(self.cells) - 1
        for k, cell in enumerate(self.cells):
            rate, most = self.weir(k)
            mass = min(abs(rate) * dt, most)
            if mass <= 0:
                continue
            top = c.chambers[k].weir == "overflow"
            if rate < 0:  # back through the gap
                self.cells[k].receive(*self.cells[k + 1].withdraw(mass, top))
                self.passed[k] -= mass
                continue
            count, water, heat = cell.withdraw(mass, top)
            self.passed[k] += mass
            if k < final:
                self.cells[k + 1].receive(count, water, heat)
                continue
            product = count
            if c.discharge == "screen-mill":
                # Screen the stream. Fines return as they are, oversize returns milled.
                product = cell.between * count
                oversize = cell.over * count
                milled = float(oversize @ cell.m)
                back = count - product - oversize + milled * cell.milled
                share = float(back @ cell.m) / mass
                self.cells[0].receive(back, share * water, share * heat)
                self.totals["milled"] += milled
                self.totals["recycled"] += share * mass
            self.product_count += product
            self.totals["product"] += float(product @ cell.m)

    def advance(self, until: float) -> None:
        """Advance the chambers to a time, exchanging solids at least every STEP seconds.

        Parameters
        ----------
        until : float
            End time (s).
        """
        steps = ceil((until - self.time) / STEP - 1e-9)
        dt = (until - self.time) / max(steps, 1)
        for i in range(steps):
            for cell in self.cells:
                cell.advance(self.time + (i + 1) * dt)
            self.exchange(dt)
        self.time = until

    def report(self) -> dict[str, Any]:
        """Return the current state of the train and of each chamber.

        Rates are means since the previous report, which this call replaces.

        Returns
        -------
        dict
            The record of the last chamber with hold-up, flows, errors and warnings of
            the whole train, and the chamber records under "chambers".
        """
        c = self.case
        before, since, counted = self.last
        span = (self.time - since) / HOUR
        product = self.product_count - counted
        rates = {
            key: (self.totals[key] - before[key]) / span if span > 0 else 0.0
            for key in self.totals
        }
        chambers = []
        for k, (chamber, cell) in enumerate(zip(c.chambers, self.cells, strict=True)):
            record = cell.report()
            record |= {
                "name": chamber.name,
                "air": cell.air * HOUR,
                "spray": chamber.spray,
                "weir": chamber.weir,
                "weir_height": chamber.weir_height,
                "length": chamber.length,
                "transfer": float(self.passed[k]) / span if span > 0 else 0.0,
            }
            chambers.append(record)
        self.passed[:] = 0
        self.last = dict(self.totals), self.time, self.product_count.copy()
        last = self.cells[-1]
        solids = sum(r["bed_mass"] for r in chambers)
        errors = {
            key: max((r["errors"][key] for r in chambers), key=abs)
            for key in ("solids", "water", "energy")
        }
        # Whole train: start, spray and seeds against holdup, product and lost dust.
        fed = sum(
            cell.start["solids"] + cell.totals["sprayed"] + cell.totals["seeds"]
            for cell in self.cells
        )
        lost = sum(cell.totals["dust_lost"] for cell in self.cells)
        errors["train"] = (solids + self.totals["product"] + lost - fed) / fed
        frame = dict(chambers[-1])
        frame |= {
            "bed_mass": solids,
            "sprayed": sum(r["sprayed"] for r in chambers),
            "evaporation": sum(r["evaporation"] for r in chambers),
            "dust_lost": lost,
            "product": self.totals["product"],
            "product_rate": rates["product"],
            "recycle_rate": rates["recycled"],
            "milled_rate": rates["milled"],
            "product_d50": last.quantile(product, 0.5),
            "product_q3": last.density(product),
            "errors": errors,
            "warnings": [f"{r['name']}: {w}" for r in chambers for w in r["warnings"]],
            "chambers": chambers,
        }
        return frame

    def frames(self) -> Iterator[dict[str, Any]]:
        """Yield the initial state and one snapshot per reporting interval.

        Yields
        ------
        dict
            The record of report().
        """
        c = self.case
        yield self.report()
        count = ceil(c.duration / c.interval - 1e-9)
        for i in range(1, count + 1):
            self.advance(min(i * c.interval, c.duration) * HOUR)
            yield self.report()

    def grid(self) -> dict[str, list[float]]:
        """Return the size grid, which all chambers share.

        Returns
        -------
        dict
            Class diameters, edges and widths (µm).
        """
        return self.cells[0].grid()


def build(case: Case) -> Train | Granulator:
    """Build the model for a case: a row of chambers or one vessel.

    Parameters
    ----------
    case : Case
        A checked case.

    Returns
    -------
    Train or Granulator
        A Train if the case has chambers, else a Granulator.
    """
    return Train(case) if case.chambers else Granulator(case)
